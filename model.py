"""The two genotype-quality model heads, their serialization, and round-trip checks.

Each genotyping_regime expert is two scikit-learn ``HistGradientBoosting`` heads:

- **q-median** (``train_q_median``) -- a quantile regressor on
  ``t = log(eh) - log(true)``; the length-correction factor is ``LCF = exp(t)``.
- **direction** (``train_direction``) -- a 3-class classifier
  ``[pOk, pTooLong, pTooShort]`` plus its calibration: by default a 6-parameter positive-diagonal
  multinomial logit calibrator, or one per-class isotonic calibrator when TOO_LONG / TOO_SHORT
  calibration weights are given (``fit_direction_calibration``).

Both heads use fixed, principled capacity/regularization (NOT tuned on test). Given
``n_iter`` (``_fit_fixed``), a head is fit to exactly that many boosting iterations: the
exported model and the report's cross-validation use the per-regime sizes in
``train.ITERATIONS_BY_REGIME``. Without it a head early-stops (``_fit_early_stop``, used by
``report.py``'s feature ablations) with a MANUAL ``warm_start`` loop scored on the caller's
held-out rows -- never sklearn's internal ``early_stopping``, whose random row split would put
rows of the same person and locus on both sides. The direction head's calibration is always fit
on the caller's calibration set.
Every estimator is built with ``random_state=SEED`` for determinism.

``serialize_genotyping_regime`` emits each head in the C++ schema (``GenotypeQualityModel.cpp``),
and ``verify_genotyping_regime`` runs inference from the serialized dict (``compile_genotyping_regime``)
to assert it reproduces sklearn's predictions before the model is written.

Serialization facts (validated against sklearn 1.6.1): HistGradientBoosting leaf
values already include the learning-rate shrinkage, so a prediction is
``baseline + sum_trees(eval)`` with no extra factor; the regressor matches
``.predict`` and ``softmax(raw)`` matches ``.predict_proba`` to ~1e-16.

Pure apart from fitting the estimators returned; the only module-level mutable state is the lazily
compiled C forest evaluator cache (``_FOREST_LIB``).
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

import features

SEED = 20260616
N_CLASSES = 3

# Fixed capacity/regularization shared by both heads.
_GBM_KWARGS = dict(
    learning_rate=0.08,
    max_leaf_nodes=63,
    min_samples_leaf=50,
    l2_regularization=1.0,
    max_bins=255,
    early_stopping=False,
    random_state=SEED,
)

# Early-stop monitor (used when no fixed n_iter is given, i.e. the report's ablations): grow max_iter
# by this step, stop after this many steps with no improvement on the held-out rows, never exceed this
# many boosting iterations. The exported model does NOT early-stop: on held-out people the loss keeps
# improving to any ceiling (more trees keep learning catalog loci the new people share), so its
# per-regime sizes are fixed from learning curves instead (train.ITERATIONS_BY_REGIME).
_STEP = 25
_PATIENCE = 3
EARLY_STOP_MAX_ITERATIONS = 500
_IMPROVE_TOL = 1e-6


# --- losses (used by the early-stop monitor) ------------------------------

def _pinball_loss(y_true, y_pred, quantile):
    """Mean pinball (quantile) loss at ``quantile``."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def _log_loss(y_true, proba):
    """Mean multinomial cross-entropy on probabilities clipped to avoid ``log(0)``."""
    proba = np.clip(np.asarray(proba, dtype=float), 1e-15, 1.0)
    y_true = np.asarray(y_true, dtype=int)
    return float(np.mean(-np.log(proba[np.arange(len(y_true)), y_true])))


def _fit_early_stop(make_estimator, fit, score):
    """Runs the shared warm-start early-stopping loop and returns the best estimator.

    Builds one ``warm_start=True`` estimator, grows ``max_iter`` by ``_STEP`` and refits (appending
    iterations) until the held-out score has not improved for ``_PATIENCE`` steps, then truncates
    ``_predictors`` back to ``best_n_iter`` in place (avoids a full scratch refit while reproducing
    the exact same trees).

    Args:
        make_estimator: Zero-arg callable returning a fresh unfitted estimator.
        fit: ``fit(estimator)`` -- fits it on the (closed-over) training data.
        score: ``score(estimator) -> loss`` lower-is-better. The early-stopping set reaches
            this function only through this closure.

    Returns:
        The fitted estimator at the best observed iteration.
    """
    est = make_estimator()
    est.set_params(warm_start=True)
    best_loss, best_n_iter, stalled, n_iter = np.inf, _STEP, 0, 0
    while n_iter < EARLY_STOP_MAX_ITERATIONS:
        n_iter = min(n_iter + _STEP, EARLY_STOP_MAX_ITERATIONS)
        est.set_params(max_iter=n_iter)
        fit(est)
        loss = score(est)
        if loss < best_loss - _IMPROVE_TOL:
            best_loss, best_n_iter, stalled = loss, n_iter, 0
        else:
            stalled += 1
            if stalled >= _PATIENCE:
                break
    est._predictors = est._predictors[:best_n_iter]
    est.set_params(warm_start=False, max_iter=best_n_iter)
    return est


# --- q-median head --------------------------------------------------------

def _fit_fixed(make_estimator, fit, n_iter):
    """Fits a fresh estimator to exactly ``n_iter`` boosting iterations (no early stopping)."""
    est = make_estimator()
    est.set_params(max_iter=n_iter)
    fit(est)
    return est


def augment_q_features(X, dir_raw_proba):
    """Appends the 3 raw direction softmax probabilities ``[OK, TOO_LONG, TOO_SHORT]`` to ``X``."""
    X_arr = np.asarray(X, dtype=np.float64)
    p_arr = np.asarray(dir_raw_proba, dtype=np.float64)
    return np.ascontiguousarray(np.column_stack([X_arr, p_arr]), dtype=np.float64)


def train_q_median(X, t, X_stop=None, t_stop=None, n_iter=None, dir_raw_proba=None):
    """Fits the median (0.5-quantile) regressor of ``t``.

    When ``dir_raw_proba`` is supplied (shape ``(n, 3)`` out-of-fold raw direction probabilities in
    ``[OK, TOO_LONG, TOO_SHORT]`` order), those 3 columns are appended to ``X`` and the returned
    estimator is marked ``_uses_direction_raw_proba = True``.
    """
    uses_dir = dir_raw_proba is not None
    X_fit = augment_q_features(X, dir_raw_proba) if uses_dir else np.asarray(X, dtype=np.float64)
    X_s = np.asarray(X_stop, dtype=np.float64) if X_stop is not None else None

    def make():
        return HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **_GBM_KWARGS)
    if n_iter:
        est = _fit_fixed(make, lambda e: e.fit(X_fit, t), n_iter)
    else:
        est = _fit_early_stop(
            make,
            fit=lambda e: e.fit(X_fit, t),
            score=lambda e: _pinball_loss(t_stop, e.predict(X_s), 0.5))
    est._uses_direction_raw_proba = uses_dir
    return est


def predict_t(qreg, X, dmodel=None, dir_raw_proba=None):
    """Returns predicted ``t_median = log(LCF)`` for ``X``."""
    if getattr(qreg, "_uses_direction_raw_proba", False):
        if dir_raw_proba is None:
            if dmodel is None:
                raise ValueError("qreg uses direction raw probabilities; pass dmodel or dir_raw_proba")
            dir_raw_proba = raw_proba(dmodel, X)
        X_in = augment_q_features(X, dir_raw_proba)
    else:
        X_in = np.asarray(X, dtype=np.float64)
    return qreg.predict(X_in)


def predict_lcf(qreg, X, dmodel=None, dir_raw_proba=None):
    """Returns the per-row length-correction factor ``LCF = exp(t_median)``."""
    return np.exp(predict_t(qreg, X, dmodel=dmodel, dir_raw_proba=dir_raw_proba))


# --- direction head -------------------------------------------------------

def _raw_logits_in_class_order(clf, X):
    """Returns ``clf.decision_function`` in ``[OK, TOO_LONG, TOO_SHORT]`` order.

    Only called for classifiers trained on all three classes, whose ``classes_`` are ``[0, 1, 2]``
    (``fit_direction_calibration`` uses the isotonic path otherwise).
    """
    return np.asarray(clf.decision_function(np.asarray(X, dtype=np.float64)), dtype=np.float64)


def _softmax_rows(z):
    z = np.asarray(z, dtype=np.float64)
    if z.shape[0] == 0:
        return np.empty((0, N_CLASSES), dtype=np.float64)
    shifted = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def _proba_in_class_order(clf, X):
    """Returns ``clf.predict_proba`` scattered into fixed ``[pOk, pTooLong, pTooShort]``.

    Columns for classes absent from the training labels are left all-zero, so the
    output is always shape ``(n, 3)`` in canonical order.
    """
    raw = clf.predict_proba(np.asarray(X, dtype=np.float64))
    full = np.zeros((raw.shape[0], N_CLASSES))
    for col, cls in enumerate(clf.classes_):
        full[:, int(cls)] = raw[:, col]
    return full


def raw_proba(dmodel, X):
    """Returns uncalibrated softmax probabilities ``[pOk, pTooLong, pTooShort]`` from ``dmodel``."""
    return _proba_in_class_order(dmodel["clf"], X)


def _fit_logit_calibrator(logits, y, l2=1e-4):
    """Fits positive-diagonal multinomial vector scaling ``z'_c = w_c * z_c + b_c`` minimizing NLL.

    Using a positive diagonal ``W`` (6 params) instead of an unconstrained 3x3 matrix keeps each
    class's own logit coefficient positive (no collinear sign-flips under strong train->calib prior
    shifts, such as ``quick``'s variant_loci+500k -> all_loci shift) while keeping the exact same
    ``{"W": 3x3, "b": 3}`` JSON/C++ schema. Because the softmax renormalizes across classes, it does
    NOT preserve the ranking of a class's probability across rows.
    """
    y = np.asarray(y, dtype=int)
    n = y.size
    if n == 0 or len(set(y.tolist())) < N_CLASSES:
        return {"W": np.eye(N_CLASSES, dtype=np.float64).tolist(), "b": [0.0] * N_CLASSES}
    idx = np.arange(n)
    x0 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bounds = [(0.05, None)] * N_CLASSES + [(None, None)] * N_CLASSES

    def obj_and_grad(params):
        w = params[:N_CLASSES]
        b = params[N_CLASSES:]
        p = _softmax_rows(logits * w + b)
        nll = -float(np.mean(np.log(np.clip(p[idx, y], 1e-15, 1.0)))) + 0.5 * l2 * float(np.sum((w - 1.0) ** 2))
        dp = p.copy()
        dp[idx, y] -= 1.0
        dp /= n
        gw = np.sum(logits * dp, axis=0) + l2 * (w - 1.0)
        gb = dp.sum(axis=0)
        return nll, np.concatenate([gw, gb])

    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    W = np.diag(res.x[:N_CLASSES])
    b = res.x[N_CLASSES:]
    return {"W": [[float(v) for v in row] for row in W], "b": [float(v) for v in b]}


def _fit_full_logit_calibrator(logits, y, l2=1e-4):
    """Fits unconstrained multinomial matrix scaling ``z' = logits @ W + b`` (12 params) minimizing NLL.

    The full_genotyper regimes of ExpansionHunter's 20261216 model were calibrated this way (an L2 penalty pulls ``W``
    toward the identity). Selected with ``calibration="full_logit"``.
    """
    y = np.asarray(y, dtype=int)
    n = y.size
    if n == 0 or len(set(y.tolist())) < N_CLASSES:
        return {"W": np.eye(N_CLASSES, dtype=np.float64).tolist(), "b": [0.0] * N_CLASSES}
    idx = np.arange(n)
    identity = np.eye(N_CLASSES, dtype=np.float64)
    x0 = np.concatenate([identity.ravel(), np.zeros(N_CLASSES, dtype=np.float64)])

    def obj_and_grad(params):
        W = params[:N_CLASSES * N_CLASSES].reshape(N_CLASSES, N_CLASSES)
        b = params[N_CLASSES * N_CLASSES:]
        p = _softmax_rows(logits @ W + b)
        nll = -float(np.mean(np.log(np.clip(p[idx, y], 1e-15, 1.0)))) + 0.5 * l2 * float(np.sum((W - identity) ** 2))
        dp = p.copy()
        dp[idx, y] -= 1.0
        dp /= n
        gW = logits.T @ dp + l2 * (W - identity)
        gb = dp.sum(axis=0)
        return nll, np.concatenate([gW.ravel(), gb])

    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B")
    W = res.x[:N_CLASSES * N_CLASSES].reshape(N_CLASSES, N_CLASSES)
    b = res.x[N_CLASSES * N_CLASSES:]
    return {"W": [[float(v) for v in row] for row in W], "b": [float(v) for v in b]}


def _apply_logit_calibrator(logit_cal, logits):
    W = np.asarray(logit_cal["W"], dtype=np.float64)
    b = np.asarray(logit_cal["b"], dtype=np.float64)
    return _softmax_rows(np.asarray(logits, dtype=np.float64) @ W + b)


def train_direction(X, y, X_calib, y_calib, n_iter=None, sample_weight=None,
                    too_long_too_short_calibration_weight=None, calibration=None):
    """Fits the 3-class classifier plus calibration (``fit_direction_calibration``).

    Returns:
        ``{"clf": clf, "calibrators": {idx: IsotonicRegression or None},
           "logit_calibration": {"W": ..., "b": ...} or None}``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    X_cal_arr = np.asarray(X_calib, dtype=np.float64)

    def make():
        return HistGradientBoostingClassifier(loss="log_loss", **_GBM_KWARGS)
    if n_iter:
        clf = _fit_fixed(make, lambda e: e.fit(X_arr, y, sample_weight=sample_weight), n_iter)
    else:
        clf = _fit_early_stop(
            make,
            fit=lambda e: e.fit(X_arr, y, sample_weight=sample_weight),
            score=lambda e: _log_loss(y_calib, _proba_in_class_order(e, X_cal_arr)))
    return fit_direction_calibration(clf, X_cal_arr, y_calib, calibration, too_long_too_short_calibration_weight)


def fit_direction_calibration(clf, X_calib, y_calib, calibration=None, too_long_too_short_calibration_weight=None):
    """Fits the calibration of a fitted direction classifier on the calibration rows.

    Defaults to 6-parameter positive-diagonal multinomial logit calibration (``calibration="logit"``,
    ``_fit_logit_calibrator``) when unweighted, or per-class isotonic calibration
    (``calibration="isotonic"``) when ``too_long_too_short_calibration_weight`` is supplied (preserving
    per-class weighting of TOO_LONG and TOO_SHORT only). Logit calibration needs all 3 classes in
    ``clf.classes_``; otherwise isotonic is used.

    Returns:
        The direction model dict (see ``train_direction``).
    """
    X_cal_arr = np.asarray(X_calib, dtype=np.float64)
    if calibration is None:
        calibration = "isotonic" if too_long_too_short_calibration_weight is not None else "logit"
    y_calib = np.asarray(y_calib, dtype=int)
    trained_classes = {int(c) for c in clf.classes_}
    if calibration in ("logit", "full_logit") and trained_classes == {0, 1, 2}:
        fit = _fit_full_logit_calibrator if calibration == "full_logit" else _fit_logit_calibrator
        logit_cal = fit(_raw_logits_in_class_order(clf, X_cal_arr), y_calib)
        return {"clf": clf, "calibrators": {i: None for i in range(N_CLASSES)}, "logit_calibration": logit_cal}

    raw_calib = _proba_in_class_order(clf, X_cal_arr)
    calibrators = {}
    for idx in range(N_CLASSES):
        n_pos = int((y_calib == idx).sum())
        if n_pos == 0 or n_pos == y_calib.size or idx not in trained_classes:
            calibrators[idx] = None  # pass-through
            continue
        cal = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        weighted = idx in (features.TOO_LONG, features.TOO_SHORT)
        cal.fit(raw_calib[:, idx], (y_calib == idx).astype(float),
                sample_weight=too_long_too_short_calibration_weight if weighted else None)
        calibrators[idx] = cal
    return {"clf": clf, "calibrators": calibrators, "logit_calibration": None}


def predict_proba(model, X):
    """Returns calibrated, simplex-renormalized class probabilities, shape ``(n, 3)``."""
    logit_cal = model.get("logit_calibration")
    if logit_cal is not None:
        return _apply_logit_calibrator(logit_cal, _raw_logits_in_class_order(model["clf"], X))
    return _apply_isotonic_calibrators(model["calibrators"], _proba_in_class_order(model["clf"], X))


def predict_proba_and_raw_proba(model, X):
    """Returns ``(predict_proba(model, X), raw_proba(model, X))``, evaluating the classifier once.

    With logit calibration both come from the same ``decision_function`` logits (their softmax is
    ``clf.predict_proba`` exactly); with isotonic calibration the calibrators read the raw probabilities.
    """
    logit_cal = model.get("logit_calibration")
    if logit_cal is not None:
        logits = _raw_logits_in_class_order(model["clf"], X)
        return _apply_logit_calibrator(logit_cal, logits), _softmax_rows(logits)
    raw = _proba_in_class_order(model["clf"], X)
    return _apply_isotonic_calibrators(model["calibrators"], raw), raw


def _apply_isotonic_calibrators(cals, raw):
    """Applies per-class isotonic calibrators (``None`` passes a column through) to raw probabilities ``raw``."""
    return _clip_and_renormalize(
        [raw[:, i] if cals[i] is None else cals[i].predict(raw[:, i]) for i in range(N_CLASSES)])


def _clip_and_renormalize(cols):
    """Clips per-class isotonic-calibrated probability columns to [0, 1] and scales each row to sum to 1 (uniform
    where a row sums to 0)."""
    cal = np.clip(np.column_stack(cols), 0.0, 1.0)
    row_sums = cal.sum(axis=1)
    out = np.full_like(cal, 1.0 / N_CLASSES)
    nz = row_sums > 0
    out[nz] = cal[nz] / row_sums[nz, None]
    return out


# --- serialization to the C++ schema --------------------------------------

# sklearn HistGradientBoosting marks "missing-only" split nodes with a +/-inf num_threshold (every
# non-missing value routes one way, missing the other). Standard JSON has no Infinity, so serialize
# those as a large finite sentinel: every real feature value is far below it, so the `x <= threshold`
# routing is byte-for-byte identical, but the JSON is valid for any strict parser (incl. the C++ one).
_FINITE_CLAMP = 3.0e38  # < float32 max (3.4e38), so the C++ reader keeps it finite even as a 32-bit float


def _finite_threshold(v):
    """Clamps a non-finite split threshold to +/- ``_FINITE_CLAMP``; finite values pass through.

    NaN is intentionally left as-is so ``json.dumps(allow_nan=False)`` rejects it loudly rather than a
    bad threshold slipping through silently.
    """
    v = float(v)
    if v == np.inf:
        return _FINITE_CLAMP
    if v == -np.inf:
        return -_FINITE_CLAMP
    return v


def _round_leaf(v):
    """Rounds a leaf value to 8 significant digits for compact JSON (preserves <1e-6 sum accuracy)."""
    return float("%.8g" % float(v))


def _ser_tree(pred, compact=True):
    """Serializes one sklearn TreePredictor to compact v3 node arrays or legacy v2 dict nodes."""
    nodes = []
    if compact:
        for nd in pred.nodes:
            if nd["is_leaf"]:
                nodes.append([_round_leaf(nd["value"])])
            else:
                nodes.append([int(nd["feature_idx"]),
                              _finite_threshold(nd["num_threshold"]),
                              1 if nd["missing_go_to_left"] else 0,
                              int(nd["left"]), int(nd["right"])])
        return nodes
    for nd in pred.nodes:
        if nd["is_leaf"]:
            nodes.append({"leaf": True, "value": float(nd["value"])})
        else:
            nodes.append({"feature": int(nd["feature_idx"]),
                          "threshold": _finite_threshold(nd["num_threshold"]),
                          "missing_left": bool(nd["missing_go_to_left"]),
                          "left": int(nd["left"]), "right": int(nd["right"])})
    return {"nodes": nodes}


def _ser_qhead(qreg, compact=True):
    """Serializes the q-median regressor (predicts ``t``; ``LCF = exp(t)``)."""
    out = {"baseline": float(np.ravel(qreg._baseline_prediction)[0]),
           "trees": [_ser_tree(p[0], compact=compact) for p in qreg._predictors]}
    if getattr(qreg, "_uses_direction_raw_proba", False):
        out["uses_direction_raw_proba"] = True
    return out


def _ser_iso(cal):
    """Serializes one isotonic calibrator (``None`` pass-through => empty knots)."""
    if cal is None:
        return {"x": [], "y": [], "increasing": True}
    return {"x": [float(v) for v in cal.X_thresholds_],
            "y": [float(v) for v in cal.y_thresholds_], "increasing": True}


def _ser_dirhead(dmodel, compact=True):
    """Serializes the direction classifier + logit or isotonic calibration."""
    clf = dmodel["clf"]
    if list(clf.classes_) != [0, 1, 2]:
        raise RuntimeError("direction classes_ != [0,1,2] (a class was absent): %s" % clf.classes_)
    bl = np.ravel(clf._baseline_prediction)
    if bl.size != N_CLASSES:
        raise RuntimeError("direction baseline size %d != 3" % bl.size)
    trees = []
    for it in clf._predictors:
        if len(it) != N_CLASSES:
            raise RuntimeError("direction iter has %d trees != 3" % len(it))
        trees.append([_ser_tree(it[0], compact=compact),
                      _ser_tree(it[1], compact=compact),
                      _ser_tree(it[2], compact=compact)])
    out = {"classes": list(features.DIR_CLASS_NAMES),
           "baseline": [float(bl[0]), float(bl[1]), float(bl[2])],
           "trees": trees}
    if dmodel.get("logit_calibration") is not None:
        out["logit_calibration"] = dmodel["logit_calibration"]
    else:
        cals = dmodel["calibrators"]
        out["calibrators"] = [_ser_iso(cals[0]), _ser_iso(cals[1]), _ser_iso(cals[2])]
    return out


def serialize_genotyping_regime(qreg, dmodel, compact=True):
    """Returns the ``{"q_median", "direction"}`` JSON dict for one genotyping_regime expert."""
    return {"q_median": _ser_qhead(qreg, compact=compact), "direction": _ser_dirhead(dmodel, compact=compact)}


# --- round-trip inference from the SERIALIZED dict (mirrors the C++) -------

def _tree_nodes(tree):
    """Returns the node sequence of a serialized tree (v3 list or legacy v2 ``{"nodes": ...}``)."""
    return tree["nodes"] if isinstance(tree, dict) else tree


def verify_genotyping_regime(genotyping_regime, qreg, dmodel, genotyping_regime_json, X_check, tol=1e-5):
    """Asserts the serialized dict reproduces sklearn predictions on ``X_check``.

    Checks every row of ``X_check`` through the compiled serialized evaluator (``predict_lcf_and_proba_json``),
    the same code every consumer of the written model uses, against sklearn's ``predict_lcf`` / ``predict_proba``.

    Raises:
        RuntimeError: If max abs LCF or proba difference exceeds ``tol``.
    """
    comp = compile_genotyping_regime(genotyping_regime_json)
    sk_proba, sk_raw = predict_proba_and_raw_proba(dmodel, X_check)
    sk_lcf = predict_lcf(qreg, X_check, dir_raw_proba=sk_raw)
    lcf_json, proba_json = predict_lcf_and_proba_json(comp, X_check)  # indexes features positionally
    dl = float(np.max(np.abs(sk_lcf - lcf_json)))
    dp = float(np.max(np.abs(sk_proba - proba_json)))
    print("  [%s] round-trip verify n=%d  max|LCF diff|=%.2e  max|proba diff|=%.2e"
          % (genotyping_regime, len(X_check), dl, dp), flush=True)
    if dl > tol or dp > tol:
        raise RuntimeError("round-trip mismatch (%s): LCF %.2e proba %.2e" % (genotyping_regime, dl, dp))


# ---- vectorized inference from the SERIALIZED model (the format ExpansionHunter loads) ----
# These read the exact ``.json[.gz]`` the C++ consumes and evaluate it with no sklearn objects, so
# any consumer (e.g. the held-out benchmark) APPLIES the deployed model rather than re-fitting it.
# Trees are compiled to flat arrays once per genotyping regime, then evaluated vectorized over rows
# (one descent per tree); the logic mirrors ``GenotypeQualityModel.cpp``.

def fingerprint(path):
    """Returns ``<basename>@<first 12 hex of the file's md5>``, identifying a model file by content.

    Model files are named by day, so a same-day retrain reuses the name; the content hash tells the
    two apart (evaluation artifacts record this so report.py never shows one model's numbers under
    another's name).
    """
    with open(path, "rb") as f:
        return "%s@%s" % (os.path.basename(path), hashlib.md5(f.read()).hexdigest()[:12])


def load(path):
    """Loads a serialized model dict from a ``.json`` / ``.json.gz`` file (gzip auto-detected)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        return json.loads(f.read())


def gzipped_json(model):
    """Returns a serialized model dict as compact JSON, gzipped at level 9 with mtime 0 and no file name.

    ``allow_nan=False`` raises rather than emitting non-standard Infinity/NaN tokens (the serializer clamps
    sklearn's +/-inf split thresholds; this guards anything else slipping through). ``gzip.open`` would stamp the
    current time and the output file name into the gzip header, so two runs that fit byte-identical trees would still
    produce different archives; with mtime 0 and no file name, the bytes are a function of the model alone.
    """
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=buf, mtime=0) as f:
        f.write(json.dumps(model, separators=(",", ":"), allow_nan=False).encode())
    return buf.getvalue()


def feature_names_of(model, path):
    """Returns ``{branch: [feature, ...]}`` as declared by a serialized model.

    A model's compiled trees index the feature matrix POSITIONALLY, so the ONLY correct matrix for a
    given model is one built from this list, in this order. Reading it back (instead of assuming the
    current ``features.py``) is what lets a model exported under an older contract be applied
    correctly rather than refused -- which is exactly what comparing a newly trained model against
    the deployed one requires. The C++ consumer does the equivalent by name in
    ``GenotypeQualityAnnotator.cpp``.

    Raises:
        SystemExit: If the model declares no feature list for a branch (nothing can be built safely).
    """
    declared = model.get("feature_names") or {}
    out = {}
    for branch in (features.BRANCH_QUICK, features.BRANCH_FULL):
        names = list(declared.get(branch) or [])
        if not names:
            raise SystemExit("ERROR: %s declares no feature_names for the %s branch, so its trees' "
                             "positional feature indices cannot be resolved." % (path, branch))
        out[branch] = names
    return out


# Flat contiguous 24-byte node representation shared by the C evaluator and numpy fallback.
# Layout matches C ``FlatNode``: double val (threshold or leaf value), int32 feat (-1 for leaf),
# int32 left, int32 right (forest-global node offsets), int32 missing_left (0 or 1).
_FLAT_NODE_DTYPE = np.dtype([
    ("val", "<f8"),
    ("feat", "<i4"),
    ("left", "<i4"),
    ("right", "<i4"),
    ("missing_left", "<i4"),
], align=True)

_FOREST_C_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    double val;
    int32_t feat;
    int32_t left;
    int32_t right;
    int32_t missing_left;
} FlatNode;

static inline double tree_leaf(const FlatNode *nodes, int32_t idx, const double *row) {
    for (;;) {
        const FlatNode *nd = nodes + idx;
        int32_t f = nd->feat;
        if (f < 0) {
            return nd->val;
        }
        double xv = row[f];
        int go_left = isnan(xv) ? nd->missing_left : (xv <= nd->val);
        idx = go_left ? nd->left : nd->right;
    }
}

void eval_forest_1d(const FlatNode *nodes, const int32_t *roots, int n_trees,
                    const double *X, int n_rows, int n_cols,
                    double baseline, double *out) {
    for (int r = 0; r < n_rows; ++r) {
        const double *row = X + (size_t)r * (size_t)n_cols;
        double acc = baseline;
        for (int t = 0; t < n_trees; ++t) {
            acc += tree_leaf(nodes, roots[t], row);
        }
        out[r] = acc;
    }
}

void eval_forest_3d(const FlatNode *nodes, const int32_t *roots, int n_iters,
                    const double *X, int n_rows, int n_cols,
                    const double *baseline, double *out) {
    for (int r = 0; r < n_rows; ++r) {
        const double *row = X + (size_t)r * (size_t)n_cols;
        double s0 = baseline[0];
        double s1 = baseline[1];
        double s2 = baseline[2];
        for (int it = 0; it < n_iters; ++it) {
            const int32_t *ir = roots + (size_t)it * 3;
            s0 += tree_leaf(nodes, ir[0], row);
            s1 += tree_leaf(nodes, ir[1], row);
            s2 += tree_leaf(nodes, ir[2], row);
        }
        double *orow = out + (size_t)r * 3;
        orow[0] = s0;
        orow[1] = s1;
        orow[2] = s2;
    }
}
"""

_FOREST_LIB = False  # False = uninitialized, None = unavailable (use numpy fallback), CDLL = ready
_FOREST_THREAD_MIN_ROWS = 4096


def _get_forest_lib():
    """Returns the compiled C99 forest evaluator shared library, or ``None`` if unavailable.

    Compiled once per (source hash, machine) into the system temp directory and reused across runs.
    """
    global _FOREST_LIB
    if _FOREST_LIB is not False:
        return _FOREST_LIB
    try:
        key = hashlib.sha256((_FOREST_C_SOURCE + platform.machine() + platform.system()).encode("utf-8")).hexdigest()[:16]
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        so_path = os.path.join(tempfile.gettempdir(), "eh_gq_forest_%s%s" % (key, ext))
        if not os.path.exists(so_path):
            cc = os.environ.get("CC", "cc")
            pid = os.getpid()
            c_path = "%s.%d.c" % (so_path, pid)
            tmp_so = "%s.%d.tmp%s" % (so_path, pid, ext)
            try:
                with open(c_path, "w") as f:
                    f.write(_FOREST_C_SOURCE)
                subprocess.run(
                    [cc, "-O3", "-shared", "-fPIC", "-o", tmp_so, c_path, "-lm"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os.replace(tmp_so, so_path)
            finally:
                for p in (c_path, tmp_so):
                    if os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
        lib = ctypes.CDLL(so_path)
        lib.eval_forest_1d.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_void_p,
        ]
        lib.eval_forest_1d.restype = None
        lib.eval_forest_3d.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.eval_forest_3d.restype = None
        _FOREST_LIB = lib
    except Exception:
        _FOREST_LIB = None
    return _FOREST_LIB


def _compile_forest(trees):
    """Packs a sequence of serialized trees (v3 compact arrays or legacy v2 dicts) into a flat ``FlatNode`` array."""
    vals, feats, lefts, rights, mlefts, roots = [], [], [], [], [], []
    max_feat = -1
    for tree in trees:
        offset = len(vals)
        roots.append(offset)
        for nd in _tree_nodes(tree):
            # Decode either representation into one (feature, value, missing_left, left, right); a leaf has feature -1.
            if isinstance(nd, list) and len(nd) == 1:
                f, v, missing_left, left, right = -1, nd[0], 0, 0, 0
            elif isinstance(nd, list):
                f, v, missing_left, left, right = nd[0], nd[1], nd[2], offset + nd[3], offset + nd[4]
            elif nd.get("leaf", False):
                f, v, missing_left, left, right = -1, nd["value"], 0, 0, 0
            else:
                f, v, missing_left, left, right = (nd["feature"], nd["threshold"], nd["missing_left"],
                                                   offset + nd["left"], offset + nd["right"])
            max_feat = max(max_feat, f)
            vals.append(v)
            feats.append(f)
            lefts.append(left)
            rights.append(right)
            mlefts.append(1 if missing_left else 0)
    nodes = np.empty(len(vals), dtype=_FLAT_NODE_DTYPE)
    if vals:
        nodes["val"] = vals
        nodes["feat"] = feats
        nodes["left"] = lefts
        nodes["right"] = rights
        nodes["missing_left"] = mlefts
    return (np.ascontiguousarray(nodes), np.ascontiguousarray(roots, dtype=np.int32), max_feat + 1)


def _eval_forest_1d_py(nodes, roots, X, baseline):
    """Pure-numpy fallback matching ``eval_forest_1d``."""
    out = np.full(X.shape[0], baseline, dtype=np.float64)
    val = nodes["val"]
    feat = nodes["feat"]
    left = nodes["left"]
    right = nodes["right"]
    mleft = nodes["missing_left"].astype(bool)
    for root in roots:
        node = np.full(X.shape[0], root, dtype=np.intp)
        while True:
            f = feat[node]
            idx = np.nonzero(f >= 0)[0]
            if idx.size == 0:
                break
            nd = node[idx]
            xv = X[idx, f[idx]]
            go_left = np.where(np.isnan(xv), mleft[nd], xv <= val[nd])
            node[idx] = np.where(go_left, left[nd], right[nd])
        out += val[node]
    return out


def _run_row_ranges(n_rows, run_range):
    """Calls ``run_range(start, end)`` once over all rows, or over contiguous row ranges in a thread pool
    (up to 8 workers) when there are at least ``_FOREST_THREAD_MIN_ROWS`` rows."""
    n_workers = min(os.cpu_count() or 1, 8)
    if n_rows < _FOREST_THREAD_MIN_ROWS or n_workers == 1:
        run_range(0, n_rows)
        return
    chunk = (n_rows + n_workers - 1) // n_workers
    ranges = [(s, min(s + chunk, n_rows)) for s in range(0, n_rows, chunk)]
    with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
        list(ex.map(lambda bounds: run_range(*bounds), ranges))


def _eval_forest_1d(forest, X, baseline):
    """Evaluates a 1D compiled forest on ``X``, using the GIL-releasing C backend when available."""
    nodes, roots, n_feat_needed = forest
    n_rows, n_cols = X.shape
    if n_rows == 0 or roots.size == 0:
        return np.full(n_rows, baseline, dtype=np.float64)
    if n_cols < n_feat_needed:
        raise ValueError("feature matrix has %d columns, forest needs at least %d" % (n_cols, n_feat_needed))
    lib = _get_forest_lib()
    if lib is None:
        return _eval_forest_1d_py(nodes, roots, X, baseline)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    out = np.empty(n_rows, dtype=np.float64)
    n_trees = int(roots.size)
    _run_row_ranges(n_rows, lambda s, e: lib.eval_forest_1d(
        nodes.ctypes.data, roots.ctypes.data, n_trees,
        X_c.ctypes.data + s * n_cols * 8, e - s, n_cols,
        baseline, out.ctypes.data + s * 8))
    return out


def _eval_forest_3d(forest, n_iters, X, baseline):
    """Evaluates a 3-class compiled forest on ``X``, using the GIL-releasing C backend when available."""
    nodes, roots, n_feat_needed = forest
    n_rows, n_cols = X.shape
    bl = np.ascontiguousarray(baseline, dtype=np.float64)
    if n_rows == 0 or n_iters == 0:
        return np.tile(bl, (n_rows, 1))
    if n_cols < n_feat_needed:
        raise ValueError("feature matrix has %d columns, forest needs at least %d" % (n_cols, n_feat_needed))
    lib = _get_forest_lib()
    if lib is None:
        raw = np.empty((n_rows, N_CLASSES), dtype=np.float64)
        for c in range(N_CLASSES):
            raw[:, c] = _eval_forest_1d_py(nodes, roots[c::N_CLASSES], X, float(bl[c]))
        return raw
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    out = np.empty((n_rows, N_CLASSES), dtype=np.float64)
    _run_row_ranges(n_rows, lambda s, e: lib.eval_forest_3d(
        nodes.ctypes.data, roots.ctypes.data, n_iters,
        X_c.ctypes.data + s * n_cols * 8, e - s, n_cols,
        bl.ctypes.data, out.ctypes.data + s * N_CLASSES * 8))
    return out


def compile_genotyping_regime(genotyping_regime_json):
    """Compiles one genotyping regime's serialized heads for fast repeated inference."""
    q = genotyping_regime_json["q_median"]
    d = genotyping_regime_json["direction"]
    d_flat_trees = [tr for iteration in d["trees"] for tr in iteration]
    return {
        "q_baseline": float(q["baseline"]),
        "q_forest": _compile_forest(q["trees"]),
        "q_uses_direction_raw_proba": bool(q.get("uses_direction_raw_proba", False)),
        "d_baseline": np.asarray(d["baseline"], dtype=np.float64),
        "d_forest": _compile_forest(d_flat_trees),
        "d_n_iters": len(d["trees"]),
        "calibrators": d.get("calibrators"),
        "logit_calibration": d.get("logit_calibration"),
    }


def compile_model(model, model_path):
    """Compiles every genotyping regime present in a loaded model dict.

    Returns ``{"declared": {branch: [feature, ...]}, "regimes": {regime: (comp, branch, names)}}``
    so callers can immediately release the raw JSON dict.
    """
    declared = feature_names_of(model, model_path)
    mj = model["genotyping_regimes"]
    regimes = {}
    for r in features.GENOTYPING_REGIMES:
        if r in mj:
            branch = features.GENOTYPING_REGIME_BRANCH[r]
            regimes[r] = (compile_genotyping_regime(mj[r]), branch, declared[branch])
    return {"declared": declared, "regimes": regimes}


def load_compiled(model_path):
    """Loads a serialized model file, compiles its regimes, and releases the raw JSON dict."""
    raw = load(model_path)
    return compile_model(raw, model_path)


def round_like_emitted(values):
    """Rounds to 3 decimals, the way ExpansionHunter writes the model's outputs into its JSON.

    ``JsonWriter.cpp`` applies ``std::round(v * 1000) / 1000`` to ``PredictedLengthCorrectionFactor``
    and to ``pOk`` / ``pTooLong`` / ``pTooShort``, so 3 decimals is all a downstream consumer of an EH
    run can ever see. Any evaluation meant to describe the DEPLOYED behaviour has to score these
    rounded values: full precision silently changes both the corrected integer call and which alleles
    fall on either side of the ``pOk < 0.5`` gate for a small but real fraction of alleles.
    """
    return np.round(np.asarray(values, dtype=float), 3)


def predict_lcf_json(comp, X, dir_raw_proba=None):
    """Returns ``LCF = exp(t)`` for ``X`` from a compiled genotyping regime (see ``predict_lcf``).

    Full precision -- callers that model the deployed pipeline must pass the result through
    ``round_like_emitted``.
    """
    X = np.asarray(X, dtype=np.float64)
    if comp.get("q_uses_direction_raw_proba", False):
        if dir_raw_proba is None:
            raw = _eval_forest_3d(comp["d_forest"], comp["d_n_iters"], X, comp["d_baseline"])
            dir_raw_proba = _softmax_rows(raw)
        X = augment_q_features(X, dir_raw_proba)
    return np.exp(_eval_forest_1d(comp["q_forest"], X, comp["q_baseline"]))


def _iso_apply_vec(iso, v):
    """Vectorized isotonic apply (linear interp, clipped to the end knots; passthrough if no knots)."""
    return v if not iso["x"] else np.interp(v, iso["x"], iso["y"])


def predict_proba_json(comp, X):
    """Returns calibrated ``(n, 3)`` probabilities from a compiled genotyping regime (see ``predict_proba``)."""
    X = np.asarray(X, dtype=np.float64)
    return _calibrated_proba_json(comp, _eval_forest_3d(comp["d_forest"], comp["d_n_iters"], X, comp["d_baseline"]))


def _calibrated_proba_json(comp, raw):
    """Applies a compiled genotyping regime's calibration to its raw direction logits ``raw``."""
    if raw.shape[0] == 0:
        return np.empty((0, N_CLASSES), dtype=np.float64)
    logit_cal = comp.get("logit_calibration")
    if logit_cal is not None:
        return _apply_logit_calibrator(logit_cal, raw)
    p = _softmax_rows(raw)
    return _clip_and_renormalize([_iso_apply_vec(comp["calibrators"][c], p[:, c]) for c in range(N_CLASSES)])


def predict_lcf_and_proba_json(comp, X):
    """Returns ``(predict_lcf_json(comp, X), predict_proba_json(comp, X))``, evaluating the direction forest once.

    A stacked q-median head (``q_uses_direction_raw_proba``) reads the softmax of the same raw direction
    logits the calibrated probabilities come from, so both outputs share one direction-forest evaluation.
    """
    X = np.asarray(X, dtype=np.float64)
    raw = _eval_forest_3d(comp["d_forest"], comp["d_n_iters"], X, comp["d_baseline"])
    return predict_lcf_json(comp, X, dir_raw_proba=_softmax_rows(raw)), _calibrated_proba_json(comp, raw)


def predict_proba_by_genotyping_regime(df, model, model_path):
    """Returns the ``(n, 3)`` probabilities a serialized model gives the rows of ``df``, each row scored by the heads
    of its genotyping regime (``features.genotyping_regime_of``) and rounded the way ExpansionHunter writes them.

    Args:
        df: Rows with the model's inputs, ``genotyping_branch`` and ``spanning_at_called``.
        model: The serialized model (``load``).
        model_path: Its path, for ``feature_names_of``'s messages.
    """
    regime = features.genotyping_regime_of(df["genotyping_branch"].to_numpy(object),
                                           df["spanning_at_called"].to_numpy(float))
    proba = np.full((len(df), N_CLASSES), np.nan)
    for name, (comp, branch, names) in compile_model(model, model_path)["regimes"].items():
        mask = regime == name
        if mask.any():
            X, _ = features.build_matrix(df[mask], branch, names)
            proba[mask] = round_like_emitted(predict_proba_json(comp, X))
    return proba
