"""Tests for the model heads and the serialize -> round-trip-verify invariant.

The headline guarantee is that inference re-implemented from the serialized JSON
(mirroring the C++ consumer) reproduces sklearn's predictions; ``verify_genotyping_regime``
raises if it does not, so a passing fit+serialize+verify is the test.
"""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

import features
import model as M


def _synthetic(n=1500, k=22, seed=0):
    """Builds a separable-ish synthetic (X, t, dir_code) with all 3 direction classes present."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, k)), columns=["f%d" % i for i in range(k)])
    t = 0.3 * X["f0"].to_numpy() - 0.2 * X["f1"].to_numpy() + rng.normal(scale=0.1, size=n)
    # three classes from a monotone signal so every fold/calib split sees all of them
    s = X["f0"].to_numpy() + 0.5 * rng.normal(size=n)
    y = np.where(s > 0.6, 1, np.where(s < -0.6, 2, 0))
    return X, t, y


class RoundTripTest(unittest.TestCase):
    def setUp(self):
        X, t, y = _synthetic()
        # chrom-clean-style split by row index halves (content-irrelevant for this unit test)
        self.Xtr, self.Xca = X.iloc[:1000], X.iloc[1000:]
        self.ttr, self.tca = t[:1000], t[1000:]
        self.ytr, self.yca = y[:1000], y[1000:]

    def test_serialize_round_trip(self):
        qreg = M.train_q_median(self.Xtr, self.ttr, self.Xca, self.tca)
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca)
        genotyping_regime_json = M.serialize_genotyping_regime(qreg, dmodel)
        # raises on any mismatch > 1e-5 (verify_genotyping_regime's default tol)
        M.verify_genotyping_regime("unit", qreg, dmodel, genotyping_regime_json, self.Xca.iloc[:200])

        self.assertEqual(genotyping_regime_json["direction"]["classes"], ["OK", "TOO_LONG", "TOO_SHORT"])
        self.assertEqual(len(genotyping_regime_json["direction"]["baseline"]), 3)
        self.assertTrue(genotyping_regime_json["q_median"]["trees"])

    def test_predict_proba_simplex(self):
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca)
        proba = M.predict_proba(dmodel, self.Xca)
        self.assertEqual(proba.shape, (len(self.Xca), 3))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)

    def test_fixed_n_iter_fits_exactly_that_many_iterations(self):
        qreg = M.train_q_median(self.Xtr, self.ttr, n_iter=37)
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=23)
        self.assertEqual(qreg.n_iter_, 37)
        self.assertEqual(dmodel["clf"].n_iter_, 23)
        proba = M.predict_proba(dmodel, self.Xca)  # still calibrated on the calib rows
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)

    def test_sample_weights_reach_the_classifier_but_not_the_calibrators(self):
        unweighted = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=23)
        equal = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=23, sample_weight=np.ones(len(self.ytr)))
        np.testing.assert_array_equal(M.predict_proba(equal, self.Xca), M.predict_proba(unweighted, self.Xca))
        # Weighting the TOO_LONG rows up raises the classifier's raw TOO_LONG probability.
        weights = np.where(self.ytr == features.TOO_LONG, 5.0, 1.0)
        weighted = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=23, sample_weight=weights)
        self.assertGreater(weighted["clf"].predict_proba(self.Xca)[:, features.TOO_LONG].mean(),
                           unweighted["clf"].predict_proba(self.Xca)[:, features.TOO_LONG].mean())
        np.testing.assert_allclose(M.predict_proba(weighted, self.Xca).sum(axis=1), 1.0, atol=1e-9)

    def test_calibration_weights_reach_only_the_too_long_and_too_short_calibrators(self):
        unweighted = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=23, calibration="isotonic")
        equal = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=23,
                                  too_long_too_short_calibration_weight=np.ones(len(self.yca)))
        np.testing.assert_array_equal(M.predict_proba(equal, self.Xca), M.predict_proba(unweighted, self.Xca))
        # Weighting the TOO_SHORT calib rows up raises the calibrated TOO_SHORT probability and leaves OK's calibrator
        # as it was.
        weights = np.where(self.yca == features.TOO_SHORT, 5.0, 1.0)
        weighted = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=23,
                                     too_long_too_short_calibration_weight=weights)
        raw = unweighted["clf"].predict_proba(self.Xca)
        np.testing.assert_array_equal(weighted["calibrators"][features.OK].predict(raw[:, features.OK]),
                                      unweighted["calibrators"][features.OK].predict(raw[:, features.OK]))
        self.assertGreater(weighted["calibrators"][features.TOO_SHORT].predict(raw[:, features.TOO_SHORT]).mean(),
                           unweighted["calibrators"][features.TOO_SHORT].predict(raw[:, features.TOO_SHORT]).mean())

    def test_stacked_q_median_and_v3_compact_round_trip(self):
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=20)
        raw_tr = M.raw_proba(dmodel, self.Xtr)
        qreg = M.train_q_median(self.Xtr, self.ttr, n_iter=20, dir_raw_proba=raw_tr)
        self.assertTrue(getattr(qreg, "_uses_direction_raw_proba", False))
        rjson = M.serialize_genotyping_regime(qreg, dmodel, compact=True)
        self.assertTrue(rjson["q_median"]["uses_direction_raw_proba"])
        W = np.array(rjson["direction"]["logit_calibration"]["W"])
        np.testing.assert_array_equal(W, np.diag(np.diag(W)))   # unweighted calibration is positive-diagonal
        self.assertTrue((np.diag(W) >= 0.05).all())
        self.assertIsInstance(rjson["q_median"]["trees"][0], list)
        # verify_genotyping_regime checks sklearn against serialized inference (the selected compiled backend);
        # test_compiled_c_backend_matches_numpy_fallback_on_nans checks C vs numpy
        M.verify_genotyping_regime("stacked", qreg, dmodel, rjson, self.Xca.iloc[:200])
        comp = M.compile_genotyping_regime(rjson)
        np.testing.assert_allclose(M.predict_lcf_json(comp, self.Xca),
                                   M.predict_lcf(qreg, self.Xca, dmodel=dmodel), atol=1e-6)
        np.testing.assert_allclose(M.predict_proba_json(comp, self.Xca),
                                   M.predict_proba(dmodel, self.Xca), atol=1e-6)

    def test_legacy_v2_noncompact_serialization_round_trip(self):
        qreg = M.train_q_median(self.Xtr, self.ttr, n_iter=15)
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=15, calibration="isotonic")
        rjson = M.serialize_genotyping_regime(qreg, dmodel, compact=False)
        self.assertIsInstance(rjson["q_median"]["trees"][0], dict)
        self.assertIn("calibrators", rjson["direction"])
        M.verify_genotyping_regime("legacy_v2", qreg, dmodel, rjson, self.Xca.iloc[:200])

    def test_lcf_positive(self):
        qreg = M.train_q_median(self.Xtr, self.ttr, self.Xca, self.tca)
        self.assertTrue(np.all(M.predict_lcf(qreg, self.Xca) > 0))

    def test_vectorized_json_inference_matches_sklearn(self):
        # The vectorized JSON evaluator (used to APPLY the exported model, e.g. on held-out
        # samples) must reproduce sklearn's predictions through the serialized dict.
        qreg = M.train_q_median(self.Xtr, self.ttr, self.Xca, self.tca)
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca)
        comp = M.compile_genotyping_regime(M.serialize_genotyping_regime(qreg, dmodel))
        np.testing.assert_allclose(M.predict_lcf_json(comp, self.Xca),
                                   M.predict_lcf(qreg, self.Xca), atol=1e-6)
        np.testing.assert_allclose(M.predict_proba_json(comp, self.Xca),
                                   M.predict_proba(dmodel, self.Xca), atol=1e-6)

    def test_a_compiled_model_scores_rows_by_their_regime_and_leaves_regimes_it_lacks_nan(self):
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=15)
        comp = M.compile_genotyping_regime(M.serialize_genotyping_regime(M.train_q_median(self.Xtr, self.ttr, n_iter=15),
                                                                         dmodel))
        names = list(self.Xca.columns)
        rows = self.Xca.iloc[:6].assign(genotyping_branch=["quick", "full"] * 3, spanning_at_called=3.0)
        with mock.patch.object(M.features, "build_matrix", side_effect=lambda df, branch, names: (df[names], names)):
            proba = M.predict_proba_of_compiled(rows, {"regimes": {"quick": (comp, "quick", names)}})
        np.testing.assert_array_equal(proba[::2], M.round_like_emitted(M.predict_proba_json(comp, self.Xca.iloc[:6:2])))
        self.assertTrue(np.isnan(proba[1::2]).all())  # full-branch rows: no heads for their regime

    def test_early_stop_truncation_matches_fresh_fit_exactly(self):
        qreg = M.train_q_median(self.Xtr, self.ttr, self.Xca, self.tca)
        qreg_fresh = M.train_q_median(self.Xtr, self.ttr, n_iter=qreg.n_iter_)
        np.testing.assert_array_equal(M.predict_lcf(qreg, self.Xca), M.predict_lcf(qreg_fresh, self.Xca))

        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca)
        dmodel_fresh = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=dmodel["clf"].n_iter_)
        np.testing.assert_array_equal(M.predict_proba(dmodel, self.Xca), M.predict_proba(dmodel_fresh, self.Xca))

    def _stacked_heads_and_rows_with_nans(self):
        dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=15)
        qreg = M.train_q_median(self.Xtr, self.ttr, n_iter=15, dir_raw_proba=M.raw_proba(dmodel, self.Xtr))
        X_nan = self.Xca.copy()
        X_nan.iloc[0, 0] = np.nan
        X_nan.iloc[3, 1] = np.nan
        return qreg, dmodel, M.compile_genotyping_regime(M.serialize_genotyping_regime(qreg, dmodel)), X_nan

    def test_compiled_c_backend_matches_numpy_fallback_on_nans(self):
        if M._get_forest_lib() is None:
            self.skipTest("no C compiler: the compiled forest evaluator is unavailable")
        _, _, comp, X_nan = self._stacked_heads_and_rows_with_nans()
        lcf_c, proba_c = M.predict_lcf_and_proba_json(comp, X_nan)
        orig_lib = M._FOREST_LIB
        try:
            M._FOREST_LIB = None
            lcf_py, proba_py = M.predict_lcf_and_proba_json(comp, X_nan)
        finally:
            M._FOREST_LIB = orig_lib
        np.testing.assert_allclose(lcf_c, lcf_py, atol=1e-12)
        np.testing.assert_allclose(proba_c, proba_py, atol=1e-12)

    def test_numpy_fallback_matches_sklearn_on_nans_and_empty(self):
        qreg, dmodel, comp, X_nan = self._stacked_heads_and_rows_with_nans()
        orig_lib = M._FOREST_LIB
        try:
            M._FOREST_LIB = None
            lcf, proba = M.predict_lcf_and_proba_json(comp, X_nan)
            empty = np.empty((0, self.Xca.shape[1]), dtype=float)
            self.assertEqual(M.predict_lcf_json(comp, empty).shape, (0,))
            self.assertEqual(M.predict_proba_json(comp, empty).shape, (0, 3))
        finally:
            M._FOREST_LIB = orig_lib
        np.testing.assert_allclose(lcf, M.predict_lcf(qreg, X_nan, dmodel=dmodel), atol=1e-6)
        np.testing.assert_allclose(proba, M.predict_proba(dmodel, X_nan), atol=1e-6)

    def test_lcf_and_proba_in_one_pass_equal_the_separate_predictions(self):
        _, _, comp, X_nan = self._stacked_heads_and_rows_with_nans()
        lcf, proba = M.predict_lcf_and_proba_json(comp, X_nan)
        np.testing.assert_array_equal(lcf, M.predict_lcf_json(comp, X_nan))
        np.testing.assert_array_equal(proba, M.predict_proba_json(comp, X_nan))

    def test_proba_and_raw_proba_in_one_pass_equal_the_separate_predictions(self):
        X = pd.concat([self.Xtr, self.Xca], ignore_index=True)
        X.iloc[0, 0] = np.nan
        for calibration in ("logit", "isotonic"):
            dmodel = M.train_direction(self.Xtr, self.ytr, self.Xca, self.yca, n_iter=15, calibration=calibration)
            self.assertEqual(dmodel["logit_calibration"] is not None, calibration == "logit")
            proba, raw = M.predict_proba_and_raw_proba(dmodel, X)
            self.assertTrue(np.array_equal(proba, M.predict_proba(dmodel, X)), calibration)
            self.assertTrue(np.array_equal(raw, M.raw_proba(dmodel, X)), calibration)

    def test_multi_threaded_row_ranges_match_one_range(self):
        _, _, comp, _ = self._stacked_heads_and_rows_with_nans()
        X = np.tile(self.Xca.to_numpy(), (M._FOREST_THREAD_MIN_ROWS // len(self.Xca) + 1, 1))
        lcf, proba = M.predict_lcf_and_proba_json(comp, X)
        with mock.patch.object(M, "_FOREST_THREAD_MIN_ROWS", len(X) + 1):
            lcf_one, proba_one = M.predict_lcf_and_proba_json(comp, X)
        np.testing.assert_array_equal(lcf, lcf_one)
        np.testing.assert_array_equal(proba, proba_one)


class PredictProbaAndGatedCallTest(unittest.TestCase):
    def test_gates_on_pok_and_divides_by_the_lcf_as_expansion_hunter_writes_them(self):
        proba = np.array([[0.4996, 0.4, 0.1004], [0.2, 0.7, 0.1], [0.9, 0.05, 0.05]])
        with mock.patch.object(M, "predict_proba_and_raw_proba", return_value=(proba, None)), \
             mock.patch.object(M, "predict_lcf", return_value=np.array([0.8004, 0.8004, 0.8004])):
            got_proba, gated = M.predict_proba_and_gated_call(None, None, None, np.array([1000.0, 1000.0, 1000.0]))
        np.testing.assert_array_equal(got_proba, proba)  # full precision
        # pOk 0.4996 is written as 0.500, so its call stays; 1000 / 0.800 (1250), not 1000 / 0.8004 (1249)
        np.testing.assert_array_equal(gated, [1000.0, 1250.0, 1000.0])


class FullLogitCalibratorTest(unittest.TestCase):

    def test_fits_an_unconstrained_matrix_that_fits_at_least_as_well_as_the_diagonal_one(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, M.N_CLASSES, size=3000)
        # Logits whose classes leak into each other's columns, which only off-diagonal terms can undo
        logits = rng.normal(size=(y.size, M.N_CLASSES)) + 2.0 * np.eye(M.N_CLASSES)[y] @ np.array(
            [[1.0, 0.8, 0.0], [0.0, 1.0, 0.0], [0.8, 0.0, 1.0]])

        def nll(cal):
            p = M._apply_logit_calibrator(cal, logits)
            return -np.mean(np.log(p[np.arange(y.size), y]))
        full, diagonal = (M._fit_logit_calibrator(logits, y, diagonal=False),
                          M._fit_logit_calibrator(logits, y, diagonal=True))
        off_diagonal = np.asarray(full["W"]) * (1 - np.eye(M.N_CLASSES))
        self.assertGreater(np.abs(off_diagonal).max(), 0.01)
        self.assertLessEqual(nll(full), nll(diagonal) + 1e-9)

    def test_returns_the_identity_when_a_class_is_missing(self):
        logits = np.zeros((4, M.N_CLASSES))
        for diagonal in (True, False):
            self.assertEqual(M._fit_logit_calibrator(logits, [0, 1, 0, 1], diagonal),
                             {"W": np.eye(M.N_CLASSES).tolist(), "b": [0.0] * M.N_CLASSES})


class FeatureNamesOfTest(unittest.TestCase):
    """The compiled trees index features by POSITION, so every applier builds its matrix from the
    model's OWN declared list -- including a model exported under an older contract."""

    def _model(self, quick=None, full=None):
        return {"feature_names": {
            "quick": features.QUICK_FEATURES if quick is None else quick,
            "full": features.FULL_FEATURES if full is None else full}}

    def test_returns_the_declared_lists_verbatim(self):
        self.assertEqual(M.feature_names_of(self._model(), "m.json.gz"),
                         {"quick": features.QUICK_FEATURES, "full": features.FULL_FEATURES})

    def test_an_older_contract_is_returned_as_declared_not_rejected(self):
        # Applying a previously deployed model (compare_models) depends on this: its list is shorter
        # than today's, and its trees index THAT list, so it must come back unchanged.
        older = [c for c in features.QUICK_FEATURES if c != "n_alleles"]
        self.assertEqual(M.feature_names_of(self._model(quick=older), "old.json.gz")["quick"], older)

    def test_order_is_preserved(self):
        reordered = list(features.FULL_FEATURES)
        reordered[0], reordered[1] = reordered[1], reordered[0]
        self.assertEqual(M.feature_names_of(self._model(full=reordered), "m.json.gz")["full"],
                         reordered)

    def test_model_without_feature_names_is_rejected(self):
        # Nothing can be built safely: the positional tree indices have no list to resolve against.
        with self.assertRaises(SystemExit) as ctx:
            M.feature_names_of({}, "m.json.gz")
        self.assertIn("m.json.gz", str(ctx.exception))


class FingerprintTest(unittest.TestCase):
    def test_same_name_different_content_differs(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.20261006.json.gz")
            with open(path, "wb") as f:
                f.write(b"first")
            first = M.fingerprint(path)
            with open(path, "wb") as f:
                f.write(b"second")
            self.assertTrue(first.startswith("m.20261006.json.gz@"))
            self.assertNotEqual(first, M.fingerprint(path))


class GzippedJsonTest(unittest.TestCase):
    def test_round_trips_and_its_bytes_depend_only_on_the_model(self):
        import gzip
        import os
        import tempfile
        model = {"format_version": 3, "feature_names": {"quick": ["a"], "full": ["a", "b"]},
                 "genotyping_regimes": {"quick": {"q_median": {"baseline": 0.5, "trees": [[[1.0]]]}}}}
        first = M.gzipped_json(model)
        self.assertEqual(first, M.gzipped_json(model))
        self.assertEqual(first[4:8], b"\x00\x00\x00\x00")  # gzip header mtime
        self.assertEqual(first[3] & 0x08, 0)  # no file name in the gzip header
        text = gzip.decompress(first)
        self.assertNotIn(b", ", text)  # compact separators
        self.assertNotIn(b": ", text)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.json.gz")
            with open(path, "wb") as f:
                f.write(first)
            self.assertEqual(M.load(path), model)

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            M.gzipped_json({"x": float("inf")})


if __name__ == "__main__":
    unittest.main()
