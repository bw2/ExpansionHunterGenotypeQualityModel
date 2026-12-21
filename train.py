"""Fit the deployable per-genotyping_regime experts and export the model ``.json.gz``.

Fits the three genotyping_regime experts (``quick`` / ``full_spanning`` / ``full_nonspanning``),
each a q-median LCF head (stacked: it also reads the direction head's raw probabilities) + a 3-class
direction head with multinomial logit calibration (per-class isotonic calibration with ``--direction-calibration
isotonic``, or by default with ``--full-nonspanning-balance-too-long-and-too-short-by-called-size``, whose
calibration is weighted), on the full real-data pool, serializes them into the schema the EH C++ parses
(``GenotypeQualityModel.cpp``, ``format_version == 3``), round-trip-verifies that the serialized trees and
calibration reproduce sklearn's predictions, and writes the gzipped JSON.

Each genotyping_regime reads its branch parquet (``quick`` reads ``data/parquet/quick.parquet``;
the two full genotyping_regimes read ``data/parquet/full.parquet``) and is restricted to its
own ``genotyping_regime`` rows. The calibration is fit on 5 held-out people plus HG002's and
CHM1_CHM13's rows on one autosome (``_calib_mask``); every chromosome is trained on. Each head is fit
to a fixed number of iterations per regime (``ITERATIONS_BY_REGIME``, chosen from learning curves), as
early stopping on held-out people never stops. The training rows are capped by a seeded quota sample
spread over motif type and called allele size (``dataset.quota_sample``), and the q-median head is fit
only on rows the gate fires on (``fit_heads``).
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import dataset
import features
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260616
FORMAT_VERSION = 3


HOM_REF_IMPORTANCE_WEIGHT_MODES = ("none", "ratio", "sqrt_ratio")


def _default_out(training_population="variant_loci", length_head_training_population=None,
                 hom_ref_locus_direction_training_rows=None, quota_by_motif_size_category=False,
                 full_nonspanning_balance_too_long_and_too_short_by_called_size=False,
                 regimes=features.GENOTYPING_REGIMES, hom_ref_importance_weight="none", direction_calibration=None,
                 spiked_sample_direction_weight=None):
    """Returns the default dated output path (today's date).

    A non-default training population, q-median head population, number of hom-ref-locus direction rows, quota by
    motif-size category, full_nonspanning too-long / too-short balancing, hom-ref importance weighting, direction
    calibration, spiked-sample direction weight or subset of ``regimes`` (in ``features.GENOTYPING_REGIMES`` order)
    goes into the name, before the date (which ``compare_models._model_sort_key`` reads), so such a model never
    overwrites today's default one.
    """
    today = datetime.date.today().strftime("%Y%m%d")
    choices = "" if training_population == "variant_loci" else "_" + training_population
    if length_head_training_population not in (None, training_population):
        choices += "_length_head_%s" % length_head_training_population
    if hom_ref_locus_direction_training_rows is not None:
        choices += "_variant_locus_direction_rows_plus_%d_hom_ref_locus_rows" % hom_ref_locus_direction_training_rows
    if hom_ref_importance_weight != "none":
        choices += "_hom_ref_weight_%s" % hom_ref_importance_weight
    if quota_by_motif_size_category:
        choices += "_quota_by_motif_size_category"
    if full_nonspanning_balance_too_long_and_too_short_by_called_size:
        choices += "_full_nonspanning_too_long_too_short_balanced_by_called_size"
    if direction_calibration is not None:
        choices += "_direction_calibration_%s" % direction_calibration
    if spiked_sample_direction_weight is not None:
        choices += "_spiked_sample_direction_weight_%g" % spiked_sample_direction_weight
    if list(regimes) != list(features.GENOTYPING_REGIMES):
        choices += "_only_" + "_".join(regimes)
    return os.path.join(HERE, "model",
                        "genotype_quality_model_from_HG002_and_CHM1_CHM13%s.%s.json.gz" % (choices, today))


# People who are never held out whole: HG002 is the only source at low coverage (10x/20x) and, with
# CHM1_CHM13, has the most accurate truth. Each gives one autosome to the calibration set
# (_calib_mask) and trains on all its other chromosomes.
ALWAYS_TRAIN_INDIVIDUALS = ("HG002", "CHM1_CHM13")
N_CALIB_INDIVIDUALS = 5

# Boosting iterations of the exported model, (direction head, q-median head) per regime: (250, 200) for
# quick and (1,000, 2,000) for the two full regimes, the sizes of the 20261216 model (format_version 3,
# logit calibration, stacked q-median head). Fixed sizes are used because, with people rather than
# chromosomes held out, the held-out loss keeps improving to any ceiling (more trees keep learning
# catalog loci that new people share: 98.8-99.9% of a new person's variant calls are at loci some
# training person is variant at), so early stopping never stops.
ITERATIONS_BY_REGIME = {
    features.GENOTYPING_REGIME_QUICK: (250, 200),
    features.GENOTYPING_REGIME_FULL_SPANNING: (1000, 2000),
    features.GENOTYPING_REGIME_FULL_NONSPANNING: (1000, 2000),
}


def _calibration_people(individual, chrom, seed):
    """Returns ``(held, autosome)``: the ``N_CALIB_INDIVIDUALS`` people ``_calib_mask`` holds out whole (seeded) and
    the autosome of the ``ALWAYS_TRAIN_INDIVIDUALS`` it holds out. Spiked samples (``dataset.is_spiked_sample``) are
    never drawn as calibration people and don't change which people are, so a table with them calibrates on the same
    people; an always-trained person's spiked rows on that autosome are held out with the person's (``_calib_mask``).

    Raises:
        RuntimeError: if a held-out person has spiked samples in the table: their reads would then also train the
            model. Spike other people.
    """
    individual = np.asarray(individual, dtype=object)
    chrom = np.asarray(chrom, dtype=object)
    rng = np.random.default_rng(seed)
    candidates = sorted(i for i in set(individual.tolist()) - set(ALWAYS_TRAIN_INDIVIDUALS)
                        if not dataset.is_spiked_sample(i))
    held = rng.choice(candidates, N_CALIB_INDIVIDUALS, replace=False).tolist()
    spiked_people = {dataset.person_of_sample(i) for i in set(individual.tolist()) if dataset.is_spiked_sample(i)}
    if spiked_people & set(held):
        raise RuntimeError("calibration people %s have spiked samples in the table, so their reads would also train "
                           "the model; spike other people" % sorted(spiked_people & set(held)))
    always = np.isin(individual, ALWAYS_TRAIN_INDIVIDUALS)
    autosomes = sorted(c for c in set(chrom[always].tolist()) if str(c).isdigit())
    return held, rng.choice(autosomes).item()


def _calib_mask(individual, chrom, seed, people=None):
    """Returns the calibration rows: ``N_CALIB_INDIVIDUALS`` whole people (seeded) plus the
    ``ALWAYS_TRAIN_INDIVIDUALS`` rows on one autosome.

    Holding out people rather than chromosomes lets the trees train on every chromosome, so all loci
    of the catalog are learned. That matches how the model is used: the same catalog loci, genotyped in
    new people. (With chromosomes held out, the 2026-10-05 model's gain on the held-out samples fell by
    up to two thirds on its 4 unseen chromosomes.) The single chromosome of HG002 and CHM1_CHM13 rows
    is there because they are the only 10x, 20x and 46x sources (the other people are 33-41x), so
    without them the calibration would never see low or high coverage; those loci are still learned
    from everyone else.

    Args:
        individual: Per-row person (``dataset.individual_of_part``).
        chrom: Per-row chromosome (no ``chr`` prefix).
        seed: RNG seed.
        people: ``_calibration_people`` of another table of the same people, so both hold out the same ones;
            default: drawn from these rows.
    """
    individual = np.asarray(individual, dtype=object)
    chrom = np.asarray(chrom, dtype=object)
    held, calib_chrom = people or _calibration_people(individual, chrom, seed)
    # A spiked sample holds its person's reads, so its rows on that chromosome are held out with the person's.
    always = np.isin(_persons_of_samples(individual), ALWAYS_TRAIN_INDIVIDUALS)
    return np.isin(individual, held) | (always & (chrom == calib_chrom))


def _persons_of_samples(individual):
    """The person whose reads each row's sample holds (``dataset.person_of_sample``), as an object array."""
    individual = np.asarray(individual, dtype=object)
    return pd.Series(individual).map({i: dataset.person_of_sample(i) for i in set(individual.tolist())}).to_numpy(
        object)


def _cap(idx, cap, seed):
    """Seeded subsample of an index array down to ``cap`` rows."""
    if cap and idx.size > cap:
        idx = np.sort(np.random.default_rng(seed).choice(idx, cap, replace=False))
    return idx


# Boosting iterations of the two direction heads fit only to decide which training rows the gate would
# correct and to supply the q-median head's out-of-fold raw direction probabilities (see
# _out_of_fold_gate_fires). 250 is the size used for the 20261216 model.
GATING_DIRECTION_ITERATIONS = 250
_PREDICT_CHUNK_ROWS = 500_000


def _predict_p_ok_and_raw_in_chunks(dmodel, df, idx, branch):
    """Returns ``(rounded_p_ok, raw_proba)`` for rows ``idx`` of ``df``, building the matrix in chunks."""
    p_ok_chunks = []
    raw_chunks = []
    for i in range(0, idx.size, _PREDICT_CHUNK_ROWS):
        X_chunk, _ = features.build_matrix(df.iloc[idx[i:i + _PREDICT_CHUNK_ROWS]], branch)
        proba, raw = M.predict_proba_and_raw_proba(dmodel, X_chunk)
        p_ok_chunks.append(M.round_like_emitted(proba[:, features.OK]))
        raw_chunks.append(raw)
    if not p_ok_chunks:
        return np.empty(0, dtype=np.float64), np.empty((0, M.N_CLASSES), dtype=np.float64)
    return np.concatenate(p_ok_chunks), np.vstack(raw_chunks)


# Called-size bins (lower edges in bp; the last bin is open-ended) in which
# ``too_long_too_short_balancing_weights`` gives the too-long and too-short rows equal weight. They start at 150 bp,
# the training samples' read length: past it ExpansionHunter sizes alleles poorly, and in the training genomes the
# longer the call, the more often it is too long (held-out full genotyper without spanning reads, 2026-10-29: 0.9
# too-long rows per too-short row at 150-200 bp, 1.6 at 250-300 bp, 4.9 at 450 bp and above), while the expansions of
# patients are mostly called too short. 50 bp wide up to 450 bp, then one bin, since few calls are longer.
TOO_LONG_TOO_SHORT_BALANCING_CALLED_BP_BIN_EDGES = (150, 200, 250, 300, 350, 400, 450)


def too_long_too_short_balancing_weights(called_bp, dir_code, bin_edges=TOO_LONG_TOO_SHORT_BALANCING_CALLED_BP_BIN_EDGES):
    """Returns per-row weights that give the too-long and too-short rows of each called-size bin equal total weight.

    In each bin (``bin_edges``: lower edges in bp, the last bin open-ended), the TOO_LONG and TOO_SHORT rows' weights
    are scaled so that each class carries half of their combined row count. OK rows, rows below the first edge or
    without a called size, and bins that lack either class keep weight 1. So each bin's OK weight and total weight
    are unchanged, and the called size alone no longer tells a too-long call from a too-short one there. The heads
    trained and calibrated with these weights are shared by calls of every size, so the predictions of calls below the
    first edge can move too (``fit_heads``).

    Args:
        called_bp: Per-row called allele size in bp (``motif_size * round(eh)``).
        dir_code: Per-row direction class code (``features.OK``, ``TOO_LONG`` or ``TOO_SHORT``).
        bin_edges: Increasing lower edges of the bins, in bp.
    """
    called_bp, dir_code = np.asarray(called_bp, dtype=float), np.asarray(dir_code, dtype=int)
    bin_index = np.where(np.isfinite(called_bp), np.searchsorted(bin_edges, called_bp, side="right") - 1, -1)
    weights = np.ones(dir_code.size)
    for b in range(len(bin_edges)):
        too_long = (bin_index == b) & (dir_code == features.TOO_LONG)
        too_short = (bin_index == b) & (dir_code == features.TOO_SHORT)
        n_too_long, n_too_short = int(too_long.sum()), int(too_short.sum())
        if n_too_long and n_too_short:
            weights[too_long] = (n_too_long + n_too_short) / (2 * n_too_long)
            weights[too_short] = (n_too_long + n_too_short) / (2 * n_too_short)
    return weights


def called_bp_of(df):
    """Returns each row's called allele size in bp, ``motif_size * round(eh)``."""
    return df["motif_size"].to_numpy(float) * np.round(df["eh"].to_numpy(float))


def hom_ref_importance_weights(variant_locus, target_hom_to_var_ratio, mode="ratio"):
    """Returns per-row importance weights correcting the ``hom_ref : variant_locus`` training prior shift.

    When training on up to ``train_cap`` variant-locus rows plus ``hom_ref_locus_direction_training_rows``
    hom-ref rows (e.g. 3M vs 500k = 0.167:1) while the genome-wide representative ratio is much higher
    (e.g. ~4.09:1 for ``quick``), unweighted trees learn a heavily distorted conditional prior at ``eh == ref``
    that global logit calibration cannot undo (often slamming ``W[0][0]`` into its 0.05 floor).

    ``mode="ratio"`` scales hom-ref row weights by ``target_hom_to_var_ratio * (n_var / n_hom)`` so total
    hom-ref / variant weight matches the representative ratio while preserving full relative weight on rare
    and simulated variant rows; ``mode="sqrt_ratio"`` applies the square root for a tempered compromise.
    Weights are normalized to mean 1.0 to preserve ``min_samples_leaf`` and L2 scale.
    """
    if mode == "none" or target_hom_to_var_ratio is None or target_hom_to_var_ratio <= 0:
        return None
    if mode not in HOM_REF_IMPORTANCE_WEIGHT_MODES:
        raise ValueError("unknown hom_ref_importance_weight mode: %r" % (mode,))
    var_mask = np.asarray(variant_locus, dtype=bool)
    n_var = int(var_mask.sum())
    n_hom = int((~var_mask).sum())
    if n_var == 0 or n_hom == 0:
        return None
    raw_hom_w = float(target_hom_to_var_ratio) * (n_var / n_hom)
    hom_w = math.sqrt(raw_hom_w) if mode == "sqrt_ratio" else raw_hom_w
    weights = np.where(var_mask, 1.0, hom_w).astype(np.float64)
    weights /= weights.mean()
    return weights


def direction_head_sample_weights(df, rows, balance_too_long_and_too_short_by_called_size=False,
                                  hom_ref_importance_weight="none", target_hom_to_var_ratio=None,
                                  spiked_sample_weight=None):
    """Returns the sample weights of a direction head fit on ``df``'s ``rows``, or None (unweighted).

    Combines ``hom_ref_importance_weights`` (when ``hom_ref_importance_weight != "none"`` and
    ``target_hom_to_var_ratio`` is given), ``too_long_too_short_balancing_weights`` (when
    ``balance_too_long_and_too_short_by_called_size`` is True) and, when ``spiked_sample_weight`` is given, that
    weight on the rows of spiked samples (``dataset.is_spiked_sample``: simulated disease-locus expansions, too few
    to outweigh the hom-ref-locus rows otherwise) multiplicatively.
    """
    weights = None
    if hom_ref_importance_weight != "none" and target_hom_to_var_ratio is not None and "variant_locus" in df.columns:
        weights = hom_ref_importance_weights(
            df["variant_locus"].to_numpy(bool)[rows], target_hom_to_var_ratio, mode=hom_ref_importance_weight)
    if balance_too_long_and_too_short_by_called_size:
        bal = too_long_too_short_balancing_weights(called_bp_of(df.iloc[rows]), df["dir_code"].to_numpy(int)[rows])
        weights = bal if weights is None else weights * bal
    if spiked_sample_weight is not None:
        spiked_weights = np.where(_spiked_rows(df, rows), float(spiked_sample_weight), 1.0)
        weights = spiked_weights if weights is None else weights * spiked_weights
    return weights


def _spiked_rows(df, rows):
    """Whether each of ``df``'s ``rows`` is a spiked sample's (``dataset.is_spiked_sample``)."""
    return np.fromiter((dataset.is_spiked_sample(i) for i in df["individual"].to_numpy()[rows]), bool, len(rows))


def direction_settings_at_train_cap(df, pool, seed, train_cap, full_train_cap, hom_ref_locus_rows,
                                    spiked_sample_weight, quota_by_motif_size_category=False, **weight_options):
    """Returns ``(hom_ref_locus_rows, spiked_sample_weight)`` for a direction head fit on ``df``'s ``pool`` at
    ``train_cap`` (``direction_training_rows`` seeded by ``seed``) that keep the proportions of a fit of the same pool
    with the given ones at ``full_train_cap``.

    Each fit takes the pool's variant-locus rows up to its cap and its other rows up to its ``hom_ref_locus_rows``
    (``direction_training_rows``), so ``hom_ref_locus_rows`` becomes the full-size fit's hom-ref-locus rows times the
    ratio of the two fits' variant-locus rows, and both fits have the same ratio of hom-ref-locus to variant-locus
    rows. ``dataset.quota_sample`` samples the spiked samples' rows in the same cells (motif size x called size) as the
    other rows, so the share of a fit's rows they make up changes with its cap; ``spiked_sample_weight`` (1 when None)
    is scaled by the ratio of the spiked rows' total training weight to the other rows'
    (``direction_head_sample_weights`` with ``weight_options``), measured on each fit's sampled rows, so that they
    carry the same share of the head's total training weight in both fits. It is kept when the smaller fit has no
    spiked rows.
    """
    scaled_hom_ref_locus_rows = None
    if hom_ref_locus_rows is not None:
        n_variant_locus = int(df["variant_locus"].to_numpy(bool)[pool].sum())
        scaled_hom_ref_locus_rows = max(1, round(min(pool.size - n_variant_locus, hom_ref_locus_rows)
                                                 * min(n_variant_locus, train_cap)
                                                 / min(n_variant_locus, full_train_cap)))

    def spiked_to_other_weight(cap, hom_ref_rows):
        rows = direction_training_rows(df, pool, cap, hom_ref_rows, seed, quota_by_motif_size_category)
        # A spiked-sample weight of 1 leaves the other weights as they are and always returns an array.
        weights = direction_head_sample_weights(df, rows, spiked_sample_weight=1, **weight_options)
        spiked = _spiked_rows(df, rows)
        return weights[spiked].sum() / weights[~spiked].sum()
    at_train_cap = spiked_to_other_weight(train_cap, scaled_hom_ref_locus_rows)
    return scaled_hom_ref_locus_rows, (
        (1 if spiked_sample_weight is None else spiked_sample_weight)
        * spiked_to_other_weight(full_train_cap, hom_ref_locus_rows) / at_train_cap
        if at_train_cap else spiked_sample_weight)


def _fit_direction_head(df, pool, seed, n_iter, branch, calib_rows, X_calib, train_cap, hom_ref_locus_rows=None,
                        quota_by_motif_size_category=False, balance_too_long_and_too_short_by_called_size=False,
                        hom_ref_importance_weight="none", target_hom_to_var_ratio=None, direction_calibration=None,
                        spiked_sample_weight=None, full_train_cap=None, label=None):
    """Fits a direction head for ``n_iter`` iterations on ``df``'s ``pool`` and calibrates it on ``df``'s
    ``calib_rows`` (``X_calib``: their feature matrix), with ``fit_heads``' direction-head options.

    The head trains on ``direction_training_rows`` (seeded by ``seed``), weighted by ``direction_head_sample_weights``.
    With ``full_train_cap``, ``hom_ref_locus_rows`` and ``spiked_sample_weight`` are first scaled from a fit of
    ``pool`` at ``full_train_cap`` to one at ``train_cap`` (``direction_settings_at_train_cap``).
    With ``balance_too_long_and_too_short_by_called_size``, the TOO_LONG and TOO_SHORT calibrators' rows are weighted
    by ``too_long_too_short_balancing_weights`` too. With ``label`` (a prefix), prints the training rows and weights.

    Returns:
        ``(dmodel, feature_names)``.
    """
    if full_train_cap is not None:
        hom_ref_locus_rows, spiked_sample_weight = direction_settings_at_train_cap(
            df, pool, seed, train_cap, full_train_cap, hom_ref_locus_rows, spiked_sample_weight,
            quota_by_motif_size_category,
            balance_too_long_and_too_short_by_called_size=balance_too_long_and_too_short_by_called_size,
            hom_ref_importance_weight=hom_ref_importance_weight, target_hom_to_var_ratio=target_hom_to_var_ratio)
        if label:
            print("  [%s] direction settings scaled from train cap %d to %d: hom-ref-locus rows %s, spiked-sample "
                  "weight %s" % (label, full_train_cap, train_cap, hom_ref_locus_rows, spiked_sample_weight),
                  flush=True)
    y = df["dir_code"].to_numpy(int)
    rows = direction_training_rows(df, pool, train_cap, hom_ref_locus_rows, seed, quota_by_motif_size_category)
    weights = direction_head_sample_weights(
        df, rows, balance_too_long_and_too_short_by_called_size, hom_ref_importance_weight=hom_ref_importance_weight,
        target_hom_to_var_ratio=target_hom_to_var_ratio, spiked_sample_weight=spiked_sample_weight)
    calibration_weights = (too_long_too_short_balancing_weights(called_bp_of(df.iloc[calib_rows]), y[calib_rows])
                           if balance_too_long_and_too_short_by_called_size else None)
    if label:
        print("  [%s] fit direction (%d iterations) on %d train (%.0f%% homopolymer) / %d calib ..."
              % (label, n_iter, rows.size, 100 * (df["motif_size"].to_numpy(float)[rows] == 1).mean(),
                 calib_rows.size), flush=True)
        if hom_ref_importance_weight != "none" and weights is not None and "variant_locus" in df.columns:
            vtr = df["variant_locus"].to_numpy(bool)[rows]
            print("  [%s] hom-ref importance weighting (%s, target hom/var=%.3f): var_w=%.3f, hom_w=%.3f"
                  % (label, hom_ref_importance_weight, target_hom_to_var_ratio,
                     float(weights[vtr].mean()) if vtr.any() else 0.0,
                     float(weights[~vtr].mean()) if (~vtr).any() else 0.0), flush=True)
        if balance_too_long_and_too_short_by_called_size:
            for name, idx, row_weights in (("training", rows, weights),
                                           ("calibration", calib_rows, calibration_weights)):
                balanced = called_bp_of(df.iloc[idx]) >= TOO_LONG_TOO_SHORT_BALANCING_CALLED_BP_BIN_EDGES[0]
                print("  [%s] %s rows called %d bp or longer: %d; too-long rows weighted %s, too-short rows %s"
                      % (label, name, TOO_LONG_TOO_SHORT_BALANCING_CALLED_BP_BIN_EDGES[0], int(balanced.sum()),
                         sorted(set(np.round(row_weights[balanced & (y[idx] == features.TOO_LONG)], 2).tolist())),
                         sorted(set(np.round(row_weights[balanced & (y[idx] == features.TOO_SHORT)], 2).tolist()))),
                      flush=True)
    X, names = features.build_matrix(df.iloc[rows], branch)
    return M.train_direction(X, y[rows], X_calib, y[calib_rows], n_iter=n_iter, sample_weight=weights,
                             too_long_too_short_calibration_weight=calibration_weights,
                             calibration=direction_calibration), names


def _out_of_fold_gate_fires(df, train_pool, fold_groups, branch, calib_rows, X_calib, scored, direction_head_options):
    """Returns ``(fires, oof_raw_proba)`` for the rows of the scored pool: whether the gate (pOk < 0.5) fires on
    each out of fold, and its out-of-fold raw direction probabilities (``model.raw_proba``) for ``train_q_median``.

    The pool's groups (``fold_groups``: people for the exported model, with HG002 and CHM1_CHM13 split
    by chromosome; chromosomes for the report's cross-validation) are split into two seeded halves; a
    direction head fit on one half's rows of ``train_pool`` predicts the scored rows of the other half, so no row is
    scored by a model that saw its group. Each half's head is fit like the exported one, by ``_fit_direction_head``
    with ``fit_heads``' ``direction_head_options`` and calibration rows (``calib_rows``, ``X_calib``), for
    ``GATING_DIRECTION_ITERATIONS`` iterations.
    ``scored`` is ``(table, pool, fold_groups)`` of the table whose pool is judged: ``df``'s own
    ``(df, train_pool, fold_groups)``, or another table of the same people (``fit_heads``' ``length_head_table``).
    """
    score_df, score_pool, score_groups = scored
    groups, score_groups = np.asarray(fold_groups, dtype=object), np.asarray(score_groups, dtype=object)
    pool_groups = np.array(sorted(set(groups[train_pool].tolist())))
    half = set(np.random.default_rng(SEED + 4).permutation(pool_groups)[:len(pool_groups) // 2].tolist())
    in_half = np.isin(groups[train_pool], list(half))
    scored_in_half = np.isin(score_groups[score_pool], list(half))
    fires = np.zeros(score_pool.size, dtype=bool)
    oof_raw = np.zeros((score_pool.size, M.N_CLASSES), dtype=np.float64)
    for fit_mask, score_mask in ((in_half, ~scored_in_half), (~in_half, scored_in_half)):
        dmodel, _ = _fit_direction_head(df, train_pool[fit_mask], SEED + 5, GATING_DIRECTION_ITERATIONS, branch,
                                        calib_rows, X_calib, **direction_head_options)
        p_ok, oof_raw[score_mask] = _predict_p_ok_and_raw_in_chunks(dmodel, score_df, score_pool[score_mask], branch)
        fires[score_mask] = p_ok < 0.5
    return fires, oof_raw


def direction_training_rows(df, train_pool, train_cap, hom_ref_locus_rows=None, seed=SEED,
                            quota_by_motif_size_category=False):
    """Returns the rows a direction head is fit on: a seeded quota sample of ``train_pool`` up to ``train_cap``.

    With ``hom_ref_locus_rows``, the pool's variant-locus rows and its other rows (loci where the truth equals the
    reference, ``variant_locus`` False) are sampled apart: the variant-locus rows up to ``train_cap``, exactly as a
    pool of only those rows would be, plus the other rows up to ``hom_ref_locus_rows``. With
    ``quota_by_motif_size_category``, the quota cells split motifs into the nine motif-size categories instead of
    homopolymer or not (``dataset.quota_sample``).
    """
    motif, eh = df["motif_size"].to_numpy(float), df["eh"].to_numpy(float)
    if hom_ref_locus_rows is None:
        return dataset.quota_sample(motif, eh, train_pool, train_cap, seed, quota_by_motif_size_category)
    variant_locus = df["variant_locus"].to_numpy(bool)[train_pool]
    return np.sort(np.concatenate([
        dataset.quota_sample(motif, eh, train_pool[variant_locus], train_cap, seed, quota_by_motif_size_category),
        dataset.quota_sample(motif, eh, train_pool[~variant_locus], hom_ref_locus_rows, seed + 7,
                             quota_by_motif_size_category)]))


def fit_heads(df, train_pool, calib_rows, fold_groups, branch, train_cap, iterations, label, length_head_table=None,
              hom_ref_locus_direction_training_rows=None, quota_by_motif_size_category=False,
              balance_too_long_and_too_short_by_called_size=False, hom_ref_importance_weight="none",
              target_hom_to_var_ratio=None, direction_calibration=None, spiked_sample_weight=None,
              full_train_cap=None):
    """Fits one genotyping regime's direction + q-median heads.

    ``direction_calibration`` is passed to ``model.train_direction`` (None: its default).

    The fitting machinery shared by ``fit_genotyping_regime`` (the exported model) and ``report.collect_oof`` (its
    cross-validation). ``report.collect_oof`` calls it with the default options, so the report's CV evaluates the
    default training recipe, not the settings ``train_model.sh`` trains the shipped model with
    (``genotype_quality_model_recipe.json``); only evaluations that apply the serialized model describe the shipped
    model. The direction head trains on
    a quota sample of ``train_pool`` (``dataset.quota_sample``) for a fixed number of iterations
    (``ITERATIONS_BY_REGIME``) and is calibrated on ``calib_rows``. The q-median head trains only on pool rows the gate fires on (judged out of
    fold), because ExpansionHunter's LCF is applied only where pOk < 0.5: a median fit on every row is
    dominated by calls that are already right and under-corrects the ones the gate actually corrects.

    Args:
        df: The regime's rows, with a default RangeIndex (``df.iloc`` positions = row indices).
        train_pool: Row indices training may draw from (no calib or test rows).
        calib_rows: Row indices of the direction head's calibration set.
        fold_groups: Per-row group labels for the out-of-fold gating split (``_out_of_fold_gate_fires``):
            the person for the exported model, the chromosome for the report's chromosome CV.
        branch: Feature contract (``features.BRANCH_QUICK`` / ``features.BRANCH_FULL``).
        train_cap: Max rows per head fit, besides a direction head's ``hom_ref_locus_direction_training_rows``
            (None = no cap).
        iterations: ``(direction iterations, q-median iterations)``, e.g. ``ITERATIONS_BY_REGIME[regime]``.
        label: Prefix for progress lines.
        length_head_table: Optional ``(rows, pool, fold_groups)`` of another table of the same people (with ``t``)
            that the q-median head draws its rows from instead of ``df``'s ``train_pool``: the rows of its pool where
            the gate fires, judged out of fold by direction heads fit on ``df``. So the direction head can learn from
            all loci and the length correction from the variant-locus table it is measured on.
        hom_ref_locus_direction_training_rows: Optional number of ``train_pool`` rows at loci where the truth equals
            the reference (``variant_locus`` False) that the direction heads (exported and gating) train on, sampled
            apart from the variant-locus rows, which keep their own ``train_cap`` (``direction_training_rows``).
            Default: one quota sample of the whole pool.
        quota_by_motif_size_category: Quota-sample every head's training rows (exported and gating direction heads,
            q-median head) with one cell per motif-size category x called size bin (``dataset.quota_sample``), so
            each motif size gets its own quota instead of homopolymers taking up to half. Rare categories can fall
            short of it where the branch table's per-source cap kept few of their rows (``dataset.quota_sample``).
            Default: homopolymer or not x called size bin.
        balance_too_long_and_too_short_by_called_size: Give the direction heads' (exported and gating) too-long and
            too-short training rows equal weight in each called-size bin from 150 bp up
            (``too_long_too_short_balancing_weights``), and weight the TOO_LONG and TOO_SHORT calibrators' calibration
            rows the same way. Because the calibration is weighted too, this changes the reported pTooLong and
            pTooShort of calls in those bins: they no longer follow how often such calls are too long or too short in
            the training genomes (mostly too long), but treat both directions as equally likely at that size. pOk's
            calibrator stays unweighted, but the reported pOk and the pOk < 0.5 gate (here and in ExpansionHunter, and
            so the q-median head's training rows) can still move, because the calibrated values are divided by their
            sum. The trees and calibrators are shared by calls of every size in the regime, so calls below 150 bp can
            move as well. How much is measured on held-out people, not guaranteed here. Default: unweighted.
        full_train_cap: With a smaller ``train_cap`` (cross-validation), the cap of the full-size fit whose proportions
            every direction head (exported and gating) keeps: each head scales ``hom_ref_locus_direction_training_rows``
            and ``spiked_sample_weight`` (the full-size settings) from a fit of its own pool at ``full_train_cap`` to
            one at ``train_cap`` (``direction_settings_at_train_cap``). Default: the settings as given.

    Returns:
        ``(qreg, dmodel, feature_names, X_calib)``.
    """
    Xca, _ = features.build_matrix(df.iloc[calib_rows], branch)
    direction_head_options = dict(
        train_cap=train_cap, hom_ref_locus_rows=hom_ref_locus_direction_training_rows,
        quota_by_motif_size_category=quota_by_motif_size_category,
        balance_too_long_and_too_short_by_called_size=balance_too_long_and_too_short_by_called_size,
        hom_ref_importance_weight=hom_ref_importance_weight, target_hom_to_var_ratio=target_hom_to_var_ratio,
        direction_calibration=direction_calibration, spiked_sample_weight=spiked_sample_weight,
        full_train_cap=full_train_cap)
    dmodel, names = _fit_direction_head(df, train_pool, SEED, iterations[0], branch, calib_rows, Xca, label=label,
                                        **direction_head_options)

    length_df, length_pool, length_groups = length_head_table or (df, train_pool, fold_groups)
    fires, oof_raw_proba = _out_of_fold_gate_fires(
        df, train_pool, fold_groups, branch, calib_rows, Xca, scored=(length_df, length_pool, length_groups),
        direction_head_options=direction_head_options)
    firing_pool_positions = np.flatnonzero(fires)
    qtr = dataset.quota_sample(length_df["motif_size"].to_numpy(float), length_df["eh"].to_numpy(float),
                               length_pool[firing_pool_positions], train_cap, SEED + 6, quota_by_motif_size_category)
    # Map sampled df row indices back to positions in length_pool to extract their OOF raw direction probs.
    qtr_pool_pos = np.searchsorted(length_pool, qtr)
    print("  [%s] fit q-median (%d iterations) on %d train rows the gate fires on (%d of %d pool rows fire) ..."
          % (label, iterations[1], qtr.size, int(fires.sum()), length_pool.size), flush=True)
    Xq, _ = features.build_matrix(length_df.iloc[qtr], branch)
    qreg = M.train_q_median(Xq, length_df["t"].to_numpy(float)[qtr], n_iter=iterations[1],
                            dir_raw_proba=oof_raw_proba[qtr_pool_pos])
    return qreg, dmodel, names, Xca


def _fold_groups(individual, chrom):
    """Returns the out-of-fold gating groups (``_out_of_fold_gate_fires``): people, except that HG002 (the only
    10x/20x source) and CHM1_CHM13 (46x) are split by chromosome, so each half's head sees low and high coverage. A
    spiked sample joins its person's group (``dataset.person_of_sample``), as it holds that person's reads."""
    person = _persons_of_samples(individual)
    always = np.isin(person, ALWAYS_TRAIN_INDIVIDUALS)
    return np.where(always, person + "|" + np.asarray(chrom, dtype=object), person)


def _categorize_low_cardinality(df):
    """Converts repeated string identifier columns to ``category`` dtype in place to cut RAM."""
    for col in ("genotyping_regime", "individual", "chrom"):
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].astype("category")
    return df


def _length_head_table(parquet, genotyping_regime, calibration_people, exclude_chroms=()):
    """Returns ``fit_heads``' ``length_head_table`` from another branch parquet of the same people: its rows of
    ``genotyping_regime``, the pool without the rows of ``calibration_people`` (``_calibration_people`` of the
    direction head's table, so both tables hold out the same people), and the rows' ``_fold_groups``."""
    df = _regime_rows(parquet, _columns_to_read(parquet, ("t", "chrom", "genotyping_regime", "individual")),
                      genotyping_regime, exclude_chroms)
    individual, chrom = df["individual"].to_numpy().astype(object), df["chrom"].to_numpy().astype(object)
    calib = _calib_mask(individual, chrom, SEED, calibration_people)
    return df, np.where(~calib)[0], _fold_groups(individual, chrom)


def _columns_to_read(parquet, extra_columns):
    """Returns the columns of ``parquet`` that building every feature reads (``features.raw_columns_needed``) or that
    are in ``extra_columns``, in the parquet's order."""
    need = set(features.raw_columns_needed(features.FULL_FEATURES)) | set(extra_columns)
    return [c for c in pq.ParquetFile(parquet).schema.names if c in need]


def _regime_rows(parquet, columns, genotyping_regime, exclude_chroms=(), filters=()):
    """Returns the ``genotyping_regime`` rows of ``parquet`` that pass the further PyArrow ``filters`` (``columns``
    only, default RangeIndex), without the rows of ``exclude_chroms`` (cross-validation's test chromosomes,
    ``tune_regime_settings.py``).

    Pushes the filters down to PyArrow so non-matching row groups and rows are never materialized in pandas.
    """
    filters = [("genotyping_regime", "=", genotyping_regime)] + list(filters)
    if exclude_chroms:
        filters.append(("chrom", "not in", sorted(exclude_chroms)))
    df = pd.read_parquet(parquet, columns=columns, filters=filters)
    return _categorize_low_cardinality(df.reset_index(drop=True))


def fit_genotyping_regime(genotyping_regime, data_dir, train_cap, parquet_subdir="parquet",
                          length_head_parquet_subdir=None, hom_ref_locus_direction_training_rows=None,
                          quota_by_motif_size_category=False, balance_too_long_and_too_short_by_called_size=False,
                          hom_ref_importance_weight="none", direction_calibration=None,
                          spiked_sample_weight=None, exclude_chroms=(), full_train_cap=None):
    """Fits the q-median + direction heads for one genotyping_regime on its full real-data pool, or, with
    ``exclude_chroms`` (cross-validation), on its rows outside those chromosomes.

    With ``full_train_cap`` (cross-validation's fits at a smaller ``train_cap``), every direction head (exported and
    gating) keeps the proportions of a fit of its own pool at ``full_train_cap``:
    ``hom_ref_locus_direction_training_rows`` and ``spiked_sample_weight`` (the full-size settings) are scaled to its
    pool at ``train_cap`` (``fit_heads``).

    Holds out the calibration rows, mostly whole people (``_calib_mask``), then fits with ``fit_heads``
    on every chromosome at the regime's ``ITERATIONS_BY_REGIME``. Reads
    ``data_dir/<parquet_subdir>/<branch>.parquet`` (``dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION``) and
    trains the direction head on its per-allele ``dir_code`` label. With ``length_head_parquet_subdir`` (another
    population's subdir, e.g. "parquet" while ``parquet_subdir`` is "parquet_all_loci"), the q-median head draws its
    rows from that table instead (``fit_heads``' ``length_head_table``), with the same calibration people held out.

    With ``hom_ref_locus_direction_training_rows`` (an all-loci ``parquet_subdir`` and the variant-locus table as
    ``length_head_parquet_subdir``), the direction heads draw their variant-locus rows from the variant-locus table,
    sampled as the variant-locus recipe samples them (for the exported head, the same rows as a model trained on that
    table, since both tables hold out the same people), plus a quota sample of this many rows of the all-loci table
    at loci where the truth equals the reference (``fit_heads``). On the all-loci table alone the training cap leaves
    about half as many expansion rows, and the direction head underfits them. Calibration still uses the all-loci
    table's representative rows. With ``quota_by_motif_size_category``, every head's training rows are spread evenly
    over the nine motif-size categories (``fit_heads``). With ``balance_too_long_and_too_short_by_called_size``, the
    direction heads and their TOO_LONG and TOO_SHORT calibrators give too-long and too-short rows equal weight in each
    called-size bin from 150 bp up (``fit_heads``).

    Returns:
        ``(qreg, dmodel, branch, feature_names, X_check)`` where ``X_check`` is a
        small calib slice used only for round-trip verification.
    """
    branch = features.GENOTYPING_REGIME_BRANCH[genotyping_regime]
    parquet = os.path.join(data_dir, parquet_subdir, "%s.parquet" % branch)
    variant_locus_inputs = set() if hom_ref_locus_direction_training_rows is None else {"variant_locus"}
    cols = _columns_to_read(parquet, variant_locus_inputs | {"t", "dir_code", "chrom", "genotyping_regime",
                                                             "individual", "representative"})
    missing_columns = sorted(({"dir_code", "individual", "representative"} | variant_locus_inputs) - set(cols))
    if missing_columns:
        raise SystemExit("ERROR: %s has no %s column(s); re-assemble it with %s" % (
            parquet, ", ".join(missing_columns),
            dataset.command_that_builds_branch_parquets(data_dir, parquet_subdir)))
    df = _regime_rows(parquet, cols, genotyping_regime, exclude_chroms)
    print("  [%s] pool rows=%d" % (genotyping_regime, len(df)), flush=True)

    individual, chrom = df["individual"].to_numpy().astype(object), df["chrom"].to_numpy().astype(object)
    calibration_people = _calibration_people(individual, chrom, SEED)
    calib = _calib_mask(individual, chrom, SEED, calibration_people)
    print("  [%s] calibration rows: %s" % (genotyping_regime, df[calib].groupby("individual", observed=True)["chrom"].agg(
        lambda c: "all" if c.nunique() > 1 else "chr%s" % c.iloc[0]).to_dict()), flush=True)
    # Calibration estimates frequencies, so it uses only the representative rows; the training-only
    # quota top-up rows (dataset._cap_rows_per_genotyping_regime) join training only.
    representative = df["representative"].to_numpy(bool)
    held_cap = max(1, train_cap // 5) if train_cap else None
    train_pool, calib_rows = np.where(~calib)[0], _cap(np.where(calib & representative)[0], held_cap, SEED + 2)
    length_head_table = None
    target_hom_to_var_ratio = None
    if hom_ref_locus_direction_training_rows is not None:
        # One frame: the variant-locus table's rows first (at the same positions as in that table, so its pool and
        # quota sample are the variant-locus recipe's), then the all-loci table's rows at loci where the truth equals
        # the reference outside the calibration people, then its calibration rows. The variant-locus table's pool is
        # also the q-median head's (``--length-head-training-population variant_loci``).
        var_mask = df["variant_locus"].to_numpy(bool)
        if hom_ref_importance_weight != "none":
            rep_non_calib = ~calib & representative
            n_rep_var = int((rep_non_calib & var_mask).sum())
            n_rep_hom = int((rep_non_calib & ~var_mask).sum())
            if n_rep_var > 0 and n_rep_hom > 0:
                target_hom_to_var_ratio = n_rep_hom / n_rep_var
        length_parquet = os.path.join(data_dir, length_head_parquet_subdir, "%s.parquet" % branch)
        hom_ref_locus_pool = np.where(~calib & ~var_mask)[0]
        all_loci_parts = [df.iloc[hom_ref_locus_pool], df.iloc[calib_rows]]
        del df
        variant_locus_df = _regime_rows(length_parquet, cols, genotyping_regime, exclude_chroms)
        n_variant_locus = len(variant_locus_df)
        variant_locus_pool = np.where(~_calib_mask(variant_locus_df["individual"].to_numpy().astype(object),
                                                   variant_locus_df["chrom"].to_numpy().astype(object), SEED,
                                                   calibration_people))[0]
        df = pd.concat([variant_locus_df] + all_loci_parts, ignore_index=True)
        del variant_locus_df, all_loci_parts
        train_pool = np.concatenate([variant_locus_pool, n_variant_locus + np.arange(hom_ref_locus_pool.size)])
        calib_rows = n_variant_locus + hom_ref_locus_pool.size + np.arange(calib_rows.size)
        fold_groups = _fold_groups(df["individual"].to_numpy().astype(object), df["chrom"].to_numpy().astype(object))
        length_head_table = (df, variant_locus_pool, fold_groups)
        print("  [%s] direction pool: %d variant-locus rows from %s + %d rows at loci where the truth equals the "
              "reference; q-median head rows from the former" % (
                  genotyping_regime, variant_locus_pool.size, length_parquet, hom_ref_locus_pool.size), flush=True)
    else:
        fold_groups = _fold_groups(individual, chrom)
        if length_head_parquet_subdir not in (None, parquet_subdir):
            length_parquet = os.path.join(data_dir, length_head_parquet_subdir, "%s.parquet" % branch)
            length_head_table = _length_head_table(length_parquet, genotyping_regime, calibration_people,
                                                   exclude_chroms)
            print("  [%s] q-median head rows from %s: pool rows=%d" % (
                genotyping_regime, length_parquet, length_head_table[1].size), flush=True)
    qreg, dmodel, names, Xca = fit_heads(
        df, train_pool, calib_rows, fold_groups, branch, train_cap,
        ITERATIONS_BY_REGIME[genotyping_regime], genotyping_regime, length_head_table=length_head_table,
        hom_ref_locus_direction_training_rows=hom_ref_locus_direction_training_rows,
        quota_by_motif_size_category=quota_by_motif_size_category,
        balance_too_long_and_too_short_by_called_size=balance_too_long_and_too_short_by_called_size,
        hom_ref_importance_weight=hom_ref_importance_weight,
        target_hom_to_var_ratio=target_hom_to_var_ratio,
        direction_calibration=direction_calibration, spiked_sample_weight=spiked_sample_weight,
        full_train_cap=full_train_cap)
    # A seeded sample spans the calibration people and chromosomes; the first rows would be one
    # person's first loci and exercise few tree paths.
    return qreg, dmodel, branch, names, Xca.sample(min(5000, len(Xca)), random_state=SEED)


def _sha256_of_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_provenance(data_dir, settings_by_regime, training_args):
    """Returns ``{regime: what it is trained from}`` for the regimes of ``settings_by_regime``: the command, the
    regime's training tables (its branch's table in each of its ``training_parquet_subdirs``) and the code version.

    Stored per regime under the model's ``training_provenance`` key (ExpansionHunter skips unknown top-level
    objects), so a shipped model can be traced back to, and retrained from, its exact inputs. Each table is hashed
    once, however many regimes train from it. The working tree's uncommitted changes are identified by the sha256 of
    ``git diff HEAD``; commit them before training a model that will ship so the code can be recovered. The data
    folder is recorded relative to this repo (or by its name alone when it is elsewhere), because the model ships in
    ExpansionHunter and a local absolute path would name the machine it was trained on.
    """
    def git(*cmd):
        return subprocess.run(["git", "-C", HERE] + list(cmd), capture_output=True, text=True, check=True).stdout
    diff = git("diff", "HEAD")
    commit = git("rev-parse", "HEAD").strip()
    tables_by_regime = {regime: [os.path.join(subdir, "%s.parquet" % features.GENOTYPING_REGIME_BRANCH[regime])
                                 for subdir in sorted(training_parquet_subdirs([settings]))]
                        for regime, settings in settings_by_regime.items()}
    sha256_by_table = {table: _sha256_of_file(os.path.join(data_dir, table))
                       for table in sorted({t for tables in tables_by_regime.values() for t in tables})}
    return {regime: {
        "command": " ".join(["train.py"] + training_args),
        "data_dir": (os.path.relpath(os.path.abspath(data_dir), HERE)
                     if os.path.abspath(data_dir).startswith(HERE + os.sep) else os.path.basename(os.path.abspath(data_dir))),
        "training_table_sha256": {table: sha256_by_table[table] for table in tables_by_regime[regime]},
        "model_repo_commit": commit,
        "model_repo_uncommitted_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        "trained_on": datetime.date.today().isoformat(),
    } for regime, settings in settings_by_regime.items()}


# The settings a --recipe file can give each genotyping regime, with their defaults: train.py's options of the same
# names (dashes as underscores), which without --recipe apply to every regime trained.
RECIPE_DEFAULTS = {"training_population": "variant_loci", "length_head_training_population": None,
                   "hom_ref_locus_direction_training_rows": None, "quota_by_motif_size_category": False,
                   "full_nonspanning_balance_too_long_and_too_short_by_called_size": False,
                   "hom_ref_importance_weight": "none", "direction_calibration": None,
                   "spiked_sample_direction_weight": None}


def settings_problem(settings):
    """Why a regime's training settings can't be used together, or None."""
    rows = settings["hom_ref_locus_direction_training_rows"]
    if rows is not None:
        if rows <= 0:
            return "hom_ref_locus_direction_training_rows must be a positive number of rows, such as 500000"
        if settings["training_population"] != "all_loci" or settings["length_head_training_population"] != "variant_loci":
            return ("hom_ref_locus_direction_training_rows needs training_population all_loci and "
                    "length_head_training_population variant_loci (the variant-locus table supplies the variant-locus "
                    "rows)")
    if settings["hom_ref_importance_weight"] != "none" and rows is None:
        return "hom_ref_importance_weight requires hom_ref_locus_direction_training_rows"
    if (settings["full_nonspanning_balance_too_long_and_too_short_by_called_size"]
            and settings["direction_calibration"] in ("logit", "full_logit")):
        return ("full_nonspanning_balance_too_long_and_too_short_by_called_size weights only the isotonic calibration, "
                "so it can't be combined with direction_calibration %s, which would ignore the weights"
                % settings["direction_calibration"])
    return None


def regime_settings_from_recipe(recipe):
    """``{regime: settings}`` in ``features.GENOTYPING_REGIMES`` order from a recipe (``{regime: {key: value}}``), each
    regime's settings being ``RECIPE_DEFAULTS`` updated with its recipe entries.

    Raises:
        ValueError: on an unknown regime or setting, or settings that can't be used together.
    """
    unknown_regimes = sorted(set(recipe) - set(features.GENOTYPING_REGIMES))
    if unknown_regimes:
        raise ValueError("unknown genotyping regimes in the recipe: %s" % unknown_regimes)
    settings_by_regime = {}
    for regime in features.GENOTYPING_REGIMES:
        if regime not in recipe:
            continue
        unknown = sorted(set(recipe[regime]) - set(RECIPE_DEFAULTS))
        if unknown:
            raise ValueError("unknown settings for %s in the recipe: %s (known: %s)"
                             % (regime, unknown, list(RECIPE_DEFAULTS)))
        settings = dict(RECIPE_DEFAULTS, **recipe[regime])
        problem = settings_problem(settings)
        if problem:
            raise ValueError("%s: %s" % (regime, problem))
        settings_by_regime[regime] = settings
    return settings_by_regime


def parquet_subdirs_of(settings):
    """``(parquet_subdir, length_head_parquet_subdir)`` of a regime's settings' training populations, the second
    None without a length_head_training_population."""
    length_head_population = settings["length_head_training_population"]
    return (dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION[settings["training_population"]],
            None if length_head_population is None
            else dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION[length_head_population])


def training_parquet_subdirs(settings_list):
    """The set of parquet subdirs (``parquet_subdirs_of``) that regimes with any of ``settings_list`` train from."""
    return {s for settings in settings_list for s in parquet_subdirs_of(settings) if s}


def fit_genotyping_regime_from_settings(genotyping_regime, data_dir, train_cap, settings, exclude_chroms=(),
                                        full_train_cap=None):
    """``fit_genotyping_regime`` with a regime's settings (``{RECIPE_DEFAULTS key: value}``); the
    full_nonspanning_balance_too_long_and_too_short_by_called_size setting applies to the full_nonspanning regime only.
    """
    parquet_subdir, length_head_parquet_subdir = parquet_subdirs_of(settings)
    return fit_genotyping_regime(
        genotyping_regime, data_dir, train_cap, parquet_subdir=parquet_subdir,
        length_head_parquet_subdir=length_head_parquet_subdir,
        hom_ref_locus_direction_training_rows=settings["hom_ref_locus_direction_training_rows"],
        quota_by_motif_size_category=settings["quota_by_motif_size_category"],
        balance_too_long_and_too_short_by_called_size=(
            settings["full_nonspanning_balance_too_long_and_too_short_by_called_size"]
            and genotyping_regime == features.GENOTYPING_REGIME_FULL_NONSPANNING),
        hom_ref_importance_weight=settings["hom_ref_importance_weight"],
        direction_calibration=settings["direction_calibration"],
        spiked_sample_weight=settings["spiked_sample_direction_weight"], exclude_chroms=exclude_chroms,
        full_train_cap=full_train_cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    parser.add_argument("--out", help="default: model/genotype_quality_model_from_HG002_and_CHM1_CHM13.<today>.json.gz, "
                                      "with any non-default --training-population / "
                                      "--length-head-training-population / --hom-ref-locus-direction-training-rows / "
                                      "--quota-by-motif-size-category / "
                                      "--full-nonspanning-balance-too-long-and-too-short-by-called-size / "
                                      "--hom-ref-importance-weight / --direction-calibration / "
                                      "--spiked-sample-direction-weight / "
                                      "subset of --regimes (as _only_<regime>...) before the date")
    parser.add_argument("--train-cap", type=int, default=1_000_000,
                        help="max training rows of each head of a genotyping_regime fit; a direction head's "
                             "--hom-ref-locus-direction-training-rows rows are drawn on top of it (0 = no cap)")
    parser.add_argument("--training-population", choices=sorted(dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION),
                        help="which assembled branch parquets to train on (dataset.py --training-population)")
    parser.add_argument("--length-head-training-population",
                        choices=sorted(dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION),
                        help="which assembled branch parquets the q-median (length-correction) head draws its rows "
                             "from (default: --training-population); e.g. variant_loci with --training-population "
                             "all_loci trains the direction head on all loci and the length correction on the "
                             "variant-locus rows it is measured on")
    parser.add_argument("--hom-ref-locus-direction-training-rows", type=int,
                        help="with --training-population all_loci and --length-head-training-population variant_loci: "
                             "train the direction head on the variant-locus recipe's own training sample (up to "
                             "--train-cap rows of the variant-locus table) plus this many rows of the all-loci table at "
                             "loci where the truth equals the reference, such as 500000 (default: a quota sample of the "
                             "all-loci table, which keeps about half as many expansion rows); calibration still uses "
                             "the all-loci table")
    parser.add_argument("--quota-by-motif-size-category", action="store_true",
                        help="quota-sample the training rows with one cell per motif-size category (%s bp) x called "
                             "size bin, so each motif size gets its own quota; rare categories can fall short of it "
                             "where the branch tables' per-source cap kept few of their rows (default: homopolymer "
                             "or not x called size bin, where homopolymers take up to about 40 percent of the rows)"
                             % ", ".join(features.MOTIF_SIZE_CATEGORY_LABELS))
    parser.add_argument("--full-nonspanning-balance-too-long-and-too-short-by-called-size", action="store_true",
                        help="in the full_nonspanning regime (full-genotyper alleles with no spanning reads "
                             "supporting the called size, which includes every full-genotyper allele longer than a "
                             "read), give the direction head's too-long and "
                             "too-short rows equal weight within each called-size bin starting at %s bp, in training "
                             "and in the pTooLong and pTooShort calibration, so a long call's size alone no longer "
                             "makes it likely too long; pOk's own calibrator stays unweighted, but the reported pOk and "
                             "the pOk < 0.5 gate can still move (the probabilities are normalized to sum to 1), and so "
                             "can calls shorter than the first edge, which share the regime's trees and calibrators "
                             "(default: unweighted)"
                             % ", ".join(str(edge) for edge in TOO_LONG_TOO_SHORT_BALANCING_CALLED_BP_BIN_EDGES))
    parser.add_argument("--hom-ref-importance-weight", choices=HOM_REF_IMPORTANCE_WEIGHT_MODES,
                        help="with --hom-ref-locus-direction-training-rows: upweight hom-ref-locus rows in the "
                             "direction head by the factor that makes their total weight match the representative "
                             "all-loci hom-ref:variant ratio ('ratio'), or by its square root ('sqrt_ratio', which "
                             "puts the total ratio at the geometric mean of the sampled and representative ratios), "
                             "preventing the training prior shift from distorting eh==ref probabilities and logit "
                             "calibration (default: none)")
    parser.add_argument("--direction-calibration", choices=("logit", "full_logit", "isotonic"),
                        help="direction-head calibration: 'logit' (6-parameter positive-diagonal), 'full_logit' "
                             "(12-parameter unconstrained, as in the full_genotyper regimes of ExpansionHunter's "
                             "20261216 model) or 'isotonic' (default: model.fit_direction_calibration's choice)")
    parser.add_argument("--spiked-sample-direction-weight", type=float,
                        help="multiply the direction-head weight of spiked samples' rows (simulated disease-locus "
                             "expansions) by this factor, so that hom-ref-locus rows do not teach the head to doubt "
                             "expanded calls (default: unweighted)")
    parser.add_argument("--recipe",
                        help="a JSON file giving each genotyping regime to train its own settings, {regime: {setting: "
                             "value}}, the settings being this script's options of the same names (dashes as "
                             "underscores, %s); a regime's unlisted settings take the options' defaults. Trains every "
                             "regime the file lists, in one run, so a model whose regimes need different recipes comes "
                             "from one command (needs --out; can't be combined with those options or --regimes)"
                             % ", ".join(RECIPE_DEFAULTS))
    parser.add_argument("--regimes", nargs="+", choices=features.GENOTYPING_REGIMES,
                        help="train only these genotyping regimes (default: all three); skips fitting regimes that "
                             "will be discarded when combining two models with "
                             "combine_genotyping_regimes_of_two_models.py")
    parser.set_defaults(**RECIPE_DEFAULTS)
    args = parser.parse_args()
    if args.recipe:
        given = [key for key in RECIPE_DEFAULTS if getattr(args, key) != RECIPE_DEFAULTS[key]]
        if given or args.regimes:
            parser.error("--recipe sets each regime's settings; drop %s"
                         % ", ".join("--" + key.replace("_", "-") for key in given + (["regimes"] if args.regimes else [])))
        if not args.out:
            parser.error("--recipe needs --out")
        with open(args.recipe) as f:
            recipe = json.load(f)
        try:
            settings_by_regime = regime_settings_from_recipe(recipe)
        except ValueError as e:
            parser.error(str(e))
    else:
        settings = {key: getattr(args, key) for key in RECIPE_DEFAULTS}
        problem = settings_problem(settings)
        if problem:
            parser.error(problem)
        regimes = ([r for r in features.GENOTYPING_REGIMES if r in set(args.regimes)]
                   if args.regimes else list(features.GENOTYPING_REGIMES))
        settings_by_regime = {regime: settings for regime in regimes}
        args.out = args.out or _default_out(regimes=regimes, **settings)
    # Before training, so a bad --out path fails at once.
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # Refuse to train on parquets that are missing or older than their upstream JSON/TSV sources.
    for subdir in sorted(training_parquet_subdirs(settings_by_regime.values())):
        dataset.assert_parquets_up_to_date(args.data_dir, parquet_subdir=subdir)

    genotyping_regimes_json = {}
    # Before fitting, so a commit, code edit or table rebuild made during the hours of fitting is not recorded as the
    # code and tables the model was trained with.
    provenance = training_provenance(args.data_dir, settings_by_regime, sys.argv[1:])
    feat_names = {features.BRANCH_QUICK: features.feature_names(features.BRANCH_QUICK),
                  features.BRANCH_FULL: features.feature_names(features.BRANCH_FULL)}
    for genotyping_regime, settings in settings_by_regime.items():
        print("==== %s ====" % genotyping_regime, flush=True)
        print("  [%s] settings: %s" % (genotyping_regime, json.dumps(settings, sort_keys=True)), flush=True)
        qreg, dmodel, branch, names, X_check = fit_genotyping_regime_from_settings(
            genotyping_regime, args.data_dir, args.train_cap or None, settings)
        feat_names[branch] = names
        genotyping_regimes_json[genotyping_regime] = M.serialize_genotyping_regime(qreg, dmodel)
        M.verify_genotyping_regime(genotyping_regime, qreg, dmodel, genotyping_regimes_json[genotyping_regime], X_check)
        print("  [%s] %d q-trees, %d dir-iters"
              % (genotyping_regime, len(genotyping_regimes_json[genotyping_regime]["q_median"]["trees"]),
                 len(genotyping_regimes_json[genotyping_regime]["direction"]["trees"])), flush=True)
        del qreg, dmodel, X_check
        provenance[genotyping_regime].update(settings=settings, train_cap=args.train_cap,
                                             recipe=recipe if args.recipe else None)

    model = {"format_version": FORMAT_VERSION,
             "feature_names": {"quick": feat_names["quick"], "full": feat_names["full"]},
             "genotyping_regimes": genotyping_regimes_json,
             "training_provenance": provenance}

    with open(args.out, "wb") as f:
        f.write(M.gzipped_json(model))
    print("\nwrote %s (%d quick / %d full features, gz %d bytes)"
          % (args.out, len(feat_names["quick"]), len(feat_names["full"]), os.path.getsize(args.out)), flush=True)


if __name__ == "__main__":
    main()
