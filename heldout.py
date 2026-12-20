"""Cross-population held-out benchmark: apply the EXPORTED model to the 81 held-out samples.

The deployed model is loaded straight from its ``.json[.gz]`` -- the exact format ExpansionHunter
consumes -- and applied (NO fitting, no re-training) to the 81 held-out short-read samples in
``SAMPLES`` that are entirely absent from the training pool (the samples that train alongside
HG002+CHM1_CHM13 are listed in ``dataset.PROMOTED_HELDOUT_SAMPLES``), scored against their truth.
This is the realistic "train on some samples, apply to new samples" test. A single optimized-streaming source per sample (the
TRExplorer v2.1 catalog, ``dataset.EH_RESULTS_ROOT``) supplies all three genotyping regimes via routing: its
``QuickGenotype`` rows are the ``quick`` regime and its full-genotyper-fallback rows split into
``full_spanning`` / ``full_nonspanning``.

corrected call = ``round(eh / LCF)`` (q-median head); the gate applies it only where ``pOk < 0.5``
(direction head), else keeps raw EH. The MAE is a running sum, but the exact pooled median retains
every kept allele's ``|error|`` in RAM (bounded by ``--max-alleles-per-sample`` per sample and genotyping
regime), so peak memory grows with the total kept alleles. ``main()`` writes a standalone ``report/heldout.json`` benchmark dump.
The report's held-out HPRC section is NOT fed from that file -- it is produced by
``gen_datasets.py --dataset heldout_hprc``, which reuses ``run_eval`` here to emit the
``report/eval_heldout_hprc.json`` / ``report/stacked_heldout_hprc.json`` artifacts ``report.py`` consumes.
"""

import argparse
import datetime
import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import dataset
import features
import metrics
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))
# The default held-out data folder holding real_43/ (this script's, compare_models.py's, gen_datasets.py's and
# report.py's): train_model.sh's default HELDOUT_DATA_DIR, the held-out tree of the shipped model's extraction. Several
# of these exist side by side, one per EH build / truth version, so the one that matches the model being scored has to
# be named rather than assumed: scoring a model against a different extraction than it was trained for silently
# measures rows that extraction changed.
DEFAULT_HELDOUT_DATA_DIR = os.path.join(HERE, "data_eval_43.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth")

# The 81 held-out short-read samples (absent from the training pool): the 138 1kGP samples with a
# DipCall high-confidence BED, a truth-genotypes TSV and a Broad short-read CRAM, minus the 49 of
# them that train alongside HG002+CHM1_CHM13 (``dataset.PROMOTED_HELDOUT_SAMPLES``; see there for how
# the split was chosen on 2026-09-25 and updated on 2026-09-28 and 2026-10-01), and minus the 8 whose DipCall truth
# lost almost all of chrX/chrY (listed in str-truth-set-v2's
# filter_vcfs_v2/samples_excluded_from_downstream_analyses.tsv). Includes the 30 samples held out
# before 2026-09-25 and the ten pOk fast-path diagnosis samples.
SAMPLES = [
    "HG00423", "HG00438", "HG00514", "HG00544", "HG00558", "HG00597", "HG00609", "HG00639",
    "HG00642", "HG00673", "HG00733", "HG00735", "HG00738", "HG00741", "HG01071", "HG01099",
    "HG01109", "HG01114", "HG01175", "HG01243", "HG01252", "HG01255", "HG01261", "HG01358",
    "HG01361", "HG01496", "HG01884", "HG01891", "HG01940", "HG01952", "HG01969", "HG01975",
    "HG01978", "HG01981", "HG01993", "HG02004", "HG02015", "HG02027", "HG02056", "HG02074",
    "HG02132", "HG02145", "HG02148", "HG02257", "HG02280", "HG02293", "HG02300", "HG02514",
    "HG02523", "HG02572", "HG02587", "HG02602", "HG02630", "HG02668", "HG02698", "HG02717",
    "HG02723", "HG02735", "HG02738", "HG02809", "HG02818", "HG02886", "HG02984", "HG03017",
    "HG03050", "HG03098", "HG03486", "HG03516", "HG03540", "HG03579", "HG03654", "HG03683",
    "HG03704", "HG03834", "HG03942", "HG04157", "HG04160", "HG04184", "HG04187", "HG04199",
    "NA19240",
]

# The ten pOk fast-path diagnosis samples among SAMPLES. They were never trained on, but they were used
# during model development to diagnose defects and compare candidate features, so compare_models also
# reports its result without them.
FASTPATH_DIAGNOSIS_SAMPLES = (
    "HG00738", "HG01940", "HG01975", "HG01993", "HG02004", "HG02015", "HG02074", "HG02293", "HG03654",
    "HG03942",
)


def build_sample(sample, data_dir, force, keep_hom_ref_loci=False):
    """Downloads + joins one held-out sample and writes its per-sample parquet.

    ``sample`` is both the sample label of its ``dataset.EH_RESULTS_ROOT`` folder and its truth sample id.
    ``keep_hom_ref_loci`` is passed to ``dataset.extract_rows_and_join_truth``.
    """
    out_path = os.path.join(data_dir, "real_43", "%s.parquet" % sample)
    dl_dir = os.path.join(data_dir, "real_43", "_downloads", sample)
    merged = dataset.build_per_source_parquet(out_path, sample, sample, sample, sample, dl_dir, dl_dir, force,
                                              keep_hom_ref_loci)
    if merged is not None:
        print("    %d rows (%d matched truth)" % (len(merged), int(merged["true"].notna().sum())), flush=True)
    return out_path


EPS = 1e-9              # distance-change tolerance for the helped/hurt comparison
VIOLIN_PER_SAMPLE = 6000  # per-sample cap on the (reduction, pOk) pairs kept for the violins


def _new_acc():
    # sum_* feed the MAE; err_* hold the per-allele |error| (float32) for an exact pooled median;
    # helped_*/hurt_*/n_* count, per pOk stratum, how many alleles the LCF would move closer to
    # (helped) / further from (hurt) the truth than raw EH -- evaluated on EVERY allele, so the
    # pOk>=0.5 stratum shows what the gate avoids by keeping raw EH there. Homopolymer (1 bp motif)
    # loci are EXCLUDED from every scalar metric and from the red/pok/lcf violin sample (they are
    # summarized on their own in the by-motif-size violins); only the mred/mpok/motif sample keeps
    # them. red/pok/lcf_all = capped per-allele (signed error reduction, pOk, predicted LCF) over the
    # full pOk range (non-homopolymer); mred/mpok/motif_all = the same reduction + pOk + motif size in
    # bp over ALL loci, for the by-motif-size violins.
    # h_* are the homopolymer-only (1 bp motif) counterparts of n/sum_db/sum_da/err, for the separate
    # homopolymer MAE bar chart (everything else above is non-homopolymer).
    # pdiff_all / h_pdiff_all = per-allele direction-head lean (pTooLong - pTooShort), sampled +
    # per-sample capped exactly like red/pok/lcf, for the by-lean error-reduction violins.
    # pok_correct = 3-class argmax accuracy over OK / TOO_LONG / TOO_SHORT; gate_correct = accuracy of
    # the decision the gate actually makes (pOk < 0.5 vs "the call is not OK"). per_sample holds, per
    # sample, [n, sum of gated |error|, homopolymer n, homopolymer sum of gated |error|] so
    # compare_models can pair the two models sample by sample and drop sample subsets exactly.
    # per_sample_by_motif_size_category holds, per sample, one row per features.MOTIF_SIZE_CATEGORY_LABELS
    # of [n, sum of raw |error|, sum of gated |error|] over ALL loci (homopolymers are category "1").
    return dict(n=0, sum_db=0.0, sum_da=0.0, ex_eh=0, ex_gated=0, pok_correct=0, gate_correct=0,
                diploid_n=0, diploid_sum_db=0.0, diploid_sum_da=0.0,
                err_raw=[], err_gated=[],
                n_lt=0, helped_lt=0, hurt_lt=0, n_ge=0, helped_ge=0, hurt_ge=0,
                red_all=[], pok_all=[], lcf_all=[], pdiff_all=[], mred_all=[], mpok_all=[], motif_all=[],
                h_n=0, h_sum_db=0.0, h_sum_da=0.0, h_err_raw=[], h_err_gated=[],
                h_diploid_n=0, h_diploid_sum_db=0.0, h_diploid_sum_da=0.0,
                h_pok_correct=0, h_gate_correct=0,
                h_n_lt=0, h_helped_lt=0, h_hurt_lt=0, h_n_ge=0, h_helped_ge=0, h_hurt_ge=0,
                h_red_all=[], h_pok_all=[], h_lcf_all=[], h_pdiff_all=[], per_sample={},
                per_sample_diploid={}, per_sample_by_motif_size_category={})


def _violin_rows(n):
    """Returns the indices of the rows kept for the violins out of ``n``: all of them, or a seeded uniform sample of
    ``VIOLIN_PER_SAMPLE`` (sorted), so rows in genomic order are drawn from every chromosome."""
    if n <= VIOLIN_PER_SAMPLE:
        return np.arange(n)
    return np.sort(np.random.default_rng(20260616).choice(n, VIOLIN_PER_SAMPLE, replace=False))


def _sampled(a, idx):
    # float64, not float32: the report bins these by strict pOk/LCF thresholds, and an emitted 0.900
    # stored as float32 reads back as 0.8999999761581421, landing in the "< 0.9" violin.
    return a[idx].astype(np.float64)


def _truth_paired_by_size(calls, true, locus_ids):
    """Returns the truth allele (of ``true``) that each of ``calls`` pairs with by size among the rows of its locus
    (``locus_ids``).

    Each locus's truth alleles pair with its raw calls in row order, but a correction can reverse its two calls, so
    the unphased genotype the gate emits is paired with the truth by size, as accuracy_by_size pairs it.
    """
    import accuracy_by_size  # here, not at the top, since it imports matplotlib
    paired = np.empty_like(true)
    paired[accuracy_by_size._truth_order_source(calls, true, pd.factorize(locus_ids)[0])] = true
    return paired


def _accumulate_predictions(acc, sub, lcf, proba, sample_name):
    """Folds precomputed rounded ``(lcf, proba)`` predictions for ``sub`` into ``acc``."""
    eh = sub["eh"].to_numpy(float)
    true = sub["true"].to_numpy(float)
    motif = sub["motif_size"].to_numpy(float)
    # The corrected call is the whole-repeat size round(eh/LCF), as the report defines it and as
    # accuracy_by_size scores it; a continuous eh/LCF would count an LCF of 1.003 on an integer call
    # as helping or hurting although the call does not change.
    true_pred = np.round(eh / lcf)
    p_ok = proba[:, features.OK]
    corrected = np.where(p_ok < 0.5, true_pred, eh)        # gate: correct only low-confidence calls
    d_raw = np.abs(true - eh)
    d_gated = np.abs(true - corrected)
    d_corr = np.abs(true - true_pred)                      # ungated correction (helped/hurt + reduction)
    red = d_raw - d_corr                                   # signed error reduction (>0 = corrected closer)
    # Companion 2-allele diploid error: each gated call against the truth allele it pairs with by size among its
    # locus's calls in ``sub`` (``_truth_paired_by_size``; a locus whose two alleles fall in different genotyping
    # regimes keeps its row order, so no regime is scored on another regime's correction). For a diploid homozygous
    # call, the single emitted (pOk, LCF) applies to both copies, so add the non-selected truth allele's error
    # (hom_twin_true) when present.
    twin_true = (sub["hom_twin_true"].to_numpy(float) if "hom_twin_true" in sub.columns
                 else np.full(len(sub), np.nan))
    has_twin = np.isfinite(twin_true)
    n_dip_row = 1 + has_twin.astype(int)
    d_raw_dip_row = d_raw + np.where(has_twin, np.abs(twin_true - eh), 0.0)
    d_gated_dip_row = (np.abs(_truth_paired_by_size(corrected, true, sub["locus_id"].to_numpy()) - corrected)
                       + np.where(has_twin, np.abs(twin_true - corrected), 0.0))
    dir_code_all = sub["dir_code"].to_numpy(int)
    homo = motif == 1
    totals = acc["per_sample"].setdefault(sample_name, [0, 0.0, 0, 0.0])
    totals[0] += int((~homo).sum())
    totals[1] += float(d_gated[~homo].sum())
    totals[2] += int(homo.sum())
    totals[3] += float(d_gated[homo].sum())
    dip_totals = acc["per_sample_diploid"].setdefault(sample_name, [0, 0.0, 0, 0.0])
    dip_totals[0] += int(n_dip_row[~homo].sum())
    dip_totals[1] += float(d_gated_dip_row[~homo].sum())
    dip_totals[2] += int(n_dip_row[homo].sum())
    dip_totals[3] += float(d_gated_dip_row[homo].sum())
    by_category = acc["per_sample_by_motif_size_category"].setdefault(
        sample_name, np.zeros((len(features.MOTIF_SIZE_CATEGORY_LABELS), 3)))
    category = features.motif_size_category(motif)
    for column, values in ((0, np.ones(motif.size)), (1, d_raw), (2, d_gated)):
        np.add.at(by_category[:, column], category, values)

    # By-motif-size violin sample: keep ALL loci (incl. homopolymers). Seeded sample => bounded, deterministic.
    midx = _violin_rows(red.size)
    acc["mred_all"].append(_sampled(red, midx))
    acc["mpok_all"].append(_sampled(p_ok, midx))
    acc["motif_all"].append(_sampled(motif, midx))

    # Every scalar metric and the red/pok/lcf/pdiff violin sample, separately for homopolymer (1 bp motif) loci
    # ("h_" keys, for the separate homopolymer charts) and all other loci (unprefixed keys).
    for prefix, stratum in (("h_", homo), ("", ~homo)):
        if not stratum.any():
            continue
        db, dg, dc, p_ok_s = d_raw[stratum], d_gated[stratum], d_corr[stratum], p_ok[stratum]
        dir_code = dir_code_all[stratum]
        acc[prefix + "n"] += int(stratum.sum())
        acc[prefix + "sum_db"] += float(db.sum())
        acc[prefix + "sum_da"] += float(dg.sum())
        acc[prefix + "diploid_n"] += int(n_dip_row[stratum].sum())
        acc[prefix + "diploid_sum_db"] += float(d_raw_dip_row[stratum].sum())
        acc[prefix + "diploid_sum_da"] += float(d_gated_dip_row[stratum].sum())
        acc[prefix + "err_raw"].append(db.astype(np.float32))
        acc[prefix + "err_gated"].append(dg.astype(np.float32))
        acc[prefix + "pok_correct"] += int((np.argmax(proba[stratum], axis=1) == dir_code).sum())
        acc[prefix + "gate_correct"] += int(((p_ok_s < 0.5) == (dir_code != features.OK)).sum())
        # Would the LCF-corrected call be closer (helped) or further (hurt) than raw EH? Computed on every allele,
        # then split by pOk stratum: pOk<0.5 is where the gate APPLIES the correction; pOk>=0.5 is where it KEEPS
        # raw EH (so its hurt count is the regret avoided).
        lt = p_ok_s < 0.5
        for tag, mask in (("lt", lt), ("ge", ~lt)):
            acc["%sn_%s" % (prefix, tag)] += int(mask.sum())
            acc["%shelped_%s" % (prefix, tag)] += int((dc[mask] < db[mask] - EPS).sum())
            acc["%shurt_%s" % (prefix, tag)] += int((dc[mask] > db[mask] + EPS).sum())
        # Violin sample: (signed reduction, pOk, predicted LCF, pTooLong - pTooShort), per-sample capped.
        idx = _violin_rows(int(stratum.sum()))
        acc[prefix + "red_all"].append(_sampled(red[stratum], idx))
        acc[prefix + "pok_all"].append(_sampled(p_ok_s, idx))
        acc[prefix + "lcf_all"].append(_sampled(lcf[stratum], idx))
        acc[prefix + "pdiff_all"].append(_sampled(proba[stratum, 1] - proba[stratum, 2], idx))
    # Exact-match rates are reported for non-homopolymer loci only.
    acc["ex_eh"] += int((np.round(eh[~homo]) == np.round(true[~homo])).sum())
    acc["ex_gated"] += int((np.round(corrected[~homo]) == np.round(true[~homo])).sum())


def _stratum_summary(acc, prefix):
    """MAE / median / accuracy / helped-hurt summary of one motif stratum of ``acc`` (``prefix`` "h_" for
    homopolymer loci, "" for the others); ``{"n": 0}`` when the stratum has no alleles."""
    n = acc[prefix + "n"]
    if n == 0:
        return {"n": 0}
    dip_n = acc[prefix + "diploid_n"]
    dip_mae_raw = acc[prefix + "diploid_sum_db"] / dip_n if dip_n else float("nan")
    dip_mae_gated = acc[prefix + "diploid_sum_da"] / dip_n if dip_n else float("nan")
    dip_dist_red = (1.0 - dip_mae_gated / dip_mae_raw) if dip_n and dip_mae_raw > 0 else float("nan")
    return {"n": n,
            "mae_raw": acc[prefix + "sum_db"] / n, "mae_gated": acc[prefix + "sum_da"] / n,
            "diploid_n": dip_n, "diploid_mae_raw": dip_mae_raw, "diploid_mae_gated": dip_mae_gated,
            "diploid_dist_reduction": dip_dist_red,
            "median_raw": float(np.median(np.concatenate(acc[prefix + "err_raw"]))),
            "median_gated": float(np.median(np.concatenate(acc[prefix + "err_gated"]))),
            "p_ok_accuracy": acc[prefix + "pok_correct"] / n, "gate_decision_accuracy": acc[prefix + "gate_correct"] / n,
            "n_pok_lt": acc[prefix + "n_lt"], "helped_lt": acc[prefix + "helped_lt"], "hurt_lt": acc[prefix + "hurt_lt"],
            "n_pok_ge": acc[prefix + "n_ge"], "helped_ge": acc[prefix + "helped_ge"], "hurt_ge": acc[prefix + "hurt_ge"]}


def _by_motif_size_category(acc):
    """Returns ``{category label: {"n", "mae_raw", "mae_gated", "per_sample"}}`` over all loci (homopolymers are
    category "1"), for each ``features.MOTIF_SIZE_CATEGORY_LABELS`` category with alleles. ``per_sample`` maps each
    sample to ``{"n", "sum_gated_abs_error"}``, so compare_models can pair two models sample by sample."""
    by_sample = sorted(acc["per_sample_by_motif_size_category"].items())
    out = {}
    for i, label in enumerate(features.MOTIF_SIZE_CATEGORY_LABELS):
        n, sum_raw, sum_gated = (sum(totals[i, column] for _, totals in by_sample) for column in range(3))
        if n:
            out[label] = {"n": int(n), "mae_raw": float(sum_raw / n), "mae_gated": float(sum_gated / n),
                          "per_sample": {s: {"n": int(totals[i, 0]), "sum_gated_abs_error": float(totals[i, 2])}
                                         for s, totals in by_sample}}
    return out


def _finalize(acc, n_samples):
    n = acc["n"]
    per_sample = {}
    for s, totals in sorted(acc["per_sample"].items()):
        entry = dict(zip(("n", "sum_gated_abs_error", "homopolymer_n", "homopolymer_sum_gated_abs_error"), totals))
        entry.update(zip(("diploid_n", "diploid_sum_gated_abs_error", "homopolymer_diploid_n",
                          "homopolymer_diploid_sum_gated_abs_error"), acc["per_sample_diploid"][s]))
        per_sample[s] = entry
    homopolymer, by_motif_size_category = _stratum_summary(acc, "h_"), _by_motif_size_category(acc)
    if n == 0:
        return {"n": 0, "homopolymer": homopolymer, "per_sample": per_sample,
                "by_motif_size_category": by_motif_size_category}
    mae_raw, mae_gated = acc["sum_db"] / n, acc["sum_da"] / n
    return {
        **_stratum_summary(acc, ""), "n_samples": n_samples,
        "dist_reduction": (1.0 - mae_gated / mae_raw) if mae_raw > 0 else float("nan"),
        "exact_eh": acc["ex_eh"] / n, "exact_gated": acc["ex_gated"] / n,
        "homopolymer": homopolymer,
        "per_sample": per_sample,
        "by_motif_size_category": by_motif_size_category,
    }

def assert_parquets_carry_contract(paths):
    """Raises if any per-allele parquet no longer matches the current extractor/feature contract.

    Delegates to ``dataset.parquet_contract_complaint``, the SAME check the training path applies in
    ``_parquet_reusable`` / ``assert_parquets_up_to_date``, so the eval path cannot drift into
    accepting a parquet the training path would rebuild. Checking only column NAMES here used to let
    two conditions through: float32 feature columns (which then die inside ``build_matrix`` with the
    bare AssertionError this guard exists to prevent) and a missing ``has_own_quality_metrics``
    column, which does not fail at all -- ``dataset.label_and_filter`` falls back to keeping every
    row, so the benchmark silently scores the homozygous rank-1 alleles inference never produces.
    """
    complaints = {p: c for p, c in ((p, dataset.parquet_contract_complaint(p)) for p in paths) if c}
    if complaints:
        raise RuntimeError(
            "%d parquet(s) no longer match the current feature contract: %s."
            % (len(complaints), _rebuild_instructions(complaints)))


def assert_parquets_supply_features(paths, names, requested_by):
    """Raises if any per-allele parquet is missing one of ``names``.

    ``names`` is whatever list is about to be turned into a feature matrix -- the current
    ``features.py`` contract, or an older MODEL's declared list when that model is being applied (see
    ``run_eval``). ``requested_by`` names the source of the list, so the error says which side is
    asking for the column that is missing.
    """
    stale = features.missing_feature_columns(paths, names)
    if stale:
        raise RuntimeError(
            "%d parquet(s) are missing feature column(s) required by %s: %s."
            % (len(stale), requested_by,
               _rebuild_instructions({p: "missing %s" % m for p, m in stale.items()})))


def _rebuild_instructions(complaints):
    """Renders ``{path: complaint}`` as ``<path> <complaint> -- rebuild with: <command>`` lines.

    The rebuild command is chosen PER PATH (``dataset.rebuild_command_for``): ``heldout.py`` cannot
    rebuild a training-combo parquet under ``data/real_quick/`` and ``dataset.py`` cannot rebuild a
    held-out sample's, so naming one command for every path sends the reader to a no-op.
    """
    return "; ".join("%s %s -- rebuild with: %s" % (p, c, dataset.rebuild_command_for(p))
                     for p, c in sorted(complaints.items()))


EARLY_WARNING_FLAG_RATES = (0.01, 0.02, 0.05, 0.10)


def _tie_aware_recall(suspicion, n_calls, n_misses, rate):
    """Share of misses among the ``rate`` most suspicious calls; the calls tied at the cutoff share the remaining
    places evenly (what a random tie break gives on average).

    Args:
        suspicion: Distinct suspicion scores.
        n_calls: Number of calls with each score.
        n_misses: Number of misses among them.
        rate: Share of all calls flagged.
    """
    n_flag = int(rate * n_calls.sum())
    if n_flag == 0 or n_misses.sum() == 0:
        return float("nan")
    order = np.argsort(suspicion)[::-1]
    calls, misses = n_calls[order], n_misses[order]
    cumulative_calls = np.cumsum(calls)
    cutoff = int(np.searchsorted(cumulative_calls, n_flag))
    n_tied_places = n_flag - (cumulative_calls[cutoff] - calls[cutoff])
    return float((misses[:cutoff].sum() + misses[cutoff] * n_tied_places / calls[cutoff]) / n_misses.sum())


def _load_sampled_for_eval(parquet_path, needed_cols, cap):
    """Reads and labels one sample parquet for evaluation, sampling per genotyping regime BEFORE reading features.

    When ``cap`` is set, each genotyping regime (``quick``, ``full_spanning``, ``full_nonspanning``) is capped
    independently at ``cap`` eligible rows (so ``quick`` does not starve ``full_nonspanning``), taken as whole loci:
    the alleles a locus has in one regime are scored together, so its corrected genotype pairs with its truth by
    size (``_truth_paired_by_size``) as when the whole parquet is read. Reads only the narrow eligibility + regime
    columns first to select the exact seeded per-regime rows, gathers any homozygous rank-1 twins so
    ``dataset.label_and_filter`` folds their truth and records ``hom_twin_true``, then materializes only those rows
    from the feature batches. When no regime has more than ``cap`` eligible rows, the whole parquet is read.
    """
    pf = pq.ParquetFile(parquet_path)
    schema_cols = pf.schema_arrow.names
    schema_set = set(schema_cols)
    read_cols = [c for c in schema_cols if c in needed_cols]

    if cap and pf.metadata.num_rows > cap:
        elig_candidates = ("variant_locus", "locus_id", "eh", "true", "motif_size", "has_own_quality_metrics",
                           "genotyping_branch", "spanning_at_called")
        elig_cols = [c for c in elig_candidates if c in schema_set]
        elig_chunks = []
        elig_locus_chunks = []
        elig_regime_chunks = []
        twin_pos_by_locus = {}
        offset = 0
        for batch in pf.iter_batches(batch_size=262_144, columns=elig_cols):
            elig = batch.to_pandas()
            keep = (elig["variant_locus"].to_numpy(bool) if "variant_locus" in elig.columns
                    else np.ones(len(elig), dtype=bool))
            elig["chrom"] = dataset._chrom_from_locus(elig["locus_id"])
            _, _, _, valid, _, no_own = dataset.row_eligibility(elig)
            valid_base = keep & valid.to_numpy()
            valid_kept = valid_base & ~no_own.to_numpy()
            valid_twin = valid_base & no_own.to_numpy()
            kept_local = np.flatnonzero(valid_kept)
            if kept_local.size:
                elig_chunks.append(kept_local + offset)
                elig_locus_chunks.append(elig["locus_id"].to_numpy()[kept_local])
                elig_regime_chunks.append(np.asarray(features.genotyping_regime_of(
                    elig["genotyping_branch"].iloc[kept_local],
                    elig["spanning_at_called"].iloc[kept_local]), dtype=object))
            if valid_twin.any():
                twin_local = np.flatnonzero(valid_twin)
                twin_loci = elig["locus_id"].to_numpy()[twin_local]
                for loc, pos_idx in zip(twin_loci, twin_local + offset):
                    if loc not in twin_pos_by_locus:
                        twin_pos_by_locus[loc] = int(pos_idx)
            offset += len(elig)
        elig_positions = np.concatenate(elig_chunks) if elig_chunks else np.empty(0, dtype=np.int64)
        elig_loci = np.concatenate(elig_locus_chunks) if elig_locus_chunks else np.empty(0, dtype=object)
        elig_regimes = np.concatenate(elig_regime_chunks) if elig_regime_chunks else np.empty(0, dtype=object)

        chosen_parts = []
        chosen_loci_parts = []
        any_capped = False
        for regime in features.GENOTYPING_REGIMES:
            r_idx = np.flatnonzero(elig_regimes == regime)
            if not r_idx.size:
                continue
            if r_idx.size > cap:
                any_capped = True
                # Whole loci in a seeded random order, as many as fit within the cap.
                locus_codes = pd.factorize(elig_loci[r_idx])[0]
                locus_order = np.random.default_rng(20260616).permutation(locus_codes.max() + 1)
                n_loci = int(np.searchsorted(np.cumsum(np.bincount(locus_codes)[locus_order]), cap, side="right"))
                sel = r_idx[np.isin(locus_codes, locus_order[:n_loci])]
            else:
                sel = r_idx
            chosen_parts.append(elig_positions[sel])
            chosen_loci_parts.append(elig_loci[sel])

        if any_capped:
            chosen_rows = np.concatenate(chosen_parts)
            # Also gather any homozygous rank-1 twin rows so dataset.label_and_filter folds their truth
            # into the kept rank-0 rows identically to full-load.
            twin_rows = np.asarray([twin_pos_by_locus[loc] for loc in np.concatenate(chosen_loci_parts)
                                    if loc in twin_pos_by_locus], dtype=np.int64)
            all_rows = np.concatenate([chosen_rows, twin_rows])
            orig_slot_unsorted = np.concatenate([np.arange(len(chosen_rows), dtype=np.int64),
                                                 np.full(len(twin_rows), -1, dtype=np.int64)])

            order = np.argsort(all_rows)
            sorted_rows = all_rows[order]
            sorted_slot = orig_slot_unsorted[order]
            batches = []
            b_start = 0
            pos = 0
            n_sel = len(sorted_rows)
            for batch in pf.iter_batches(batch_size=65_536, columns=read_cols):
                b_end = b_start + batch.num_rows
                if pos < n_sel and sorted_rows[pos] < b_end:
                    end_pos = int(np.searchsorted(sorted_rows, b_end, side="left"))
                    local = sorted_rows[pos:end_pos] - b_start
                    batches.append(batch.take(pa.array(local)))
                    pos = end_pos
                b_start = b_end
                if pos >= n_sel:
                    break
            df_sorted = pa.Table.from_batches(batches).to_pandas()
            df_sorted["_sample_slot"] = sorted_slot
            df_labeled, _ = dataset.label_and_filter(df_sorted, keep_hom_twin_true=True)
            df_labeled = df_labeled.sort_values("_sample_slot", kind="mergesort").drop(
                columns=["_sample_slot"]).reset_index(drop=True)
            return df_labeled

    return dataset.label_and_filter(
        dataset.variant_locus_rows(pd.read_parquet(parquet_path, columns=read_cols)),
        keep_hom_twin_true=True)[0]


def _loci_from_fast_path_df(df, pok):
    """Aggregates per-row fast-path data + precomputed ``pok`` into per-locus early-warning metrics."""
    reference = df["truth_reference_repeats"].to_numpy(float)
    per_row = pd.DataFrame({
        "locus_id": df["locus_id"], "pok": pok,
        "eh_distance": np.abs(df["eh"].to_numpy(float) - reference),
        # ANALYSIS_OK[imputation]: nothing is imputed. The per-locus max below skips a NaN truth allele, and a
        # locus with no truth allele gets a NaN distance, which is never a miss.
        "truth_distance": np.abs(pd.to_numeric(df["true"], errors="coerce").to_numpy(float) - reference),
        "one_allele": df["n_alleles"].to_numpy(float) == 1})
    loci = per_row.groupby("locus_id", sort=False).agg(pok=("pok", "mean"), eh_distance=("eh_distance", "max"),
                                                      truth_distance=("truth_distance", "max"),
                                                      one_allele=("one_allele", "all"))
    loci = loci[loci["pok"].notna()]
    # The mean of one or two 3-decimal pOks is a multiple of 0.0005, but floating-point sums give equal means reached
    # from different allele pairs different last bits (0.005 vs 0.004999999999999999), which would split tied
    # suspicion scores in the ROC-AUC and tie-aware recall; rounding to 4 decimals restores exact ties.
    loci["pok"] = loci["pok"].round(4)
    loci["on_chrx_or_chry"] = loci.index.str.split("-").str[0].str.replace("chr", "", regex=False).isin(["X", "Y"])
    loci["reference_call"] = loci["eh_distance"] <= 1
    loci["miss"] = loci["reference_call"] & (loci["truth_distance"] > 2)
    return loci.reset_index(drop=True)


def _finalize_early_warning(per_sample, pooled):
    """Summarizes per-sample results and pooled reference-call counts (per sample: calls and misses by ``pok``,
    ``on_chrx_or_chry`` and ``sex``) into one ``all_loci_early_warning_multi`` result."""
    if not pooled:
        return None
    pooled_df = pd.concat(pooled, ignore_index=True)
    recall = {}
    for subset_name, subset in (("all", pooled_df), ("chrX/chrY left out", pooled_df[~pooled_df["on_chrx_or_chry"]]),
                                ("female", pooled_df[pooled_df["sex"] == "female"]),
                                ("male", pooled_df[pooled_df["sex"] == "male"])):
        by_pok = subset.groupby("pok")[["n_calls", "n_misses"]].sum()
        recall[subset_name] = {rate: _tie_aware_recall(1.0 - by_pok.index.to_numpy(), by_pok["n_calls"].to_numpy(),
                                                       by_pok["n_misses"].to_numpy(), rate)
                               for rate in EARLY_WARNING_FLAG_RATES}
    return {"per_sample": per_sample, "recall": recall,
            "auc_miss_mean": float(np.nanmean([s["auc_miss"] for s in per_sample.values()])),
            "share_below_half_mean": float(np.mean([s["share_below_half"] for s in per_sample.values()]))}


def assert_all_loci_samples_are_current(paths):
    """Raises if a parquet in ``paths`` holds hom-ref loci sampled by another hash than
    ``dataset.HOM_REF_LOCI_SAMPLING`` (``dataset.lacks_current_all_loci_sample``).

    Such a parquet holds other hom-ref loci than one built now, so the all-loci evaluations refuse it, as the
    all-loci assembly does. Its variant-locus rows do not depend on the hash, so
    ``eval_models_single_pass`` still scores it, and a parquet without hom-ref loci passes (the all-loci evaluations
    skip it).
    """
    stale = [p for p in paths if dataset.parquet_keeps_hom_ref_loci(p)
             and dataset.lacks_current_all_loci_sample(p, keep_hom_ref_loci=True)]
    if stale:
        raise RuntimeError("%d held-out parquet(s) hold hom-ref loci sampled by another hash than %s, which the "
                           "all-loci evaluations do not score: %s"
                           % (len(stale), dataset.HOM_REF_LOCI_SAMPLING, dataset.rebuild_commands_by_builder(stale)))


def _all_loci_model_specs(paths, compiled_models, drop_modes, genotyping_regime):
    """Returns ``{key: (compiled regime, feature names)}`` of ``genotyping_regime`` for the all-loci evaluations,
    after checking that every parquet's hom-ref loci were sampled by the current hash
    (``assert_all_loci_samples_are_current``) and that every parquet was marked when a ``True`` drop mode needs the
    marks.

    Raises:
        RuntimeError: if a parquet's hom-ref loci were sampled by another hash, or a ``True`` drop mode is requested
            and a parquet was never marked.
    """
    assert_all_loci_samples_are_current(paths)
    if any(drop_modes):
        dataset.assert_parquets_were_checked_against_short_reads(paths)
    return {key: (cm["regimes"][genotyping_regime][0], cm["regimes"][genotyping_regime][2])
            for key, cm in compiled_models.items()}


def _all_loci_representative_frames(paths, specs, branch, extra_columns):
    """Yields ``(sample, df)`` per parquet in ``paths`` built with ``--keep-hom-ref-loci`` (others are skipped):
    its all-loci representative rows of ``branch``, with the columns the all-loci evaluations share, the features of
    ``specs`` (``_all_loci_model_specs``) and ``extra_columns`` (those the parquet has)."""
    needed = (set(features.ENGINEERED_RAW_INPUTS) | set(extra_columns)
              | {"locus_id", "eh", "true", "has_own_quality_metrics", dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN}
              | {name for _, names in specs.values() for name in names})
    for path in paths:
        if dataset.lacks_all_loci_columns(path, keep_hom_ref_loci=True):
            continue
        yield os.path.splitext(os.path.basename(path))[0], pd.read_parquet(
            path, columns=[c for c in pq.ParquetFile(path).schema_arrow.names if c in needed],
            filters=[("all_loci_representative", "=", True), ("genotyping_branch", "=", branch)])


def all_loci_early_warning_multi(paths, compiled_models, drop_modes=(False,)):
    """The all-loci early-warning view, for several compiled models and ``drop`` modes in one pass over ``paths``:
    how well low pOk flags fast-path misses, on held-out parquets built with ``--keep-hom-ref-loci`` (others are
    skipped).

    Per representative fast-path locus (``_loci_from_fast_path_df``; the representative loci are an
    equal-probability sample of all loci, ``dataset._kept_rows_of_locus``): pOk is the mean of the model's rounded
    pOk over its scored alleles. Distances are from
    the truth TSV's reference count (``truth_reference_repeats``): a reference-length
    call has every allele within 1 repeat of it, and a miss is a reference-length call whose truth is more than 2
    repeats from it. Per sample: ROC-AUC of 1 - pOk for the misses among
    reference-length calls, and the share of fast-path loci below pOk 0.5. Pooled over samples: recall of the
    misses at each of ``EARLY_WARNING_FLAG_RATES``, for all samples, without chrX/chrY, and by sex. Sex is read
    from the calls: ExpansionHunter genotypes chrX/chrY with one allele in a male run, so a sample is male when
    most of its chrX/chrY loci have one-allele calls.

    Args:
        paths: Held-out sample parquet paths.
        compiled_models: ``{key: compiled_model}`` (from ``model.load_compiled``).
        drop_modes: Tuple of booleans (``False`` = keep all rows, ``True`` = drop the loci whose truth the person's
            short reads contradict; every parquet must then have been marked, as in ``run_eval``).

    Returns:
        ``{(key, drop): early_warning_dict_or_None}`` (None when no parquet has hom-ref loci).

    Raises:
        RuntimeError: if a parquet's hom-ref loci were sampled by another hash
            (``assert_all_loci_samples_are_current``), or a ``True`` drop mode is requested and a parquet was never
            marked.
    """
    quick_specs = _all_loci_model_specs(paths, compiled_models, drop_modes, features.GENOTYPING_REGIME_QUICK)
    per_sample = {(key, d): {} for key in compiled_models for d in drop_modes}
    pooled = {(key, d): [] for key in compiled_models for d in drop_modes}
    for sample, df in _all_loci_representative_frames(paths, quick_specs, features.BRANCH_QUICK,
                                                      {"truth_reference_repeats", "n_alleles"}):
        # ANALYSIS_OK[imputation]: no-call rows (eh NaN) and loci without a reference count are left out below.
        df = df[df["eh"].notna() & df["truth_reference_repeats"].notna()].reset_index(drop=True)
        scored = df["has_own_quality_metrics"].to_numpy(bool)
        contradicted = (df[dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN].to_numpy(bool)
                        if any(drop_modes) else None)
        for key, (comp_q, qnames) in quick_specs.items():
            pok = np.full(len(df), np.nan)
            if scored.any():
                X, _ = features.build_matrix(df[scored], features.BRANCH_QUICK, names=qnames)
                pok[scored] = M.round_like_emitted(M.predict_proba_json(comp_q, X))[:, features.OK]
            for d in drop_modes:
                if d:
                    keep = ~contradicted
                    loci = _loci_from_fast_path_df(df.iloc[keep], pok[keep])
                else:
                    loci = _loci_from_fast_path_df(df, pok)
                sex_chromosome_loci = loci[loci["on_chrx_or_chry"]]
                sex = "male" if len(sex_chromosome_loci) and sex_chromosome_loci["one_allele"].mean() > 0.5 else "female"
                reference_calls = loci[loci["reference_call"]]
                ref_counts = reference_calls.groupby("pok")["miss"].agg(n_calls="size", n_misses="sum").reset_index()
                ref_susp = 1.0 - ref_counts["pok"].to_numpy(float)
                ref_nc = ref_counts["n_calls"].to_numpy(float)
                ref_nm = ref_counts["n_misses"].to_numpy(float)
                per_sample[(key, d)][sample] = {
                    "sex": sex, "n_reference_calls": int(len(reference_calls)),
                    "n_misses": int(reference_calls["miss"].sum()),
                    "auc_miss": metrics.safe_auc(reference_calls["miss"].to_numpy(bool),
                                                 1.0 - reference_calls["pok"].to_numpy()),
                    "recall_at_0.01": _tie_aware_recall(ref_susp, ref_nc, ref_nm, 0.01),
                    "recall_at_0.05": _tie_aware_recall(ref_susp, ref_nc, ref_nm, 0.05),
                    "share_below_half": float((loci["pok"] < 0.5).mean())}
                pooled[(key, d)].append(reference_calls.groupby(["pok", "on_chrx_or_chry"])["miss"].agg(
                    n_calls="size", n_misses="sum").reset_index().assign(sex=sex))
    return {(key, d): _finalize_early_warning(per_sample[(key, d)], pooled[(key, d)])
            for key in compiled_models for d in drop_modes}


def _binary_error_nll(is_err, pok):
    """Mean binary log-loss of ``1 - pok`` against boolean ``is_err`` (clipped to ``[1e-6, 1 - 1e-6]``)."""
    if len(is_err) == 0:
        return float("nan")
    p_ok = np.clip(pok, 1e-6, 1.0 - 1e-6)
    y = is_err.astype(float)
    return float(-np.mean(y * np.log(1.0 - p_ok) + (1.0 - y) * np.log(p_ok)))


def _summarize_full_spanning_slice(is_err, pok):
    """Summary metrics for one slice of ``full_spanning`` rows."""
    n = int(len(is_err))
    if n == 0:
        return {"n": 0, "err_rate": float("nan"), "mean_pok": float("nan"),
                "share_below_half": float("nan"), "auc_err": float("nan"), "nll": float("nan")}
    return {
        "n": n,
        "err_rate": float(np.mean(is_err)),
        "mean_pok": float(np.mean(pok)),
        "share_below_half": float(np.mean(pok < 0.5)),
        "auc_err": float(metrics.safe_auc(is_err, 1.0 - pok)),
        "nll": _binary_error_nll(is_err, pok),
    }


def _finalize_full_spanning_all_loci(per_sample):
    """Aggregates per-sample ``full_spanning`` all-loci slices into sample-averaged + total-row summaries."""
    if not per_sample:
        return None
    slices = ("all", "variant", "hom_ref", "hom_ref_exact")
    summary = {}
    for sl in slices:
        rows = [s[sl] for s in per_sample.values() if s[sl]["n"] > 0]
        total_n = int(sum(s[sl]["n"] for s in per_sample.values()))
        aucs = [r["auc_err"] for r in rows if not np.isnan(r["auc_err"])]
        summary[sl] = {
            "n": total_n,
            "n_samples": len(rows),
            "err_rate_mean": float(np.mean([r["err_rate"] for r in rows])) if rows else float("nan"),
            "mean_pok_mean": float(np.mean([r["mean_pok"] for r in rows])) if rows else float("nan"),
            "share_below_half_mean": float(np.mean([r["share_below_half"] for r in rows])) if rows else float("nan"),
            "auc_err_mean": float(np.mean(aucs)) if aucs else float("nan"),
            "nll_mean": float(np.mean([r["nll"] for r in rows])) if rows else float("nan"),
        }
    return {"per_sample": per_sample, "slices": summary}


def all_loci_full_spanning_multi(paths, compiled_models, drop_modes=(False,)):
    """All-loci (hom-ref + variant) evaluation for ``full_spanning`` across several compiled models in one pass.

    Complements ``all_loci_early_warning_multi`` (which only scores ``quick``): catches models that over-penalize
    ``eh == ref`` hom-ref calls on ``full_spanning`` when trained without hom-ref direction rows. Evaluates the
    representative rows of held-out parquets built with ``--keep-hom-ref-loci`` (others are skipped) that
    ``dataset.label_and_filter`` keeps and routes to ``full_spanning``, so rows, truth labels (including the
    homozygous twin relabeling) and the error target (``dir_code != OK``, what pOk is trained on) match training.
    The ``hom_ref_exact`` slice is the hom-ref calls equal to the truth reference count (``eh == true``).

    Returns:
        ``{(key, drop): full_spanning_all_loci_dict_or_None}``.

    Raises:
        RuntimeError: as ``all_loci_early_warning_multi``.
    """
    fs_specs = _all_loci_model_specs(paths, compiled_models, drop_modes, features.GENOTYPING_REGIME_FULL_SPANNING)
    per_sample = {(key, d): {} for key in compiled_models for d in drop_modes}
    for sample, df in _all_loci_representative_frames(
            paths, fs_specs, features.BRANCH_FULL,
            {"motif_size", "variant_locus", "genotyping_branch", "spanning_at_called"}):
        df, _ = dataset.label_and_filter(df)
        df = df[df["genotyping_regime"] == features.GENOTYPING_REGIME_FULL_SPANNING].reset_index(drop=True)
        if not len(df):
            continue
        contradicted = (df[dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN].to_numpy(bool)
                        if any(drop_modes) else None)
        is_err_all = df["dir_code"].to_numpy(int) != features.OK
        var_all = df["variant_locus"].to_numpy(bool)
        is_ref_all = (df["eh"].to_numpy(float) == df["true"].to_numpy(float))
        for key, (comp_fs, fnames) in fs_specs.items():
            X, _ = features.build_matrix(df, features.BRANCH_FULL, names=fnames)
            pok_all = M.round_like_emitted(M.predict_proba_json(comp_fs, X))[:, features.OK]
            for d in drop_modes:
                keep = ~contradicted if d else np.ones(len(df), dtype=bool)
                err = is_err_all[keep]
                pok = pok_all[keep]
                var = var_all[keep]
                ref = is_ref_all[keep]
                per_sample[(key, d)][sample] = {
                    "all": _summarize_full_spanning_slice(err, pok),
                    "variant": _summarize_full_spanning_slice(err[var], pok[var]),
                    "hom_ref": _summarize_full_spanning_slice(err[~var], pok[~var]),
                    "hom_ref_exact": _summarize_full_spanning_slice(err[(~var) & ref], pok[(~var) & ref]),
                }
    return {(key, d): _finalize_full_spanning_all_loci(per_sample[(key, d)])
            for key in compiled_models for d in drop_modes}


def eval_models_single_pass(paths, model_specs, max_alleles, drop_modes=(False,)):
    """Scores one or more compiled models across ``paths`` and ``drop_modes`` in a single parquet pass.

    Each parquet is sampled once (two-stage Arrow read) and each model scores each regime once;
    ``drop=True`` reuses those exact predictions masked by ``~truth_contradicted_by_short_reads``.

    Args:
        paths: Held-out per-allele parquet paths.
        model_specs: List of ``(key, model_path, compiled_model)`` tuples.
        max_alleles: Per-sample, per-genotyping-regime allele cap (0 or None = all).
        drop_modes: Tuple of bools (e.g. ``(False,)`` or ``(False, True)``).

    Returns:
        ``{(key, drop): (metrics_dict, acc_by_regime)}``.
    """
    if any(drop_modes):
        dataset.assert_parquets_were_checked_against_short_reads(paths)
    assert_parquets_carry_contract(paths)
    needed = (set(features.ENGINEERED_RAW_INPUTS)
              | {"variant_locus", "locus_id", "eh", "true", "motif_size",
                 "genotyping_branch", "spanning_at_called", "has_own_quality_metrics",
                 dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN})
    for _, mpath, cm in model_specs:
        all_feats = sorted(set().union(*cm["declared"].values()))
        assert_parquets_supply_features(paths, all_feats, mpath)
        needed.update(all_feats)

    accs = {(key, d): {r: _new_acc() for r in features.GENOTYPING_REGIMES}
            for key, _, _ in model_specs for d in drop_modes}
    cap = max_alleles or None
    print("\n==== predict + gate on %d parquet(s) (no fitting, cap %s alleles/regime/sample) ===="
          % (len(paths), cap or "none"), flush=True)
    for p in paths:
        df = _load_sampled_for_eval(p, needed, cap)
        sample_name = os.path.splitext(os.path.basename(p))[0]
        contradicted = (df[dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN].to_numpy(bool)
                        if any(drop_modes) else None)
        for regime in features.GENOTYPING_REGIMES:
            rmask = (df["genotyping_regime"] == regime).to_numpy()
            if not rmask.any():
                continue
            sub = df.iloc[rmask]
            keep_clean = ~contradicted[rmask] if contradicted is not None else None
            sub_clean = sub.iloc[keep_clean] if (keep_clean is not None and keep_clean.any()) else None
            for key, _, cm in model_specs:
                comp, branch, names = cm["regimes"][regime]
                X, _ = features.build_matrix(sub, branch, names)
                # Rounded to the 3 decimals ExpansionHunter emits: this benchmark exists to describe what the
                # deployed binary does, and 3 decimals is all its JSON carries (model.round_like_emitted).
                lcf, proba = (M.round_like_emitted(v) for v in M.predict_lcf_and_proba_json(comp, X))
                for d in drop_modes:
                    if not d:
                        _accumulate_predictions(accs[(key, False)][regime], sub, lcf, proba, sample_name)
                    elif sub_clean is not None:
                        _accumulate_predictions(accs[(key, True)][regime], sub_clean,
                                                lcf[keep_clean], proba[keep_clean], sample_name)
        print("  %s done" % os.path.basename(p), flush=True)

    results = {}
    for key, mpath, _ in model_specs:
        fp = M.fingerprint(mpath)
        for d in drop_modes:
            acc = accs[(key, d)]
            out = {"model": fp, "n_samples": len(paths), "max_alleles_per_sample": cap,
                   "truth_contradicted_by_short_reads": "dropped" if d else "kept",
                   "genotyping_regimes": {r: _finalize(acc[r], len(paths)) for r in features.GENOTYPING_REGIMES}}
            results[(key, d)] = (out, acc)
    return results


def run_eval(paths, model_path, out_json, max_alleles, drop_truth_contradicted_by_short_reads=False,
             compiled_model=None):
    """Applies the exported model to ``paths`` (per-allele parquets) and writes ``out_json`` + its
    ``*_violin.npz``; returns the metrics dict.

    Shared by the held-out benchmark (``SAMPLES``) and the per-dataset (HG002 genome / held-out HPRC,
    ``gen_datasets.datasets``) evaluations so every dataset produces identical artifacts (scalar metrics JSON + the
    violin/pdiff/lcf npz). No fitting -- the deployed model is loaded from its ``.json[.gz]`` and applied with the
    ``pOk<0.5`` gate.

    With ``drop_truth_contradicted_by_short_reads``, the rows whose truth genotype the person's own short reads
    contradict are left out of the capped per-sample rows, and every parquet must have been marked by
    ``check_truth_genotypes_against_short_reads.py --mark``. The default scores every row, as earlier reports did.

    Raises:
        RuntimeError: if ``drop_truth_contradicted_by_short_reads`` and a parquet was never marked.
    """
    if drop_truth_contradicted_by_short_reads:
        dataset.assert_parquets_were_checked_against_short_reads(paths)
    if compiled_model is None:
        print("\n==== load + compile the exported model: %s ====" % os.path.basename(model_path), flush=True)
        compiled_model = M.load_compiled(model_path)

    out, acc = eval_models_single_pass(
        paths, [("m", model_path, compiled_model)], max_alleles,
        drop_modes=(drop_truth_contradicted_by_short_reads,))[("m", drop_truth_contradicted_by_short_reads)]
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    # Violin samples per genotyping regime: red/pok/lcf/pdiff are non-homopolymer; mred/mpok/motif keep
    # ALL loci (the by-motif-size violins); h* are the homopolymer-only counterparts.
    def _cat(key, r):
        return np.concatenate(acc[r][key]) if acc[r][key] else np.zeros(0, np.float32)
    violin = {}
    for r in features.GENOTYPING_REGIMES:
        for short, key in (("red", "red_all"), ("pok", "pok_all"), ("lcf", "lcf_all"),
                           ("pdiff", "pdiff_all"),
                           ("mred", "mred_all"), ("mpok", "mpok_all"), ("motif", "motif_all"),
                           ("hred", "h_red_all"), ("hpok", "h_pok_all"), ("hlcf", "h_lcf_all"),
                           ("hpdiff", "h_pdiff_all")):
            violin["%s__%s" % (r, short)] = _cat(key, r)
    np.savez_compressed(os.path.splitext(out_json)[0] + "_violin.npz", **violin)
    print("\nwrote %s" % out_json, flush=True)
    for r in features.GENOTYPING_REGIMES:
        m = out["genotyping_regimes"][r]
        if m.get("n"):
            print("  %-18s n=%-9d raw MAE %.3f -> gated %.3f (distred %+.1f%%)  median|err| %.3f->%.3f"
                  % (r, m["n"], m["mae_raw"], m["mae_gated"], 100 * m["dist_reduction"],
                     m["median_raw"], m["median_gated"]), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_HELDOUT_DATA_DIR)
    # The default is train_model.sh's default MODEL_OUT for a model trained today.
    parser.add_argument("--model", default=os.path.join(
        HERE, "model", "genotype_quality_model_from_HG002_and_CHM1_CHM13_plus50.%s.json.gz"
        % datetime.date.today().strftime("%Y%m%d")),
        help="exported model .json[.gz] to apply (the format ExpansionHunter loads); default: train_model.sh's "
             "default output for a model trained today")
    parser.add_argument("--out", default=os.path.join(HERE, "report", "heldout.json"))
    parser.add_argument("--build-only", action="store_true", help="only download + build parquets")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-hom-ref-loci", action="store_true",
                        help="also keep a sample of the loci where the truth equals the reference (see "
                             "dataset.py --keep-hom-ref-loci)")
    parser.add_argument("--samples", nargs="+", default=None,
                        help="subset (default: all %d)" % len(SAMPLES))
    parser.add_argument("--max-alleles-per-sample", type=int, default=2_000_000,
                        help="seeded per-sample, per-genotyping-regime allele cap for the JSON-model apply "
                             "(0 = all alleles)")
    parser.add_argument("--drop-truth-labels-contradicted-by-short-reads", action="store_true",
                        help="leave out the rows whose truth the person's own short reads contradict (needs parquets "
                             "marked by check_truth_genotypes_against_short_reads.py --mark); default: score every row")
    args = parser.parse_args()
    if not args.build_only and not os.path.exists(args.model):
        parser.error("model %s not found; pass the exported model to apply with --model" % args.model)

    wanted = args.samples or SAMPLES
    # Parquets built with the homopolymer hand-off fix are evaluated as they are: a plain build would replace them.
    handoff_fixed = {s for s in wanted
                     if dataset.built_with_homopolymer_handoff_fix(os.path.join(args.data_dir, "real_43", "%s.parquet" % s))}
    if handoff_fixed and (args.build_only or args.force):
        parser.error("%d parquet(s) under %s/real_43 (e.g. %s) were built with the homopolymer hand-off fix, which "
                     "heldout.py's plain build would replace; rebuild them with "
                     "build_per_source_parquets_with_homopolymer_handoff_fix.py, or pass the --data-dir of a plain "
                     "extraction" % (len(handoff_fixed), args.data_dir, sorted(handoff_fixed)[0]))
    print("==== build %d held-out sample parquet(s) ====" % (len(wanted) - len(handoff_fixed)), flush=True)
    for s in wanted:
        if s not in handoff_fixed:
            build_sample(s, args.data_dir, args.force, keep_hom_ref_loci=args.keep_hom_ref_loci)
    if args.build_only:
        return

    paths = sorted(p for p in (os.path.join(args.data_dir, "real_43", "%s.parquet" % s)
                               for s in wanted) if os.path.exists(p))
    run_eval(paths, args.model, args.out, args.max_alleles_per_sample,
             drop_truth_contradicted_by_short_reads=args.drop_truth_labels_contradicted_by_short_reads)


if __name__ == "__main__":
    main()
