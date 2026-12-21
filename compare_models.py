"""Compares a newly-trained genotype-quality model against the previous/deployed model on the
held-out HPRC benchmark, printing per-regime metric deltas. Run at the end of ``train_model.sh``.

Both models are applied UNCHANGED (no fitting) to the same held-out parquets -- the samples in
``heldout.SAMPLES``, absent from either model's training pool -- and to the same rows, via
``heldout.eval_models_single_pass`` with the per-sample, per-genotyping-regime allele cap the report uses
(``gen_datasets.EVAL_CAP_DEFAULT``).

Results are reported per genotyping regime AND per motif stratum (homopolymer vs non-homopolymer; the
evaluation keeps them apart, and homopolymers are over half of the alleles EH scores). Every check is a
per-sample paired difference with a bootstrap interval over samples, won or lost only when the interval
excludes 0. The MAE verdict counts gated MAE per stratum; gate decision accuracy, 3-class direction accuracy,
the median and the net-helped count are printed as context. The per-sample statistic and its interval are
also given without ``heldout.FASTPATH_DIAGNOSIS_SAMPLES``, which were used during model development. The MAE
population is variant loci only (truth differs from the reference) and one row per emitted quality-metric
entry; the printout says so. Held-out parquets built with ``--keep-hom-ref-loci`` also get the all-loci
checks, unless one holds hom-ref loci sampled by another hash (``heldout.assert_all_loci_samples_are_current``; the
printout then names the rebuild commands): the quick early warning (``heldout.all_loci_early_warning_multi``: AUC
of misses, recall at 1% and 5%) and full_spanning (``heldout.all_loci_full_spanning_multi``: NLL, AUC of errors,
share of hom-ref calls equal to the reference with pOk < 0.5). Each row set's verdict (every held-out row, and
the rows whose truth the short reads don't contradict) counts them with the MAE strata, and the combined verdict
reports a regression when a row set loses any check or the clinical ship gate (``SHIP_GATE_RUNS``) fails.

The "previous model" defaults to the model compiled into the local ExpansionHunter-bw2 checkout's binary
(``dataset.EXPANSIONHUNTER_BW2_REPO``, ``~/code/ExpansionHunter-bw2``: the file ``ehunter/CMakeLists.txt`` sets
``GQ_MODEL_FILE`` to -- i.e. the "should we ship the new one?" comparison), falling back to the most recent other ``model/*.json.gz`` in this repo.
Override with ``--prev-model``.

Self-skips (prints a note, exit 0) when ``--data-dir`` holds no held-out parquets or no previous model
exists, so it is safe to always invoke.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import dataset
import eh_json
import features
import gen_datasets
import heldout
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))


def default_prev_model(new_model):
    """Returns the previous model to compare against, or None.

    Prefers the model compiled into the ExpansionHunter-bw2 checkout's binary: the file that
    ``ehunter/CMakeLists.txt`` sets ``GQ_MODEL_FILE`` to. Other files in ``ehunter/data`` (older models, or a
    retrained one copied there) are not it, whatever their dates. Falls back to the most recent other dated
    ``model/*.json.gz`` in this repo.
    """
    ehunter_dir = os.path.join(dataset.EXPANSIONHUNTER_BW2_REPO, "ehunter")
    cmake_lists_path = os.path.join(ehunter_dir, "CMakeLists.txt")
    if os.path.isfile(cmake_lists_path):
        with open(cmake_lists_path) as f:
            match = re.search(r"set\(GQ_MODEL_FILE\s+\$\{CMAKE_CURRENT_SOURCE_DIR\}/([^)\s]+)\)", f.read())
        if match and os.path.isfile(os.path.join(ehunter_dir, match.group(1))):
            return os.path.join(ehunter_dir, match.group(1))
    others = sorted((p for p in glob.glob(os.path.join(HERE, "model", "*.json.gz"))
                     if os.path.abspath(p) != os.path.abspath(new_model)),
                    key=_model_sort_key)
    return others[-1] if others else None


def _model_sort_key(path):
    """Sorts dated model files by their trailing ``YYYYMMDD`` token, then by name.

    A plain filename sort is wrong here: the prefix dominates it, so
    ``..._plus13.20260707.json.gz`` sorts after ``....20260708.json.gz`` and the OLDER model wins.
    A file with no parseable date sorts first, so a dated model is always preferred.
    """
    match = re.search(r"\.(\d{8})\.json(?:\.gz)?$", os.path.basename(path))
    return (match.group(1) if match else "", os.path.basename(path))


BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260616
MIN_SAMPLES_FOR_VERDICT = 10  # fewer samples in a stratum: reported, but it cannot be won or lost
# The two motif strata run_eval reports per genotyping regime: (label, key of its metrics within the
# regime's summary or None for the top level, per-sample allele-count key, per-sample error-sum key).
MOTIF_STRATA = (("non-homopolymer", None, "n", "sum_gated_abs_error"),
                ("homopolymer", "homopolymer", "homopolymer_n", "homopolymer_sum_gated_abs_error"))


def _per_sample_gated_maes(prev_per_sample, new_per_sample, n_key, sum_key, samples):
    """Returns ``(prev, new)`` arrays of the gated MAE of each of ``samples`` that has alleles in this stratum."""
    kept = [s for s in samples if s in prev_per_sample and prev_per_sample[s][n_key] > 0]
    return tuple(np.array([per_sample[s][sum_key] / per_sample[s][n_key] for s in kept])
                 for per_sample in (prev_per_sample, new_per_sample))


def _bootstrap_mean_interval(values):
    """Returns the 95% percentile-bootstrap interval of the mean of ``values`` (resampling samples)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = rng.choice(values, size=(BOOTSTRAP_RESAMPLES, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def _paired_statistics(prev_per_sample, new_per_sample, n_key, sum_key, samples):
    """Returns ``_paired_metric_statistics`` of the gated MAEs (lower is better) of the ``samples`` with alleles in
    one stratum, or None when none of them has any."""
    return _paired_metric_statistics(*_per_sample_gated_maes(prev_per_sample, new_per_sample, n_key, sum_key, samples),
                                     higher_is_better=False)


def _assert_same_alleles(prev, new, where):
    """Raises ValueError unless the two run_eval metrics ``prev`` and ``new`` scored the same alleles."""
    if (prev["n"], prev["mae_raw"]) != (new.get("n"), new.get("mae_raw")):
        raise ValueError("%s: the two results did not score the same alleles (n %s vs %s, raw MAE %s vs %s), so they "
                         "cannot be paired" % (where, prev["n"], new.get("n"), prev["mae_raw"], new.get("mae_raw")))


def paired_gated_mae_comparison(prev, new, samples):
    """Compares two ``heldout.run_eval`` results on the same rows, per genotyping regime and motif stratum.

    The statistic is the per-sample paired difference in gated MAE (new - prev) with a bootstrap 95% interval over
    samples. A stratum is won only when the interval excludes 0, and one with fewer than ``MIN_SAMPLES_FOR_VERDICT``
    samples cannot be won or lost. Every sample counts equally, however many alleles it has, so the winner follows
    the mean of the per-sample gated MAEs (``prev_mean`` / ``new_mean``), which can differ from the run_eval
    ``mae_gated`` pooled over alleles.

    Raises:
        ValueError: If a stratum's allele count or raw MAE differs between the two results, which happens only when
            they did not score the same rows.

    Returns:
        One dict per regime and stratum that has alleles: ``regime``, ``stratum``, ``prev`` and ``new`` (that
        stratum's run_eval metrics), ``_paired_statistics``' keys (among them ``prev_mean`` / ``new_mean``,
        ``deltas``, ``interval`` and ``winner``), and ``without_diagnosis``, the same statistics without
        ``heldout.FASTPATH_DIAGNOSIS_SAMPLES`` (None when only they have alleles in the stratum).
    """
    without_diagnosis = [s for s in samples if s not in heldout.FASTPATH_DIAGNOSIS_SAMPLES]
    rows = []
    for rk in features.GENOTYPING_REGIMES:
        for stratum, key, n_key, sum_key in MOTIF_STRATA:
            p_regime, n_regime = prev["genotyping_regimes"][rk], new["genotyping_regimes"][rk]
            p, n = (p_regime, n_regime) if key is None else (p_regime[key], n_regime[key])
            if not p.get("n"):
                continue
            _assert_same_alleles(p, n, "%s, %s" % (rk, stratum))
            rows.append({
                "regime": rk, "stratum": stratum, "prev": p, "new": n,
                **_paired_statistics(p_regime["per_sample"], n_regime["per_sample"], n_key, sum_key, samples),
                "without_diagnosis": _paired_statistics(p_regime["per_sample"], n_regime["per_sample"], n_key,
                                                        sum_key, without_diagnosis)})
    return rows


def paired_gated_mae_by_motif_size_category(prev, new, samples):
    """Compares two ``heldout.run_eval`` results per genotyping regime and motif-size category
    (``features.MOTIF_SIZE_CATEGORY_LABELS``; homopolymers are "1"), with ``paired_gated_mae_comparison``'s
    per-sample paired statistic. Context only: these rows never enter the verdict.

    Raises:
        ValueError: If a category's allele count or raw MAE differs between the two results.

    Returns:
        One dict per regime and category that both results report: ``regime``, ``category``, ``prev`` and ``new``
        (that category's run_eval metrics), and ``_paired_statistics``' keys.
    """
    rows = []
    for rk in features.GENOTYPING_REGIMES:
        p_regime, n_regime = prev["genotyping_regimes"][rk], new["genotyping_regimes"][rk]
        for category in features.MOTIF_SIZE_CATEGORY_LABELS:
            p = p_regime["by_motif_size_category"].get(category)
            if not p:
                continue
            n = n_regime["by_motif_size_category"].get(category, {})
            _assert_same_alleles(p, n, "%s, motif size %s" % (rk, category))
            rows.append({"regime": rk, "category": category, "prev": p, "new": n,
                         **_paired_statistics(p["per_sample"], n["per_sample"], "n", "sum_gated_abs_error", samples)})
    return rows


def _paired_metric_statistics(prev_vals, new_vals, higher_is_better):
    """Per-sample paired bootstrap stats for an arbitrary metric array pair.

    ``winner`` is "new" if the 95% bootstrap interval of ``new - prev`` is strictly on the favorable side of 0,
    "prev" if strictly on the unfavorable side, "tie" if it includes 0, or "too few samples" below
    ``MIN_SAMPLES_FOR_VERDICT``.
    """
    prev_vals = np.asarray(prev_vals, dtype=float)
    new_vals = np.asarray(new_vals, dtype=float)
    ok = np.isfinite(prev_vals) & np.isfinite(new_vals)
    prev_vals, new_vals = prev_vals[ok], new_vals[ok]
    if len(prev_vals) == 0:
        return None
    deltas = new_vals - prev_vals
    low, high = _bootstrap_mean_interval(deltas)
    # A bootstrap over a handful of samples gives an interval far too narrow to mean anything
    # (one sample gives [d, d]), so such a check is reported but never decides the verdict.
    if len(deltas) < MIN_SAMPLES_FOR_VERDICT:
        winner = "too few samples"
    elif higher_is_better:
        winner = "new" if low > 0 else "prev" if high < 0 else "tie"
    else:
        winner = "new" if high < 0 else "prev" if low > 0 else "tie"
    return {
        "n_samples": len(deltas),
        "prev_mean": float(prev_vals.mean()),
        "new_mean": float(new_vals.mean()),
        "deltas": deltas,
        "interval": (float(low), float(high)),
        "winner": winner,
    }


def _per_sample_results_and_common_samples(prev, new, samples):
    """Returns ``(prev_ps, new_ps, common)``: the per-sample results of two all-loci results and the samples of
    ``samples`` that both have, none when either result is None (no parquet with hom-ref loci was scored)."""
    if prev is None or new is None:
        return {}, {}, []
    prev_ps, new_ps = prev.get("per_sample", {}), new.get("per_sample", {})
    return prev_ps, new_ps, [s for s in samples if s in prev_ps and s in new_ps]


def paired_early_warning_comparison(ew_prev, ew_new, samples):
    """Per-sample paired verdict checks for ``heldout.all_loci_early_warning_multi``."""
    prev_ps, new_ps, common = _per_sample_results_and_common_samples(ew_prev, ew_new, samples)
    if not common:
        return []
    rows = []
    for key, label, higher_is_better in (
            ("auc_miss", "quick early-warning AUC(miss)", True),
            ("recall_at_0.01", "quick early-warning recall@1%", True),
            ("recall_at_0.05", "quick early-warning recall@5%", True)):
        if not all(key in prev_ps[s] and key in new_ps[s] for s in common):
            continue
        stats = _paired_metric_statistics(
            [prev_ps[s][key] for s in common], [new_ps[s][key] for s in common],
            higher_is_better=higher_is_better)
        if stats is not None:
            rows.append({"metric": key, "label": label, **stats})
    return rows


def paired_full_spanning_all_loci_comparison(fs_prev, fs_new, samples):
    """Per-sample paired verdict checks for ``heldout.all_loci_full_spanning_multi``."""
    prev_ps, new_ps, common = _per_sample_results_and_common_samples(fs_prev, fs_new, samples)
    if not common:
        return []
    rows = []
    for sl, key, label, higher_is_better in (
            ("all", "nll", "full_spanning all-loci NLL", False),
            ("all", "auc_err", "full_spanning all-loci AUC(err)", True),
            ("hom_ref_exact", "share_below_half", "full_spanning hom-ref&eh==ref pOk<0.5", False)):
        vals_p = [prev_ps[s][sl][key] for s in common if sl in prev_ps[s] and prev_ps[s][sl].get("n", 0) > 0]
        vals_n = [new_ps[s][sl][key] for s in common if sl in new_ps[s] and new_ps[s][sl].get("n", 0) > 0]
        if len(vals_p) != len(vals_n) or not vals_p:
            continue
        stats = _paired_metric_statistics(vals_p, vals_n, higher_is_better=higher_is_better)
        if stats is not None:
            rows.append({"slice": sl, "metric": key, "label": label, **stats})
    return rows


# Clinical ship gate limits per minicram run: (``run`` in the findings TSV, label, max_doubted,
# min_under_too_short). Of the 30 confirmed pathogenic expansions, the new model may doubt (pTooLong >= 0.5) at most
# max_doubted, and of their under-calls (called certainly below the pathogenic minimum, or below the validated size;
# 18 of the 30) it must say at least min_under_too_short are too short (pTooShort >= 0.5). These are the acceptance
# criteria for shipping a new model.
SHIP_GATE_RUNS = (("seeking_on_minicram", "seeking", 7, 12),
                  ("optimized_streaming_on_minicram", "optimized-streaming", 6, 12))


def default_ship_gate_paths():
    """Returns ``(findings_tsv, minicram_results_dir)``, each its local default, or None where that does not exist."""
    jsons_dir = os.path.join(
        dataset.EXPANSIONHUNTER_BW2_REPO, "test_local_cases_with_known_pathogenic_expansions",
        "old_results_before_genotype_quality_model_20261028")
    candidates = sorted(glob.glob(os.path.join(
        HERE, "simulated_expansions", "work", "retraining_scripts", "ship_gate", "outside_tests",
        "*", "known_expansions_scored_entries_only.known_findings.tsv")))
    return candidates[-1] if candidates else None, jsons_dir if os.path.isdir(jsons_dir) else None


def evaluate_clinical_ship_gate(prev_compiled, new_compiled, findings_tsv, minicram_results_dir):
    """Scores both models on the 30 confirmed pathogenic expansion minicram cases and checks ship-gate limits.

    Every case of every ``SHIP_GATE_RUNS`` run must be scored, or the run's limits would be judged on the cases left
    (or on none): a run without cases in the findings, or with a case whose JSON under ``minicram_results_dir`` is
    missing or lacks its locus, fails its "cases scored" check, and the cases not scored are printed.
    """
    if not findings_tsv or not minicram_results_dir:
        return None
    if not os.path.exists(findings_tsv) or not os.path.isdir(minicram_results_dir):
        return None
    findings = pd.read_csv(findings_tsv, sep="\t")
    findings = findings[findings["finding"] == "expected expanded"]
    if "new pOk" in findings.columns:
        findings = findings[findings["new pOk"].notna()]
    checks = []
    json_cache = {}
    for run_name, run_label, max_doubted, min_under_too_short in SHIP_GATE_RUNS:
        sub = findings[findings["run"] == run_name]
        extracted = []
        meta = []
        unscored = []
        for rec in sub.to_dict("records"):
            sample_id = rec["sample_id"]
            locus_id = rec["locus_id"]
            cache_key = (run_name, sample_id)
            if cache_key not in json_cache:
                jpath = os.path.join(minicram_results_dir, run_name, sample_id, "%s.json.gz" % sample_id)
                json_cache[cache_key] = list(eh_json.extract_rows(jpath)) if os.path.exists(jpath) else []
            locus_rows = [r for r in json_cache[cache_key]
                          if r["locus_id"] == locus_id and r.get("has_own_quality_metrics", True)]
            if not locus_rows:
                unscored.append("%s %s" % (sample_id, locus_id))
                continue
            extracted.append(max(locus_rows, key=lambda r: r["eh"]))
            meta.append(rec)
        checks.append({
            "label": "ship gate %s: cases scored (of %d in the findings)" % (run_label, len(sub)),
            "prev": len(extracted), "new": len(extracted), "limit_str": "all",
            "passed": bool(extracted) and not unscored,
        })
        if unscored:
            print("  ship gate %s: %d case(s) not scored, their JSON under %s missing or without the locus: %s"
                  % (run_label, len(unscored), os.path.join(minicram_results_dir, run_name), ", ".join(unscored)))
        if not extracted:
            continue
        df = pd.DataFrame(extracted)
        meta_df = pd.DataFrame(meta)
        prev_proba = M.predict_proba_of_compiled(df, prev_compiled)
        new_proba = M.predict_proba_of_compiled(df, new_compiled)

        # ANALYSIS_OK[imputation]: nothing is imputed. A case without a measured validated_size is an under-call
        # only when certainly short, and one without a long_call or pathogenic_min is neither.
        long_call = pd.to_numeric(meta_df["long_call"], errors="coerce")
        pathogenic_min = pd.to_numeric(meta_df["pathogenic_min"], errors="coerce")
        validated = pd.to_numeric(meta_df.get("validated_size", pd.Series(np.nan, index=meta_df.index)),
                                  errors="coerce")
        certainly_short = (long_call < pathogenic_min).to_numpy(bool)
        under_call = (certainly_short | (validated.notna() & (validated > long_call + 0.5)).to_numpy(bool))

        n_cases = len(df)
        n_under = int(under_call.sum())
        prev_doubted = int((prev_proba[:, features.TOO_LONG] >= 0.5).sum())
        new_doubted = int((new_proba[:, features.TOO_LONG] >= 0.5).sum())
        prev_under_ts = int(((prev_proba[:, features.TOO_SHORT] >= 0.5) & under_call).sum())
        new_under_ts = int(((new_proba[:, features.TOO_SHORT] >= 0.5) & under_call).sum())
        prev_cert_doubted = int(((prev_proba[:, features.TOO_LONG] >= 0.5) & certainly_short).sum())
        new_cert_doubted = int(((new_proba[:, features.TOO_LONG] >= 0.5) & certainly_short).sum())

        checks.append({
            "label": "ship gate %s: doubted (pTooLong>=0.5, of %d)" % (run_label, n_cases),
            "prev": prev_doubted, "new": new_doubted, "limit_str": "<= %d" % max_doubted,
            "passed": new_doubted <= max_doubted,
        })
        if n_under > 0:
            checks.append({
                "label": "ship gate %s: under-calls said too short (of %d)" % (run_label, n_under),
                "prev": prev_under_ts, "new": new_under_ts, "limit_str": ">= %d" % min_under_too_short,
                "passed": new_under_ts >= min_under_too_short,
            })
        checks.append({
            "label": "ship gate %s: certainly-too-short doubted (of %d)" % (run_label, int(certainly_short.sum())),
            "prev": prev_cert_doubted, "new": new_cert_doubted, "limit_str": "info",
            "passed": True,
        })
    failures = [c["label"] for c in checks if not c["passed"]]
    return {"checks": checks, "failures": failures, "passed": not failures}


def _verdict_sentence(wins, unit, mixed):
    """Returns the verdict sentence for ``wins`` ({winner: number of ``unit``, e.g. "strata"}), which is ``mixed``
    when each model wins some."""
    judged = wins["new"] + wins["prev"] + wins["tie"]
    return ("NEW is better in %d of %d judged %s, worse in none" % (wins["new"], judged, unit)
            if wins["new"] and not wins["prev"]
            else "PREVIOUS is better in %d of %d judged %s, worse in none" % (wins["prev"], judged, unit)
            if wins["prev"] and not wins["new"]
            else mixed if wins["new"] and wins["prev"]
            else "NO CLEAR DIFFERENCE")


def verdict_of(rows):
    """Returns ``(verdict sentence, {winner: number of strata})`` for ``paired_gated_mae_comparison`` rows.

    Each stratum is judged by its own 95% interval, not adjusted for the number of strata, so with up to 6 strata a
    single win or loss can come from chance alone. A one-sided verdict therefore says how many of the judged strata
    (those with enough samples) the better model won.
    """
    wins = {"new": 0, "prev": 0, "tie": 0, "too few samples": 0}
    for row in rows:
        wins[row["winner"]] += 1
    return _verdict_sentence(wins, "strata", "MIXED: each model is better in some strata"), wins


def compare(new_model, prev_model, data_dir, max_alleles, ship_gate_findings=None, ship_gate_jsons_dir=None,
            skip_ship_gate=False):
    """Applies both models to the held-out parquets and prints the per-regime comparison."""
    paths = sorted(p for p in (os.path.join(data_dir, "real_43", "%s.parquet" % s)
                               for s in heldout.SAMPLES) if os.path.exists(p))
    if not paths:
        print("\n[compare_models] skipped: no held-out parquets under %s/real_43/ -- build them with "
              "heldout.py --data-dir %s --build-only (or, for the homopolymer hand-off fix extraction, with "
              "build_per_source_parquets_with_homopolymer_handoff_fix.py), or pass the --data-dir that holds them."
              % (data_dir, data_dir))
        return
    if prev_model is None:
        print("\n[compare_models] skipped: no previous model found to compare against.")
        return
    if os.path.abspath(prev_model) == os.path.abspath(new_model):
        print("\n[compare_models] skipped: previous model resolves to the new model itself.")
        return
    print("\n==================== MODEL COMPARISON (held-out HPRC, %d samples, cap %s alleles/regime/sample) "
          "====================" % (len(paths), max_alleles or "none"))
    # The content fingerprints tell apart two models of the same name (e.g. the deployed one and a same-day retrain).
    print("  prev: %s (%s)" % (M.fingerprint(prev_model), os.path.abspath(prev_model)))
    print("  new:  %s (%s)" % (M.fingerprint(new_model), os.path.abspath(new_model)))
    # Load and compile each model once; both feature-contract comparison and all row-set evaluations
    # reuse these compact compiled structures (raw JSON dicts are released immediately).
    prev_compiled = M.load_compiled(prev_model)
    new_compiled = M.load_compiled(new_model)
    prev_names, new_names = prev_compiled["declared"], new_compiled["declared"]
    if prev_names != new_names:
        print("  note: the two models declare different feature contracts (prev %d/%d quick/full, new %d/%d)"
              % (len(prev_names[features.BRANCH_QUICK]), len(prev_names[features.BRANCH_FULL]),
                 len(new_names[features.BRANCH_QUICK]), len(new_names[features.BRANCH_FULL])))
        for branch in (features.BRANCH_QUICK, features.BRANCH_FULL):
            print("    %s branch: added: %s; dropped: %s" % (
                branch, ", ".join(f for f in new_names[branch] if f not in prev_names[branch]) or "(none)",
                ", ".join(f for f in prev_names[branch] if f not in new_names[branch]) or "(none)"))
    # Every row, and the rows whose truth the person's own short reads don't contradict (the rows training uses).
    # Neither score alone can be trusted (the first penalizes a model that is right where the truth is wrong, the
    # second can't see a model that trusts misleading reads), so a new model should be no worse on either.
    # Stale or missing marks only cost the second row set: the first doesn't read them.
    row_sets = [("every held-out row", False)]
    try:
        dataset.assert_parquets_were_checked_against_short_reads(paths)
        row_sets.append(("rows whose truth the short reads don't contradict", True))
    except RuntimeError as e:
        print("  note: only every row is scored, not the rows whose truth the short reads don't contradict: %s" % e)

    drop_modes = tuple(drop for _, drop in row_sets)
    eval_results = heldout.eval_models_single_pass(
        paths, [("prev", prev_model, prev_compiled), ("new", new_model, new_compiled)],
        max_alleles, drop_modes=drop_modes)
    # Held-out parquets whose hom-ref loci another hash sampled cost only the all-loci checks.
    all_loci_paths = paths
    try:
        heldout.assert_all_loci_samples_are_current(paths)
    except RuntimeError as e:
        print("  note: the all-loci checks are skipped: %s" % e)
        all_loci_paths = []
    early_warning_results = heldout.all_loci_early_warning_multi(
        all_loci_paths, {"prev": prev_compiled, "new": new_compiled}, drop_modes=drop_modes)
    full_spanning_all_loci_results = heldout.all_loci_full_spanning_multi(
        all_loci_paths, {"prev": prev_compiled, "new": new_compiled}, drop_modes=drop_modes)

    ship_gate = None
    if not skip_ship_gate:
        if ship_gate_findings is None or ship_gate_jsons_dir is None:
            def_f, def_j = default_ship_gate_paths()
            ship_gate_findings = ship_gate_findings or def_f
            ship_gate_jsons_dir = ship_gate_jsons_dir or def_j
        ship_gate = evaluate_clinical_ship_gate(prev_compiled, new_compiled, ship_gate_findings, ship_gate_jsons_dir)

    verdicts = []
    samples = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    for row_set, drop in row_sets:
        prev_res, _ = eval_results[("prev", drop)]
        new_res, _ = eval_results[("new", drop)]
        ew_prev = early_warning_results[("prev", drop)]
        ew_new = early_warning_results[("new", drop)]
        fs_prev = full_spanning_all_loci_results[("prev", drop)]
        fs_new = full_spanning_all_loci_results[("new", drop)]
        verdicts.append((row_set, _print_row_set_comparison(
            samples, prev_res, new_res, ew_prev, ew_new, row_set, fs_prev=fs_prev, fs_new=fs_new)))
    if ship_gate is not None:
        print_ship_gate_comparison(ship_gate)
    elif not skip_ship_gate:
        print("\n  clinical 30-case ship gate: skipped (pass --ship-gate-findings and --ship-gate-jsons-dir)")

    lost_details = []
    n_judged = 0
    n_too_few_samples = 0
    for row_set, wins in verdicts:
        n_judged += wins["new"] + wins["prev"] + wins["tie"]
        n_too_few_samples += wins["too few samples"]
        if wins["prev"]:
            lost_details.append("%s (%s)" % (row_set, ", ".join(wins.get("lost_labels", []))))
    if ship_gate is not None and not ship_gate["passed"]:
        lost_details.append("clinical ship gate (%s)" % ", ".join(ship_gate["failures"]))
    print("\n  COMBINED VERDICT: %s" % (
        "REGRESSION / GATE FAILURE in: %s" % "; ".join(lost_details) if lost_details
        else "no check had enough samples to judge" if not n_judged
        else "PASS — new model loses no judged MAE or all-loci check%s (%d checks had too few samples to judge)"
             % (" and passes clinical ship gate" if ship_gate is not None else "", n_too_few_samples)))
    print("=" * 108)


def _print_row_set_comparison(samples, prev, new, ew_prev, ew_new, row_set, fs_prev=None, fs_new=None):
    """Prints the paired comparison for one pre-scored set of held-out rows and returns combined verdict wins."""
    print("\n---------------- scored on %s ----------------" % row_set)
    print("  scope: alleles at loci whose truth genotype differs from the reference (run_eval leaves out truth "
          "hom-ref loci; the all-loci sections below score them), and one row per emitted "
          "quality-metric entry (a homozygous call is scored once, against the worse of its two truth alleles "
          "when one of them is wrong; companion 2-allele diploid MAE is printed alongside).")
    print("  verdict: per-sample paired bootstrap 95%% intervals (%d resamples, every sample weighted equally) "
          "across the 6 variant-locus gated MAE strata PLUS all-loci quick early-warning and all-loci "
          "full_spanning checks; a check is won/lost only when its interval excludes 0."
          % BOOTSTRAP_RESAMPLES)
    mae_rows = paired_gated_mae_comparison(prev, new, samples)
    wins = print_paired_comparison(mae_rows, samples)
    print_motif_size_category_comparison(paired_gated_mae_by_motif_size_category(prev, new, samples))
    ew_rows = paired_early_warning_comparison(ew_prev, ew_new, samples)
    print_early_warning_comparison(ew_prev, ew_new, ew_rows)
    fs_rows = paired_full_spanning_all_loci_comparison(fs_prev, fs_new, samples)
    print_full_spanning_all_loci_comparison(fs_prev, fs_new, fs_rows)

    lost_labels = ["%s/%s" % (r["regime"], r["stratum"]) for r in mae_rows if r["winner"] == "prev"]
    for extra_rows in (ew_rows, fs_rows):
        for r in extra_rows:
            wins[r["winner"]] += 1
            if r["winner"] == "prev":
                lost_labels.append(r["label"])
    wins["lost_labels"] = lost_labels
    if ew_rows or fs_rows:
        print("\n  ROW-SET VERDICT (MAE + all-loci): %s  (new: %d, prev: %d, tie: %d, too few: %d)"
              % (_verdict_sentence(wins, "checks", "MIXED (lost: %s)" % ", ".join(lost_labels)),
                 wins["new"], wins["prev"], wins["tie"], wins["too few samples"]))
    return wins


def print_paired_comparison(rows, samples):
    """Prints ``paired_gated_mae_comparison`` rows stratum by stratum, then the verdict, and returns
    ``verdict_of``'s wins."""
    n_diagnosis = sum(s in heldout.FASTPATH_DIAGNOSIS_SAMPLES for s in samples)
    for row in rows:
        p, n, deltas, (low, high) = row["prev"], row["new"], row["deltas"], row["interval"]
        print("\n  [%s, %s] n=%d alleles in %d samples  (raw MAE %.4f, identical input for both)"
              % (row["regime"], row["stratum"], p["n"], len(deltas), p["mae_raw"]))
        print("     %-34s prev %-9.4f new %-9.4f" % ("gated MAE, pooled over alleles", p["mae_gated"], n["mae_gated"]))
        if p.get("diploid_n") and n.get("diploid_n"):
            print("     %-34s prev %-9.4f new %-9.4f  (raw %.4f, diploid n=%d)"
                  % ("diploid 2-allele gated MAE", p["diploid_mae_gated"], n["diploid_mae_gated"],
                     p["diploid_mae_raw"], p["diploid_n"]))
        print("     %-34s prev %-9.4f new %-9.4f -> %s"
              % ("gated MAE, mean over samples", row["prev_mean"], row["new_mean"], row["winner"]))
        print("     %-34s mean %+.4f, 95%% interval [%+.4f, %+.4f]; new better in %d of %d samples"
              % ("paired per-sample delta", deltas.mean(), low, high, int((deltas < 0).sum()), len(deltas)))
        without = row["without_diagnosis"]
        if without:
            print("     %-34s prev %-9.4f new %-9.4f paired delta 95%% interval [%+.4f, %+.4f]"
                  % ("mean over samples, without %d diagnosis" % n_diagnosis, without["prev_mean"],
                     without["new_mean"], *without["interval"]))
        for label, pv, nv, fmt in (
                ("gate decision accuracy (pOk<0.5)", p["gate_decision_accuracy"], n["gate_decision_accuracy"], "%-9.4f"),
                ("direction accuracy (argmax)", p["p_ok_accuracy"], n["p_ok_accuracy"], "%-9.4f"),
                ("median |err| (gated)", p["median_gated"], n["median_gated"], "%-9.3f"),
                ("net helped (pOk<0.5)", p["helped_lt"] - p["hurt_lt"], n["helped_lt"] - n["hurt_lt"], "%-+9d")):
            print("     %-34s prev %s new %s" % (label, fmt % pv, fmt % nv))
    verdict, wins = verdict_of(rows)
    print("\n  MAE VERDICT: %s  (strata won -- new: %d, prev: %d, no clear difference: %d, too few samples "
          "(< %d) to judge: %d)" % (verdict, wins["new"], wins["prev"], wins["tie"], MIN_SAMPLES_FOR_VERDICT,
                                    wins["too few samples"]))
    return wins


def print_motif_size_category_comparison(rows):
    """Prints ``paired_gated_mae_by_motif_size_category`` rows."""
    print("\n  gated MAE by motif size category (bp), mean over samples; context, not counted in the verdict")
    print("     %-17s %-6s %9s %9s %9s %8s %-28s %s" % ("regime", "motif", "alleles", "prev", "new", "change",
                                                       "paired delta [95% interval]", "winner"))
    for row in rows:
        print("     %-17s %-6s %9d %9.4f %9.4f %8s %+.4f [%+.4f, %+.4f]  %s"
              % (row["regime"], row["category"], row["prev"]["n"], row["prev_mean"], row["new_mean"],
                 "%+7.1f%%" % (100 * (row["new_mean"] / row["prev_mean"] - 1)) if row["prev_mean"] else "N/A",
                 row["deltas"].mean(), row["interval"][0], row["interval"][1], row["winner"]))


def print_early_warning_comparison(prev, new, paired_rows=None):
    """Prints two models' ``heldout.all_loci_early_warning_multi`` results (None: no parquet with hom-ref loci was
    scored)."""
    if prev is None:
        print("\n  all-loci early warning: skipped (no held-out parquet built with --keep-hom-ref-loci was scored)")
        return
    print("\n  ALL-LOCI EARLY WARNING (fast path, %d samples with hom-ref loci; a miss is a reference-length call "
          "whose truth is more than 2 repeats from the reference; counted in verdict)" % len(prev["per_sample"]))
    print("     %-44s prev %-9.3f new %-9.3f" % ("ROC-AUC of 1 - pOk for misses, mean over samples",
                                                 prev["auc_miss_mean"], new["auc_miss_mean"]))
    print("     %-44s prev %-9.3f new %-9.3f" % ("share of fast-path calls below pOk 0.5",
                                                 prev["share_below_half_mean"], new["share_below_half_mean"]))
    for subset_name in prev["recall"]:
        for rate in heldout.EARLY_WARNING_FLAG_RATES:
            print("     %-44s prev %-9.3f new %-9.3f"
                  % ("misses in the lowest %d%% of pOk (%s)" % (round(100 * rate), subset_name),
                     prev["recall"][subset_name][rate], new["recall"][subset_name][rate]))
    _print_verdict_rows(paired_rows)


def print_full_spanning_all_loci_comparison(prev, new, paired_rows=None):
    """Prints two models' ``heldout.all_loci_full_spanning_multi`` results (None: no parquet with hom-ref loci was
    scored)."""
    if prev is None or new is None:
        print("\n  all-loci full_spanning: skipped (no held-out parquet built with --keep-hom-ref-loci was scored)")
        return
    print("\n  ALL-LOCI FULL_SPANNING (hom-ref + variant, %d samples with hom-ref loci; mean over samples; "
          "counted in verdict)" % len(prev["per_sample"]))
    print("     %-22s %9s  %-15s  %-15s  %-15s  %-15s"
          % ("slice", "alleles", "mean pOk", "pOk < 0.5", "AUC(err)", "NLL"))
    for key, label in (("all", "ALL full_spanning"), ("variant", "Variant loci"),
                       ("hom_ref", "Hom-ref loci"), ("hom_ref_exact", "Hom-ref & eh==ref")):
        ps, ns = prev["slices"][key], new["slices"][key]
        if not ps["n"]:
            continue
        auc_str = ("%.3f -> %.3f" % (ps["auc_err_mean"], ns["auc_err_mean"])
                   if not (np.isnan(ps["auc_err_mean"]) and np.isnan(ns["auc_err_mean"])) else "      —")
        print("     %-22s %9d  %.3f -> %.3f   %.3f -> %.3f   %-15s  %.3f -> %.3f"
              % (label, ps["n"], ps["mean_pok_mean"], ns["mean_pok_mean"],
                 ps["share_below_half_mean"], ns["share_below_half_mean"], auc_str,
                 ps["nll_mean"], ns["nll_mean"]))
    _print_verdict_rows(paired_rows)


def _print_verdict_rows(paired_rows):
    """Prints the paired verdict rows of an all-loci check (``paired_early_warning_comparison``,
    ``paired_full_spanning_all_loci_comparison``)."""
    for r in paired_rows or ():
        print("     [verdict] %-34s prev %-8.4f new %-8.4f delta %+.4f [%+.4f, %+.4f] -> %s"
              % (r["label"], r["prev_mean"], r["new_mean"], r["deltas"].mean(),
                 r["interval"][0], r["interval"][1], r["winner"]))


def print_ship_gate_comparison(ship_gate):
    """Prints the clinical 30-case pathogenic expansion ship-gate summary."""
    print("\n  CLINICAL SHIP GATE (confirmed pathogenic expansions on patient minicrams; counted in verdict)")
    for c in ship_gate["checks"]:
        status = "PASS" if c["passed"] else "FAIL"
        print("     %-52s prev %-4d new %-4d (limit %-6s) -> %s"
              % (c["label"], c["prev"], c["new"], c["limit_str"], status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-model", required=True, help="the newly-trained model .json[.gz]")
    parser.add_argument("--prev-model", default=None,
                        help="model to compare against (default: the deployed ExpansionHunter-bw2 "
                             "model, else the most recent other model/*.json.gz)")
    parser.add_argument("--data-dir", default=heldout.DEFAULT_HELDOUT_DATA_DIR,
                        help="dir holding the held-out real_43/<sample>.parquet files")
    parser.add_argument("--max-alleles-per-sample", type=int, default=gen_datasets.EVAL_CAP_DEFAULT,
                        help="seeded per-regime per-sample allele cap (0 = all alleles); both models use the same "
                             "cap+seed so they score identical rows. Defaults to gen_datasets.EVAL_CAP_DEFAULT.")
    parser.add_argument("--ship-gate-findings", default=None,
                        help="optional known_findings TSV for the 30-case clinical ship gate (auto-discovered if omitted)")
    parser.add_argument("--ship-gate-jsons-dir", default=None,
                        help="optional directory of minicram JSONs for the 30-case clinical ship gate")
    parser.add_argument("--skip-ship-gate", action="store_true",
                        help="skip the clinical 30-case pathogenic expansion ship gate check")
    args = parser.parse_args()
    compare(args.new_model, args.prev_model or default_prev_model(args.new_model),
            args.data_dir, args.max_alleles_per_sample,
            ship_gate_findings=args.ship_gate_findings,
            ship_gate_jsons_dir=args.ship_gate_jsons_dir,
            skip_ship_gate=args.skip_ship_gate)


if __name__ == "__main__":
    main()
