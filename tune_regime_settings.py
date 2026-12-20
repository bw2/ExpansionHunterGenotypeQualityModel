"""Chooses one genotyping regime's training settings by 5-fold chromosome-clean cross-validation on the training people.

Each candidate (a ``train.py`` recipe entry: ``{setting: value}``) is trained once per fold by
``train.fit_genotyping_regime`` with the fold's test chromosomes left out (``report.make_folds``), at ``--train-cap``
rows; ``hom_ref_locus_direction_training_rows`` is scaled by ``--train-cap / --full-train-cap`` so the hom-ref and
variant rows keep the full-size recipe's proportions. The fold's model then scores the test chromosomes' rows of the
regime's all-loci table:

- E: the spiked samples' simulated expanded alleles (``is_simulated_allele``) called correctly, share doubted
  (pTooLong >= 0.5);
- M_nh, M_h: the real people's representative variant-locus alleles, gated MAE (non-homopolymer, homopolymer);
- F: the real people's representative correct calls at loci where the truth equals the reference, share flagged
  (pOk < 0.5).

The pooled metrics pick the regime's settings by the rule in tuning/selection_rule.md, written before any results.
No held-out person is read: the training tables hold the training people only.

Usage:
    python3 tune_regime_settings.py --data-dir DATA_DIR --regime full_spanning --candidates tuning/candidates.json \\
        --manifest-tsv simulated_expansions/work_spiked_samples/spiked/manifest.tsv \\
        --manifest-tsv simulated_expansions/work_lower_coverage_copies_of_spiked_samples/spiked/manifest.tsv \\
        --out-dir tuning/
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import dataset
import features
import model as M
import report
import train
from simulated_expansions import spike_in_expansions as spike

FULL_TRAIN_CAP = 3_000_000
MAE_TOLERANCE = 0.01          # selection_rule.md step 1: within 1% of the best candidate
E_TIE_PERCENTAGE_POINTS = 0.5  # selection_rule.md step 2


def is_simulated_allele(rows, manifest_tsvs):
    """True for the rows whose truth is a simulated allele of their spiked sample at their locus.

    A spiked sample's simulated alleles at a locus are those its row of the simulation manifests
    (``spike_in_expansions.py``'s ``<work dir>/spiked/manifest.tsv``, by ``label`` and ``locus_id``) gives:
    ``copies``, and a patient's ``shorter_simulated_allele_copies``, as
    ``simulated_expansions/compare_simulated_and_real_expansions.py`` finds them. A carrier's own allele and a matched
    control's alleles (no simulated allele) are not simulated alleles. A sample's table in either analysis mode (the
    training runs' or seeking, named by ``spike_in_expansions.table_label``) takes its manifest row.

    Args:
        rows: Rows with ``individual``, ``locus_id``, ``true`` and ``is_spiked``.
        manifest_tsvs: The simulation manifests of the spiked samples of ``rows``.

    Raises:
        ValueError: when a spiked sample of ``rows`` is in none of the manifests.
    """
    # reindex: a manifest without shorter_simulated_allele_copies gets an empty column, which never equals a truth.
    manifest = pd.concat([pd.read_csv(path, sep="\t").reindex(
        columns=["label", "locus_id", "copies", "shorter_simulated_allele_copies"]) for path in manifest_tsvs],
        ignore_index=True)
    manifest = pd.concat([manifest.assign(label=[spike.table_label(label, mode) for label in manifest["label"]])
                          for mode in (spike.TRAINING_ANALYSIS_MODE, "seeking")],
                         ignore_index=True).rename(columns={"label": "individual"})
    unlisted = sorted(set(rows.loc[rows["is_spiked"], "individual"].astype(str)) - set(manifest["individual"]))
    if unlisted:
        raise ValueError("%d spiked samples are in no --manifest-tsv, such as %s"
                         % (len(unlisted), ", ".join(unlisted[:5])))
    alleles = rows[["individual", "locus_id", "true"]].astype({"individual": str, "locus_id": str}).merge(
        manifest, on=["individual", "locus_id"], how="left", validate="many_to_one")
    return ((alleles["true"] == alleles["copies"])
            | (alleles["true"] == alleles["shorter_simulated_allele_copies"])).to_numpy()


def test_rows(data_dir, regime, manifest_tsvs):
    """The regime's all-loci table rows with what scoring needs (all chromosomes; folds pick theirs), with
    ``is_spiked`` and ``is_simulated_allele`` columns (``manifest_tsvs``: the spiked samples' simulation manifests)."""
    branch = features.GENOTYPING_REGIME_BRANCH[regime]
    parquet = os.path.join(data_dir, dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION["all_loci"],
                           "%s.parquet" % branch)
    need = (set(features.FULL_FEATURES) | set(features.ENGINEERED_RAW_INPUTS)
            | {"eh", "true", "dir_code", "chrom", "individual", "locus_id", "representative", "variant_locus",
               "truth_reference_repeats", "motif_size", "num_repeats_in_reference"})
    cols = [c for c in pq.ParquetFile(parquet).schema.names if c in need]
    df = pd.read_parquet(parquet, columns=cols, filters=[("genotyping_regime", "=", regime)])
    spiked = np.fromiter((dataset.is_spiked_sample(i) for i in df["individual"].astype(str)), bool, len(df))
    df["is_spiked"] = spiked
    df["is_simulated_allele"] = is_simulated_allele(df, manifest_tsvs)
    return df.reset_index(drop=True)


def score_fold(df, qreg, dmodel, branch, names):
    """Per-row pOk, pTooLong and gated call of ``df`` under one fold's heads."""
    X, _ = features.build_matrix(df, branch, names)
    proba, raw = M.predict_proba_and_raw_proba(dmodel, X)
    proba = M.round_like_emitted(proba)
    lcf = M.round_like_emitted(M.predict_lcf(qreg, X, dir_raw_proba=raw))
    eh = df["eh"].to_numpy(float)
    gated = np.where(proba[:, features.OK] < 0.5, np.round(eh / lcf), eh)
    return proba[:, features.OK], proba[:, features.TOO_LONG], gated


def pooled_metrics(rows):
    """The selection metrics over scored rows (all folds' test chromosomes)."""
    real = ~rows["is_spiked"] & rows["representative"].astype(bool)
    variant = rows["variant_locus"].astype(bool)
    homopolymer = rows["motif_size"] == 1
    correct = rows["dir_code"] == features.OK
    expanded = rows["is_simulated_allele"] & variant & (rows["true"] > rows["truth_reference_repeats"])
    err = (rows["true"] - rows["gated"]).abs()

    def share(mask, values):
        return float(values[mask].mean()) if mask.any() else float("nan")
    return {
        "E": share(expanded & correct, rows["p_too_long"] >= 0.5),
        "n_E": int((expanded & correct).sum()),
        "M_nh": share(real & variant & ~homopolymer, err),
        "M_h": share(real & variant & homopolymer, err),
        "F": share(real & ~variant & correct, rows["p_ok"] < 0.5),
        "n_variant": int((real & variant).sum()),
    }


def choose(metrics, candidates):
    """The candidate selection_rule.md picks, from ``{name: pooled metrics}`` and ``{name: recipe entry}``.

    Raises:
        ValueError: when no candidate is within ``MAE_TOLERANCE`` of both the best M_nh and the best M_h, for which
            the rule picks none.
    """
    best_nh = min(m["M_nh"] for m in metrics.values())
    best_h = min(m["M_h"] for m in metrics.values())
    kept = [n for n, m in metrics.items()
            if m["M_nh"] <= best_nh * (1 + MAE_TOLERANCE) and m["M_h"] <= best_h * (1 + MAE_TOLERANCE)]
    if not kept:
        raise ValueError("no candidate is within %g%% of both the best M_nh (%g) and the best M_h (%g): %s"
                         % (100 * MAE_TOLERANCE, best_nh, best_h,
                            ", ".join("%s M_nh %g M_h %g" % (n, m["M_nh"], m["M_h"]) for n, m in metrics.items())))
    lowest_e = min(metrics[n]["E"] for n in kept)
    tied = [n for n in kept if metrics[n]["E"] * 100 <= lowest_e * 100 + E_TIE_PERCENTAGE_POINTS]
    return min(tied, key=lambda n: (metrics[n]["F"],
                                    sum(v != train.RECIPE_DEFAULTS[k] for k, v in candidates[n].items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--regime", required=True, choices=features.GENOTYPING_REGIMES)
    parser.add_argument("--candidates", required=True,
                        help="JSON: {regime: {candidate name: {setting: value}}} (train.RECIPE_DEFAULTS settings)")
    parser.add_argument("--manifest-tsv", action="append", required=True,
                        help="the simulation manifest (spike_in_expansions.py's <work dir>/spiked/manifest.tsv) of "
                             "each folder of spiked samples' tables the data dir's tables were assembled from, which "
                             "tells their simulated alleles apart for E; repeatable")
    parser.add_argument("--train-cap", type=int, default=400_000)
    parser.add_argument("--full-train-cap", type=int, default=FULL_TRAIN_CAP)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.candidates) as f:
        candidates = json.load(f)[args.regime]
    settings = {name: train.regime_settings_from_recipe({args.regime: c})[args.regime]
                for name, c in candidates.items()}
    # Exits, as train.py does, if a table the candidates train on or the folds are scored on (all loci) is missing,
    # stale or off-contract.
    for subdir in sorted(train.training_parquet_subdirs(settings.values())
                         | {dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION["all_loci"]}):
        dataset.assert_parquets_up_to_date(args.data_dir, branches=(features.GENOTYPING_REGIME_BRANCH[args.regime],),
                                           parquet_subdir=subdir)
    rows = test_rows(args.data_dir, args.regime, args.manifest_tsv)
    folds = report.make_folds()
    scored = {name: [] for name in candidates}
    per_fold = []
    for i, fold in enumerate(folds):
        test = rows[rows["chrom"].astype(str).isin(fold["test"])]
        for name, s in settings.items():
            print("==== %s fold %d (test %s): %s ====" % (args.regime, i, ",".join(fold["test"]), name), flush=True)
            hom_ref_rows = s["hom_ref_locus_direction_training_rows"]
            if hom_ref_rows is not None:
                hom_ref_rows = max(1, round(hom_ref_rows * args.train_cap / args.full_train_cap))
            qreg, dmodel, branch, names, _ = train.fit_genotyping_regime_from_settings(
                args.regime, args.data_dir, args.train_cap, dict(s, hom_ref_locus_direction_training_rows=hom_ref_rows),
                exclude_chroms=set(fold["test"]))
            p_ok, p_too_long, gated = score_fold(test, qreg, dmodel, branch, names)
            fold_rows = test[["is_spiked", "is_simulated_allele", "representative", "variant_locus", "motif_size",
                              "dir_code", "true", "truth_reference_repeats"]].assign(
                p_ok=p_ok, p_too_long=p_too_long, gated=gated)
            scored[name].append(fold_rows)
            per_fold.append({"regime": args.regime, "candidate": name, "fold": i, **pooled_metrics(fold_rows)})
            print("  ", per_fold[-1], flush=True)
            del qreg, dmodel
    pooled = {name: pooled_metrics(pd.concat(parts)) for name, parts in scored.items()}
    # Before choosing, so the folds' metrics are kept when the rule picks no candidate.
    pd.DataFrame(per_fold).to_csv(os.path.join(args.out_dir, "%s_cv_per_fold.tsv" % args.regime), sep="\t", index=False)
    chosen = choose(pooled, candidates)
    out = pd.DataFrame([{"regime": args.regime, "candidate": n, "chosen": n == chosen, "settings": json.dumps(candidates[n]),
                         **m} for n, m in pooled.items()])
    out.to_csv(os.path.join(args.out_dir, "%s_cv_pooled.tsv" % args.regime), sep="\t", index=False)
    with open(os.path.join(args.out_dir, "%s_chosen.json" % args.regime), "w") as f:
        json.dump({"regime": args.regime, "candidate": chosen, "settings": candidates[chosen]}, f, indent=2)
    print(out.to_string(index=False))
    print("chosen for %s: %s %s" % (args.regime, chosen, json.dumps(candidates[chosen])))


if __name__ == "__main__":
    main()
