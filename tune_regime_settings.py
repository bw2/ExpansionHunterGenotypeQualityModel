"""Chooses one genotyping regime's training settings by 5-fold chromosome-clean cross-validation on the training people.

Each candidate (a ``train.py`` recipe entry: ``{setting: value}``) is trained once per fold by
``train.fit_genotyping_regime`` with the fold's test chromosomes left out (``report.make_folds``), at ``--train-cap``
rows, each direction head (exported and gating) keeping the proportions of a fit of its own pool at
``--full-train-cap`` (``train.direction_settings_at_train_cap``): ``hom_ref_locus_direction_training_rows`` is scaled
so the hom-ref-locus rows keep their ratio to the variant-locus rows, and ``spiked_sample_direction_weight`` (1 when
unset) so the spiked samples' rows, whose share of the sampled rows changes with the cap (quota sampling cells do not
tell them from the other rows), carry the same share of the head's training weight as at ``--full-train-cap``, judged
from the spiked-to-other weight ratios measured at both caps. The fold's model then scores the test chromosomes' rows
of the regime's tables (``test_rows``):

- E: the spiked samples' simulated expanded alleles called correctly (``correctly_called_simulated_expansions``),
  share doubted (pTooLong >= 0.5), of the variant-locus table, which keeps all of them (the all-loci table keeps a
  sample);
- M_nh, M_h: the real people's representative variant-locus alleles of the all-loci table, gated MAE
  (non-homopolymer, homopolymer);
- F: the real people's representative correct calls at loci where the truth equals the reference (all-loci table),
  share flagged (pOk < 0.5).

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
from simulated_expansions import analysis_modes

FULL_TRAIN_CAP = 3_000_000
MAE_TOLERANCE = 0.01          # selection_rule.md step 1: within 1% of the best candidate
E_TIE_PERCENTAGE_POINTS = 0.5  # selection_rule.md step 2
# selection_rule.md step 1b (added 2026-12-21): the ship rule's bound on correct reference-length full_spanning calls
# with pOk < 0.5, which F measures in that regime.
SHIP_MAX_F_FULL_SPANNING = 0.05


def correctly_called_simulated_expansions(rows, manifest_tsvs):
    """How many of its spiked sample's simulated expanded alleles at its locus each row's call gets right.

    A spiked sample's simulated alleles at a locus are those its row of the simulation manifests
    (``spike_in_expansions.py``'s ``<work dir>/spiked/manifest.tsv``, by ``label`` and ``locus_id``) gives:
    ``copies``, and a patient's ``shorter_simulated_allele_copies``, as
    ``simulated_expansions/compare_simulated_and_real_expansions.py`` finds them. A carrier's own allele and a matched
    control's alleles (no simulated allele) are not simulated alleles. A simulated allele counts when it is above the
    locus's reference (``truth_reference_repeats``), the call is within ``features.tol_repeats`` of it, and the row is
    labeled OK. A heterozygous call's row stands for its own truth allele (``true``). A diploid homozygous call's one
    scored row stands for both truth alleles but keeps one of them as ``true`` (``dataset.label_and_filter`` keeps the
    shorter when both are within tolerance), so each simulated allele is checked against the shared call: a carrier's
    simulated allele counts when the row kept the carrier's own allele, and a patient's two simulated alleles count
    twice. A sample's table in either analysis mode (the training runs' or seeking, named by
    ``analysis_modes.table_label``) takes its manifest row.

    Args:
        rows: Rows with ``individual``, ``locus_id``, ``eh``, ``true``, ``dir_code``, ``motif_size``, ``n_alleles``,
            ``n_distinct_alleles``, ``truth_reference_repeats`` and ``is_spiked``.
        manifest_tsvs: The simulation manifests of the spiked samples of ``rows``.

    Returns:
        Per row, 0, 1 or 2.

    Raises:
        ValueError: when a spiked sample of ``rows`` is in none of the manifests.
    """
    # reindex: a manifest without shorter_simulated_allele_copies gets an empty column, which never equals a truth.
    manifest = pd.concat([pd.read_csv(path, sep="\t").reindex(
        columns=["label", "locus_id", "copies", "shorter_simulated_allele_copies"]) for path in manifest_tsvs],
        ignore_index=True)
    manifest = manifest.assign(label=manifest["label"].map(analysis_modes.table_labels)).explode(
        "label", ignore_index=True).rename(columns={"label": "individual"})
    unlisted = sorted(set(rows.loc[rows["is_spiked"], "individual"].astype(str)) - set(manifest["individual"]))
    if unlisted:
        raise ValueError("%d spiked samples are in no --manifest-tsv, such as %s"
                         % (len(unlisted), ", ".join(unlisted[:5])))
    alleles = rows[["individual", "locus_id"]].astype(str).merge(
        manifest, on=["individual", "locus_id"], how="left", validate="many_to_one")
    true = rows["true"].to_numpy(float)
    copies = alleles["copies"].to_numpy(float)
    shorter = alleles["shorter_simulated_allele_copies"].to_numpy(float)

    def called_right(simulated):
        """Whether each row's ``simulated`` allele is above the reference and within tolerance of the row's call."""
        return (simulated > rows["truth_reference_repeats"].to_numpy(float)) & (
            features.direction_codes_against_truth(rows["eh"], simulated, rows["motif_size"]) == features.OK)
    # Rows labeled TOO_LONG or TOO_SHORT count no allele: a homozygous call that misses its other truth allele
    # should be doubted.
    return np.where(rows["dir_code"].to_numpy() == features.OK,
                    np.where(((rows["n_alleles"] == 2) & (rows["n_distinct_alleles"] == 1)).to_numpy(),
                             called_right(copies).astype(int) + called_right(shorter),
                             ((true == copies) | (true == shorter)) & called_right(true)),
                    0)


def test_rows(data_dir, regime, manifest_tsvs):
    """The regime's rows with what scoring needs (all chromosomes; folds pick theirs), with ``is_spiked`` and
    ``correctly_called_simulated_expansions`` columns (``manifest_tsvs``: the spiked samples' simulation manifests).

    The real people's rows come from the regime's all-loci table, and the spiked samples' rows from its variant-locus
    table, which keeps each spiked sample's variant loci whole (a sample has far fewer rows than the per-source cap).
    The all-loci table keeps a spiked sample's variant locus only where its hash falls below a keep rate that depends
    on the called size (unless the sample's table kept every hom-ref locus), so it can leave out most of the correctly
    called simulated expansions E is measured on.
    """
    parts = []
    for population, is_spiked in (("all_loci", False), ("variant_loci", True)):
        parquet = os.path.join(data_dir, dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION[population],
                               "%s.parquet" % features.GENOTYPING_REGIME_BRANCH[regime])
        spiked = sorted(i for i in pq.read_table(parquet, columns=["individual"])["individual"].unique().to_pylist()
                        if dataset.is_spiked_sample(i))
        parts.append(pd.read_parquet(
            parquet, columns=train._columns_to_read(parquet, (
                "eh", "true", "dir_code", "chrom", "individual", "locus_id", "representative", "variant_locus",
                "truth_reference_repeats", "motif_size", "num_repeats_in_reference")),
            filters=[("genotyping_regime", "=", regime), ("individual", "in" if is_spiked else "not in", spiked)],
        ).assign(is_spiked=is_spiked))
    df = pd.concat(parts, ignore_index=True)
    df["correctly_called_simulated_expansions"] = correctly_called_simulated_expansions(df, manifest_tsvs)
    return df


def score_fold(df, qreg, dmodel, branch, names):
    """Per-row pOk, pTooLong and gated call of ``df`` under one fold's heads."""
    X, _ = features.build_matrix(df, branch, names)
    proba, gated = M.predict_proba_and_gated_call(qreg, dmodel, X, df["eh"].to_numpy(float))
    proba = M.round_like_emitted(proba)
    return proba[:, features.OK], proba[:, features.TOO_LONG], gated


def pooled_metrics(rows):
    """The selection metrics over scored rows (all folds' test chromosomes)."""
    real = ~rows["is_spiked"] & rows["representative"].astype(bool)
    variant = rows["variant_locus"].astype(bool)
    homopolymer = rows["motif_size"] == 1
    correct = rows["dir_code"] == features.OK
    expansions = rows["correctly_called_simulated_expansions"] * variant
    err = (rows["true"] - rows["gated"]).abs()

    def share(mask, values):
        return float(values[mask].mean()) if mask.any() else float("nan")
    return {
        "E": float((expansions * (rows["p_too_long"] >= 0.5)).sum() / expansions.sum())
        if expansions.any() else float("nan"),
        "n_E": int(expansions.sum()),
        "M_nh": share(real & variant & ~homopolymer, err),
        "M_h": share(real & variant & homopolymer, err),
        "F": share(real & ~variant & correct, rows["p_ok"] < 0.5),
        "n_variant": int((real & variant).sum()),
    }


def choose(metrics, candidates, regime):
    """The candidate selection_rule.md picks for ``regime``, from ``{name: pooled metrics}`` and ``{name: recipe entry}``.

    Raises:
        ValueError: when no candidate is within ``MAE_TOLERANCE`` of both the best M_nh and the best M_h, or (for
            full_spanning) none of those has F below ``SHIP_MAX_F_FULL_SPANNING``, for which the rule picks none.
    """
    best_nh = min(m["M_nh"] for m in metrics.values())
    best_h = min(m["M_h"] for m in metrics.values())
    kept = [n for n, m in metrics.items()
            if m["M_nh"] <= best_nh * (1 + MAE_TOLERANCE) and m["M_h"] <= best_h * (1 + MAE_TOLERANCE)]
    if not kept:
        raise ValueError("no candidate is within %g%% of both the best M_nh (%g) and the best M_h (%g): %s"
                         % (100 * MAE_TOLERANCE, best_nh, best_h,
                            ", ".join("%s M_nh %g M_h %g" % (n, m["M_nh"], m["M_h"]) for n, m in metrics.items())))
    if regime == "full_spanning":
        kept_before = kept
        kept = [n for n in kept if metrics[n]["F"] < SHIP_MAX_F_FULL_SPANNING]
        if not kept:
            raise ValueError("no full_spanning candidate within the MAE tolerance has F below %g: %s"
                             % (SHIP_MAX_F_FULL_SPANNING,
                                ", ".join("%s F %g" % (n, metrics[n]["F"]) for n in kept_before)))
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
    # Exits, as train.py does, if a table the candidates train on or the folds are scored on (the real people's rows of
    # the all-loci table, the spiked samples' of the variant-locus table) is missing, stale or off-contract.
    for subdir in sorted(dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION.values()):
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
            qreg, dmodel, branch, names, _ = train.fit_genotyping_regime_from_settings(
                args.regime, args.data_dir, args.train_cap, s, exclude_chroms=set(fold["test"]),
                full_train_cap=args.full_train_cap)
            p_ok, p_too_long, gated = score_fold(test, qreg, dmodel, branch, names)
            fold_rows = test[["is_spiked", "correctly_called_simulated_expansions", "representative", "variant_locus",
                              "motif_size", "dir_code", "true"]].assign(
                p_ok=p_ok, p_too_long=p_too_long, gated=gated)
            scored[name].append(fold_rows)
            per_fold.append({"regime": args.regime, "candidate": name, "fold": i, **pooled_metrics(fold_rows)})
            print("  ", per_fold[-1], flush=True)
            del qreg, dmodel
    pooled = {name: pooled_metrics(pd.concat(parts)) for name, parts in scored.items()}
    # Before choosing, so the folds' metrics are kept when the rule picks no candidate.
    pd.DataFrame(per_fold).to_csv(os.path.join(args.out_dir, "%s_cv_per_fold.tsv" % args.regime), sep="\t", index=False)
    chosen = choose(pooled, candidates, args.regime)
    out = pd.DataFrame([{"regime": args.regime, "candidate": n, "chosen": n == chosen, "settings": json.dumps(candidates[n]),
                         **m} for n, m in pooled.items()])
    out.to_csv(os.path.join(args.out_dir, "%s_cv_pooled.tsv" % args.regime), sep="\t", index=False)
    with open(os.path.join(args.out_dir, "%s_chosen.json" % args.regime), "w") as f:
        json.dump({"regime": args.regime, "candidate": chosen, "settings": candidates[chosen]}, f, indent=2)
    print(out.to_string(index=False))
    print("chosen for %s: %s %s" % (args.regime, chosen, json.dumps(candidates[chosen])))


if __name__ == "__main__":
    main()
