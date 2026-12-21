#!/usr/bin/env bash
# Trains the genotype quality model that ExpansionHunter ships, from training tables built beforehand, then evaluates
# it. Every regime comes from one train.py run, with each regime's settings from RECIPE (default
# genotype_quality_model_recipe.json): no regimes of separate runs are combined, so the model is rebuilt by rerunning this
# script with the same inputs. train.py records each regime's settings, command, training tables and code version in the
# model's training_provenance.
#
#   1. assemble -- simulated_expansions/add_to_training_tables.py links BASE_DATA_DIR's per-source parquets and the
#                  spiked samples' parquets of every SPIKED_TABLES_DIRS folder into DATA_DIR, then assembles its
#                  variant-locus and all-loci training tables.
#   2. train    -- one train.py --recipe RECIPE run, writes MODEL_OUT. Each head of a regime trains on up to TRAIN_CAP
#                  rows; where RECIPE sets hom_ref_locus_direction_training_rows, the direction head also trains on up
#                  to that many rows at loci where the truth equals the reference, beyond TRAIN_CAP.
#   3. report   -- report.py: 5-fold chromosome-clean cross-validation and the HTML report. The cross-validation fits
#                  train.py's default recipe, not RECIPE; the report's held-out HPRC section (HELDOUT_DATA_DIR's
#                  samples) and HG002 genome section (a training sample) score MODEL_OUT itself.
#   4. compare  -- compare_models.py: the new model vs the one ExpansionHunter ships now, on HELDOUT_DATA_DIR's samples.
#
# The inputs come from one-time steps, mostly on Hail Batch (README.md, "Building the training tables"). Every step
# runs again on every run.
#
# Env overrides: PYTHON, BASE_DATA_DIR, SPIKED_TABLES_DIRS (space-separated), DATA_DIR, HELDOUT_DATA_DIR, RECIPE,
# MODEL_OUT, TRAIN_CAP, CV_TRAIN_CAP, ACCEPT_JUDGING_RULES. DATA_DIR's default is the shipped model's training folder, so
# setting BASE_DATA_DIR or SPIKED_TABLES_DIRS requires setting DATA_DIR too. The "_v4" at the end of its name marks the
# fourth version of the spiked samples, the one the shipped model was trained on: the spiked samples of
# make_spiked_samples.sh plus their lower-coverage copies.
#
# ACCEPT_JUDGING_RULES (space-separated, default none) names earlier truth-check judging rules
# (check_truth_genotypes_against_short_reads.judging_rule_fingerprint) whose marks on BASE_DATA_DIR's per-source parquets
# step 1 accepts (add_to_training_tables.py --accept-judging-rule). Without it, step 1 stops on parquets marked with any
# rule but the current one. It accepts only those marks: before checking them, step 1 stops on every input parquet
# (BASE_DATA_DIR's and the spiked samples') that is off the current feature contract (dataset.parquet_contract_complaint),
# e.g. one that records no extraction version or another than dataset.EXTRACTION_VERSION, and names the commands that
# rebuild it (README.md, "Building the training tables"; for the default SPIKED_TABLES_DIRS,
# simulated_expansions/make_spiked_samples.sh tables tables-lower-coverage). The default inputs record no extraction
# version, so they have to be rebuilt. A rebuilt per-source parquet loses its marks and is marked again with the
# current rule, so training on rebuilt inputs uses the current rule's truth labels, not the shipped model's (rule
# 11088651889f, which marks the default BASE_DATA_DIR's parquets).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

if [ -z "${DATA_DIR:-}" ] && { [ -n "${BASE_DATA_DIR:-}" ] || [ -n "${SPIKED_TABLES_DIRS:-}" ]; }; then
  echo "ERROR: set DATA_DIR too when setting BASE_DATA_DIR or SPIKED_TABLES_DIRS, so that the shipped model's" \
    "training folder is not rebuilt from other inputs" >&2
  exit 1
fi
PYTHON="${PYTHON:-python3}"
BASE_DATA_DIR="${BASE_DATA_DIR:-$HERE/data.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth}"
SPIKED_TABLES_DIRS="${SPIKED_TABLES_DIRS:-$HERE/simulated_expansions/work_spiked_samples/tables $HERE/simulated_expansions/work_lower_coverage_copies_of_spiked_samples/tables}"
DATA_DIR="${DATA_DIR:-$HERE/data.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth_plus_simulated_expansions_v4}"
HELDOUT_DATA_DIR="${HELDOUT_DATA_DIR:-$HERE/data_eval_43.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth}"
DATE="$(date +%Y%m%d)"
MODEL_OUT="${MODEL_OUT:-$HERE/model/genotype_quality_model_from_HG002_and_CHM1_CHM13_plus50.${DATE}.json.gz}"
RECIPE="${RECIPE:-$HERE/genotype_quality_model_recipe.json}"
TRAIN_CAP="${TRAIN_CAP:-3000000}"
CV_TRAIN_CAP="${CV_TRAIN_CAP:-400000}"

stop_because_input_is_missing() {
  echo "ERROR: $1; build it first (README.md, \"Building the training tables\")" >&2
  exit 1
}
[ -d "$BASE_DATA_DIR" ] || stop_because_input_is_missing "BASE_DATA_DIR $BASE_DATA_DIR not found"
spiked_tables_dir_args=()
for spiked_tables_dir in $SPIKED_TABLES_DIRS; do
  [ -d "$spiked_tables_dir" ] || stop_because_input_is_missing "spiked tables folder $spiked_tables_dir not found"
  spiked_tables_dir_args+=(--spiked-tables-dir "$spiked_tables_dir")
done
[ ${#spiked_tables_dir_args[@]} -gt 0 ] || stop_because_input_is_missing "SPIKED_TABLES_DIRS names no folder"
accept_judging_rule_args=()
for judging_rule in ${ACCEPT_JUDGING_RULES:-}; do
  accept_judging_rule_args+=(--accept-judging-rule "$judging_rule")
done

echo "==== [1/4] assemble the training tables with the spiked samples ======="
"$PYTHON" simulated_expansions/add_to_training_tables.py --base-data-dir "$BASE_DATA_DIR" \
  "${spiked_tables_dir_args[@]}" ${accept_judging_rule_args[@]+"${accept_judging_rule_args[@]}"} \
  --out-data-dir "$DATA_DIR" --training-population variant_loci --training-population all_loci

echo "==== [2/4] train every regime in one run, with RECIPE's settings ======"
"$PYTHON" train.py --data-dir "$DATA_DIR" --out "$MODEL_OUT" --train-cap "$TRAIN_CAP" --recipe "$RECIPE"

echo "==== [3/4] evaluate (5-fold CV) + HTML report ========================="
# Homopolymer-only CV first (writes results_homopolymer.json + dir_oof_homopolymer.npz), so the
# render below includes the homopolymer panels + the Excluded/Only-Homopolymers toggles.
"$PYTHON" report.py --data-dir "$DATA_DIR" --cv-train-cap "$CV_TRAIN_CAP" --homopolymer-cv
# The main render also regenerates the held-out HPRC artifacts from HELDOUT_DATA_DIR's parquets (skipped if absent).
"$PYTHON" report.py --data-dir "$DATA_DIR" --model "$MODEL_OUT" --cv-train-cap "$CV_TRAIN_CAP" \
  --heldout-eval-data-dir "$HELDOUT_DATA_DIR"

echo "==== [4/4] compare new model vs previous (held-out) ==================="
# Post-hoc convenience: apply the new model AND the previous/deployed model to the held-out HPRC set
# and print per-regime metric deltas. Self-skips (prints a note) if HELDOUT_DATA_DIR has no held-out
# parquets or no previous model exists. Non-fatal: never fails the pipeline.
"$PYTHON" compare_models.py --new-model "$MODEL_OUT" --data-dir "$HELDOUT_DATA_DIR" \
  || echo "(model comparison step failed: non-fatal)"

echo "======================================================================="
echo "DONE"
echo "  model:  $MODEL_OUT"
echo "  report: $HERE/report/$("$PYTHON" -c 'import sys, report; print(report.report_html_name(sys.argv[1]))' "$MODEL_OUT")"
