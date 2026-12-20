# ExpansionHunterGenotypeQualityModel

Training pipeline for the per-allele **genotype-quality model** used by the bw2 fork of
[ExpansionHunter](https://github.com/Illumina/ExpansionHunter). Given an EH allele call it predicts:

- **`PredictedLengthCorrectionFactor`** = `eh/true` (the q-median head; `<1` call too short, `>1` too long;
  recovered truth ≈ `AlleleSize / LCF`),
- **`pOk` / `pTooShort` / `pTooLong`** — the direction head's calibrated class probabilities.

The trained model serializes to a gzipped JSON (`format_version: 3`) that the EH binary compiles in
(`ehunter/genotype_quality/GenotypeQualityModel.cpp` parses it). The downstream rule is "apply the LCF
only when `pOk < 0.5`". EH applies that rule to the LCF it writes (1 wherever the written `pOk` is 0.5 or more) but
never changes a call itself; this repository's evaluations apply the same rule to the model's own predictions.

## One command

```bash
pip install -r requirements.txt
./train_model.sh
```

`train_model.sh` trains the model ExpansionHunter ships from training tables built beforehand (see
[Building the training tables](#building-the-training-tables)) and writes the dated model + an HTML report, in four
stages:

1. **`simulated_expansions/add_to_training_tables.py`**: links the training people's per-source parquets
   (`BASE_DATA_DIR`) and the spiked samples' (`SPIKED_TABLES_DIRS`) into a data folder of their own (`DATA_DIR`) and
   assembles its variant-locus (`parquet/`) and all-loci (`parquet_all_loci/`) training tables.
2. **`train.py --recipe genotype_quality_model_recipe.json`**: trains all three regimes in one run, each with its own
   settings from the recipe file (the settings are `train.py`'s options of the same names), drawing up to 3,000,000
   training rows per regime with one quota per motif-size category. `quick` and `full_spanning` direction heads train on
   the variant-locus training rows plus 500,000 rows at loci where the truth equals the reference (weighted
   `sqrt_ratio`), with length correction on the variant-locus rows; `full_nonspanning` trains on the variant-locus
   tables with the unconstrained 3x3 logit calibration. No regimes of separate runs are combined, so rerunning with the
   same inputs rebuilds the model; each regime's settings, command, training-table checksums and code version are
   recorded in the model's `training_provenance`. Each run round-trip-verifies that the serialized trees and
   calibration reproduce sklearn's predictions.
3. **`report.py`** — 5-fold chromosome-clean cross-validation, then `report/model_report.<model date>_model.html`
   (e.g. `model_report.2026-10-24_all_loci_model.html` for `..._CHM1_CHM13_all_loci.20261024.json.gz`: the
   `--model` file's date, then whatever its name has between `CHM1_CHM13` and the date, so reports of different
   models don't overwrite each other) with the
   raw-EH-vs-gated-LCF MAE chart, per-genotyping_regime held-out accuracy, and — separately for each of
   the two heads — a relative-feature-importance panel and an add-one-feature ablation curve (see
   [Feature importance and ablation](#feature-importance-and-ablation)). The cross-validation fits
   `train.py`'s default recipe (variant-locus rows, no `--quota-by-motif-size-category`), not the recipe file's. The
   report's held-out HPRC section, its HG002 genome section (HG002 is a training sample) and stage 4 score the model
   `train_model.sh` writes.
4. **`compare_models.py`** — applies the new model and the deployed one to the held-out samples
   (`HELDOUT_DATA_DIR`) and prints a per-sample paired comparison (skipped when the held-out parquets are not built).

The recipe is `genotype_quality_model_recipe.json` (`RECIPE` to use another); the header of
`train_model.sh` lists the environment variables that change them (setting `BASE_DATA_DIR` or `SPIKED_TABLES_DIRS`
requires setting `DATA_DIR` too, so the shipped model's training folder is not rebuilt from other inputs). Every stage
runs again on every run.

## Building the training tables

`train_model.sh` starts from tables that take one-time work, mostly on Hail Batch. For the shipped model:

1. **Per-source parquets of two ExpansionHunter runs**, built with `build_per_source_parquets_on_hail_batch.py`
   against the truth in `dataset.TRUTH_GENOTYPES_ROOT` (the "new truth" of the folder names): the EH e90307c run's
   (`dataset.EH_RESULTS_ROOT`) in `data/` and `data_eval_43/`, and the EH b1fbc23 run's in folders of their own:
   ```bash
   python3 build_per_source_parquets_on_hail_batch.py --no-wait
   python3 build_per_source_parquets_on_hail_batch.py --download      # after the jobs finish
   python3 build_per_source_parquets_on_hail_batch.py --no-wait \
       --eh-results-root gs://tandem-repeat-explorer/tool_genotype_quality/expansion_hunter_v2.1
   python3 build_per_source_parquets_on_hail_batch.py --download \
       --eh-results-root gs://tandem-repeat-explorer/tool_genotype_quality/expansion_hunter_v2.1 \
       --data-dir data.eh_b1fbc23_jsons_extracted_with_new_truth \
       --heldout-data-dir data_eval_43.eh_b1fbc23_jsons_extracted_with_new_truth
   ```
2. **The homopolymer hand-off fix.** EH e90307c handed some homopolymer loci from the fast path to the full genotyper,
   where poly-G artifact reads made it call false 200-300 repeat alleles; EH 5656d6a stops that.
   `build_per_source_parquets_with_homopolymer_handoff_fix.py` gives every homopolymer locus that the b1fbc23 run
   genotyped on the fast path and the e90307c run did not its b1fbc23 rows, and keeps every other row:
   ```bash
   python3 build_per_source_parquets_with_homopolymer_handoff_fix.py --skip-assembly \
       --old-data-dir data.eh_b1fbc23_jsons_extracted_with_new_truth \
       --old-heldout-data-dir data_eval_43.eh_b1fbc23_jsons_extracted_with_new_truth \
       --out-data-dir data.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth \
       --out-heldout-data-dir data_eval_43.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth
   ```
   The two output folders are `train_model.sh`'s `BASE_DATA_DIR` and `HELDOUT_DATA_DIR`. The script also needs the
   b1fbc23 tables the earlier models were trained on (the same JSONs extracted by the code of that time) in
   `data/real_quick.eh_b1fbc23/` and `data_eval_43/real_43.eh_b1fbc23/` (`--b1fbc23-training-combos-dir`,
   `--b1fbc23-samples-dir`): it checks every replaced variant locus against them and stops with an error when they are
   missing. They are not in the repository, and today's code cannot rebuild them. Tables from a run of EH 5656d6a or
   later would not need this step.
3. **Truth labels the short reads contradict**, marked in both output folders of step 2 (see
   [Truth labels the short reads contradict](#truth-labels-the-short-reads-contradict)):
   ```bash
   python3 check_truth_genotypes_against_short_reads.py --no-wait \
       --data-dir data.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth \
       --heldout-data-dir data_eval_43.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth
   python3 check_truth_genotypes_against_short_reads.py --mark \
       --data-dir data.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth \
       --heldout-data-dir data_eval_43.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth
   ```
4. **Spiked samples**: training people's reads at the known disease loci with simulated expanded alleles added, made
   by `simulated_expansions/make_spiked_samples.sh` (see `simulated_expansions/README.md`), which reads the people's
   sex and their marked truth labels from the per-source parquets of step 2's training folder (after step 3):
   ```bash
   REFERENCE_FASTA=HG38_FA BILLING_PROJECT=PROJECT GCS_DIR=gs://... simulated_expansions/make_spiked_samples.sh
   ```
   It spikes 45 people (`spike_in_expansions.SPIKED_PEOPLE`): every `dataset.PROMOTED_HELDOUT_SAMPLES` person except
   the 5 that `train.py` holds out for calibration, since a calibration person must not be spiked. The spiked samples
   go to `simulated_expansions/work_spiked_samples/`, and their lower-coverage copies, each with a matched control, to
   `simulated_expansions/work_lower_coverage_copies_of_spiked_samples/`; the two folders' `tables/` subfolders are
   `train_model.sh`'s `SPIKED_TABLES_DIRS`.

Step 1 needs `gcloud`/`gsutil` authenticated with read access to `gs://tandem-repeat-explorer` and
`gs://str-truth-set-v2`; the Hail Batch steps need a billing project. Step 3 reads the CRAMs of all 133 people
(training and held-out) and step 4 those of the spiked training people, listed in a `short_read_paths.tsv` at the
repository root that is not committed (tab-separated, with the columns `sample_label`, `reads_path` and
`reads_index_path`); step 4 also needs samtools, bwa, a local hg38 and the bwa index of the hg38 the reads were aligned
to (see `simulated_expansions/README.md`).

## Model structure

Three **genotyping_regime experts**, routed per allele (`features.genotyping_regime_of`):

| genotyping_regime | rows it serves |
|---|---|
| `quick` | QuickGenotype fast-path (`processLocusFast`) alleles |
| `full_spanning` | full-genotyper alleles with ≥1 spanning read at the called size |
| `full_nonspanning` | full-genotyper alleles with no spanning reads at the called size (flanking/IRR; spanning reads may support other sizes) |

Each expert = two scikit-learn `HistGradientBoosting` heads (`model.py`):
- **q-median** — quantile regressor on `t = log(eh) − log(true)`; `LCF = exp(t)`. It also reads the direction
  head's 3 uncalibrated class probabilities.
- **direction** — 3-class classifier + multinomial logit calibration (`model.train_direction`); per-class isotonic
  calibration only for a `full_nonspanning` head trained with
  `train.py --full-nonspanning-balance-too-long-and-too-short-by-called-size`, whose calibration rows are weighted.

In `train.py` each head is fit to a **fixed** number of boosting iterations per regime
(`train.ITERATIONS_BY_REGIME`: direction 250 / 1,000 / 1,000 and q-median 200 / 2,000 / 2,000 for
quick / full_spanning / full_nonspanning). With people held out, early stopping never stops: more trees
keep learning catalog loci that new people share, so the sizes trade held-out accuracy against model size and
runtime (quick calls are ~93% of the alleles ExpansionHunter scores on HG002 chr22, so quick's sizes dominate the
number of tree evaluations). The measurements that chose these particular sizes are not recorded, and
`model_size_curves.py` does not reproduce them: it pairs d direction iterations with 2d q-median iterations, so it
can't select quick's (250, 200). After the training pool changes, its learning curves (one run per regime, then
`--plot` / `--pick --tolerance 0.02`) suggest candidate sizes to re-evaluate. The direction calibration is
fit on 5 held-out **people**, so the trees train on every chromosome. HG002 and CHM1_CHM13 are never held out whole:
each gives one autosome to the calibration set, so it also sees 10x, 20x and 46x data, and those loci
are still learned from everyone else. Calibration uses only the pool's representative rows
(`dataset.py` adds training-only rows of rare called sizes on top of a uniform per-source sample). The
report's cross-validation (`report.py`) instead holds out chromosomes, to measure accuracy on loci the
model never saw; its ablations use a manual `warm_start` early-stopping loop. `train.py` draws the
training rows with quotas over motif type and called allele size, and fits the q-median head only on
rows the `pOk < 0.5` gate fires on (judged out of fold), because the LCF is applied only to those.

## Feature importance and ablation

Both heads get the same two diagnostics, computed independently of each other, because a feature that
pins down *how far off* a call is need not be the one that says *whether* it is off:

| | q-median head (LCF) | direction head (`pOk` / `pTooShort` / `pTooLong`) |
|---|---|---|
| permutation importance | rise in pinball loss (sklearn `permutation_importance`) | rise in multinomial log-loss of the **calibrated** probabilities (`model.predict_proba`, i.e. classifier + calibration — what EH actually emits) |
| add-one-feature ablation | held-out MAE `mean\|true − eh/LCF\|` | held-out multinomial log-loss |
| `k = 0` anchor | raw EH, no correction | the class prior: that fold's training-set class frequencies emitted for every allele |

Both ablations re-fit their head on the top-1, then top-2, ... features of **their own** importance
order, on one fold and the same rows (`report._ablation_split`), so the two curves describe the same
alleles. Each ablation costs one head fit per prefix length, so the direction curve roughly doubles the
ablation stage's runtime; `report.py --ablation-only` recomputes just the curves from a cached
`results.json`. Alongside the plotted log-loss, every `dir_ablation` point also stores the one-vs-rest
AUCs, average precisions and calibration error, so the curve can be re-plotted against a different
metric without re-fitting.

## Training data

One row per allele **ExpansionHunter actually scores**. EH emits one `AlleleQualityMetrics` entry per
allele and runs the model once per entry, but only **one** entry for a homozygous or hemizygous call —
so the second genotype copy of a hom call is an allele inference never produces. `eh_json.py` still
emits it (the accuracy-by-size report's truth join needs two rows per locus) and marks it
`has_own_quality_metrics = False`. Before `dataset.label_and_filter` drops that second copy, it folds
its truth allele into the kept `allele_rank = 0` row: if either truth allele fails tolerance (e.g. a
`10/10` homozygous call on a heterozygous `10/50` expansion), the homozygous entry is labeled with the
failing truth allele for both the direction head (`pOk`/`pTooShort`/`pTooLong`) and the length head
(`PredictedLengthCorrectionFactor`). On a homozygous call, `pOk` therefore means "the homozygous
genotype call is right (neither allele missed)", while heterozygous calls keep per-allele `pOk`.

**HG002** (10× / 20× / 31×) + **CHM1_CHM13** (46×), illumina WGS, plus 50 single-coverage 1kGP/HPRC
samples (`dataset.PROMOTED_HELDOUT_SAMPLES`; 54 training sources in all) chosen for ancestry/sex
diversity at large allele sizes: 49 of them come from the 138 samples that have both a DipCall-based truth set and a
Broad short-read CRAM, and the 50th, NA12878, is added separately (its short reads are not in that CRAM list). 15 of the 18 populations among the 138 are
represented, 25 female / 26 male (counting HG002). Eight of
the 138 are excluded from both training and held-out because their DipCall truth lost almost all of
chrX/chrY (HGSVC2 males listed in str-truth-set-v2's
`filter_vcfs_v2/samples_excluded_from_downstream_analyses.tsv`); the 3 missing populations (IBS, ITU,
MXL) had only excluded samples. The remaining 81 of the 138 (138 - 49 promoted - 8 excluded) are the held-out panel
(`heldout.SAMPLES`); the comment above
`PROMOTED_HELDOUT_SAMPLES` records the selection rule. The model uses **no locus-id feature** — the realistic "train on some samples,
apply to new samples" setting. It *does* use the per-locus `coverage` EH reports
(`LocusResults.Coverage`), so the pool's coverage range (10x-46x) is the range the model is
calibrated over; a sample far outside it is extrapolation. `data/`, `model/`, `report/`, `results/`
are gitignored and rebuilt from sources.

The shipped model also trains on **spiked samples**: training people's reads at the 60 known disease loci with
simulated reads of an expanded allele added, because healthy genomes have almost no alleles in the pathogenic range
(see `simulated_expansions/README.md`). A spiked sample holds its person's reads, so `train.py` groups it with that
person where it splits people for the out-of-fold gate and where it holds out an always-trained person's rows on one
autosome; it never draws a spiked sample as a calibration person, and refuses a table in which a calibration person has
spiked samples.

### Truth labels the short reads contradict

An assembly can miss a heterozygous allele or get a repeat's length wrong. Where ExpansionHunter's call agrees with the
reads but not with such a truth, the row is labeled `TOO_LONG` or `TOO_SHORT` although the call is right.

`check_truth_genotypes_against_short_reads.py` checks each of the 133 people at every locus where a call in any of the
person's per-source parquets disagrees with the truth (including the second copy of a homozygous call and 0-repeat truth
alleles, which training leaves out but the all-loci early warning scores):

1. One Hail Batch job per person streams the person's CRAM via CloudFUSE (`--copy-cram` copies it instead) and
   measures the repeat length in each read between the
   20 bp reference flanks next to the locus (`measure_repeat_lengths_in_short_reads.py`; no genotyper, so the check
   does not depend on ExpansionHunter). The output's name carries a hash of the loci list and the measuring script's code
   (not its comments or docstrings), so a new truth set or EH run gets new measurements.
2. `--mark` judges each locus against the truth genotype and writes the column `truth_contradicted_by_short_reads` into
   every per-source parquet. A locus is marked only when at least 10 reads were measured, the reads show an allele the
   truth lacks, and the truth genotype can't explain the reads (only reads with mapping quality 40 or more count). The
   reads show such an allele as either at least 4 clean spanning reads within 1 repeat of a common length, or at least
   4 reads longer than the truth's long allele of which
   at least 3 are clean and can't come from a poly-G or low-quality read end, and at least 2 span the repeat within 1
   repeat of a common length unless at least 2 clean ones show an allele longer than 90 bp (the only evidence against
   an allele too long for a read to span). They must be at least 25% of the spanning reads (for the spanning-read cluster) or of all
   measured reads (for the longer reads), and at least 2 repeats and 3 bp away from the truth. The truth can't explain the reads when it is homozygous, when one of its alleles short enough to be
   spanned has almost no read support, or, for longer reads, when its long allele is itself too long to be spanned.
   Loci without unique flanks and 1-repeat differences are never marked.

```bash
python3 check_truth_genotypes_against_short_reads.py --no-wait   # after the per-source parquets are final
python3 check_truth_genotypes_against_short_reads.py --mark      # after the jobs finish
```

Training leaves the marked rows out (`dataset.py --keep-truth-labels-contradicted-by-short-reads` keeps them), and
`dataset.assemble_branch` refuses parquets that were never marked; a rebuilt parquet loses the column and has to be
marked again. The report's 5-fold cross-validation runs on the assembled training tables, so it leaves the marked rows
out too. The held-out evaluations (`heldout.py`, the report's held-out section) score every row by default, so their
numbers stay comparable between models trained with and without this filter. Once every held-out
parquet is marked (`--mark` without `--training-people-only`), `compare_models.py` also scores the held-out samples
without the marked rows and prints a combined verdict saying whether the new model loses strata in either row set. The
verdicts are advice: deciding to ship stays manual, and a new model should be no worse on either, because the full rows
penalize a model that is right where the truth is wrong and the filtered rows can't see a model that trusts misleading
reads.
Each person's judgments are kept in `<--data-dir>/short_read_checks_of_truth_genotypes/` (`data/` by default).

## Feature-order contract

`features.py` (`QUICK_FEATURES` / `FULL_FEATURES` + the engineered CI columns) defines the feature
vector order, and `GenotypeQualityFeatures.cpp` carries the same list on the C++ side. The model JSON
declares its own `feature_names`, and `GenotypeQualityAnnotator.cpp` materializes the model's vector
**by name** from the assembler's output, rejecting a model that asks for a feature the binary does
not produce. So adding a feature does **not** need a `format_version` bump: `format_version` tracks
the serialization schema (trees / softmax / calibration), and an older binary already rejects a newer
model with a precise "requires feature 'x'" error. An engineered feature that `features.py` computes from columns the
parquets already hold (`ENGINEERED_FEATURES`) needs no rebuild. A change to what `eh_json.py` extracts does require
rebuilding every per-source parquet, since the extracted columns come out of `eh_json.py` at extract time, then marking
and assembling them again (a rebuilt parquet loses its truth marks, and the assembly refuses unmarked parquets).
For a `dataset.py` data folder:

```bash
python3 dataset.py --data-dir DIR --build-only --keep-hom-ref-loci   # rebuilds every off-contract parquet
python3 check_truth_genotypes_against_short_reads.py --mark --data-dir DIR --heldout-data-dir HELDOUT_DIR
python3 dataset.py --data-dir DIR --keep-hom-ref-loci --training-population variant_loci --training-population all_loci
```

`--keep-hom-ref-loci` keeps the hom-ref loci the all-loci tables need (leave it out, and `all_loci`, for
variant-locus tables only). Only a new or missing column makes a parquet off-contract: after changing how an existing
column is computed, add `--force` to the first command, or the parquets built by the old code are kept. `--mark` reports people whose loci changed as not measured; launch their measuring jobs
first (see [Truth labels the short reads contradict](#truth-labels-the-short-reads-contradict)). The held-out panel's
parquets are rebuilt with `heldout.build_sample(..., force=True)`. The shipped model's folders are built on Hail
Batch: redo the steps of [Building the training tables](#building-the-training-tables), adding `--force-build-step` to
both `--no-wait` commands of step 1 (otherwise the cloud outputs of the old extraction code are downloaded again), after
which
`train_model.sh`'s first stage re-links and assembles its data folder with the spiked samples (`dataset.py` refuses to
build in a folder holding spiked samples).

`features_tests.py` checks the two lists against each other three ways: `FULL_FEATURES` is
`QUICK_FEATURES` plus 8 full-only features (`hq_unamb_total`, the two flank depths, `inrepeat_total` and four ratios
derived from them), the list matches a spelled-out literal in the test (so a
one-sided edit is deliberate), and — whenever a local `~/code/ExpansionHunter-bw2` checkout is present
— the list parsed straight out of `GenotypeQualityFeatures.cpp` matches too.

## Retraining after an ExpansionHunter change

A feature's *value* can change without its *name* changing, and nothing in the feature-name contract
catches that. The training parquets are parsed from EH's own output JSON, so any EH change that alters
a field the model reads makes every existing parquet describe a binary that no longer exists: the model
would be fit on one distribution and deployed against another, silently.

`dataset._check_freshness` is the guard. It re-downloads a local copy whose bucket object has changed, and, when a
local `~/code/ExpansionHunter-bw2` checkout is present (without one only this build check is skipped), compares
builds: every EH output JSON stamps the build that produced it in `RunInfo.Version`, and the download step refuses
to proceed unless that build is equivalent to the checkout's HEAD (`dataset._eh_build_is_current`): the same commit,
or an older one after which only changes known to leave the JSON fields this repository reads unchanged have landed
(docs, CI, VCF-writer and embedded-model changes, build-only options, and listed commits). A JSON from a
non-equivalent build has to be regenerated by re-running EH, since re-downloading the same object cannot fix it. **Note that EH's CMake reads the sha at *configure* time**, so a rebuild
in an existing build directory stamps whatever sha that directory was configured with; re-run `cmake`
before generating JSONs meant for training, or the stamp will name the wrong commit.

## Files

| file | role |
|---|---|
| `train_model.sh` | trains, reports and compares the shipped model from the built training tables |
| `combine_genotyping_regimes_of_two_models.py` | builds a model from selected regimes of one model and the remaining regimes of another |
| `eh_json.py` | EH-JSON → per-allele feature rows (gzip-aware) |
| `features.py` | feature contracts, size-tolerance band, genotyping_regime routing, labels |
| `dataset.py` | GCS download + parquet assembly |
| `build_per_source_parquets_on_hail_batch.py` | builds the per-source parquets on Hail Batch, one job per source |
| `build_per_source_parquets_with_homopolymer_handoff_fix.py` | the homopolymer hand-off fix of the per-source parquets |
| `simulated_expansions/` | the spiked samples (see its README) |
| `check_truth_genotypes_against_short_reads.py` | marks the truth labels each person's own short reads contradict (Hail Batch jobs + `--mark`) |
| `measure_repeat_lengths_in_short_reads.py` | measures repeat lengths in reads, inside those jobs |
| `short_read_paths.tsv` | each person's CRAM and index (HG002's full-depth CRAM for all three of its coverages); not committed, see [Building the training tables](#building-the-training-tables) |
| `model.py` | the two heads + JSON serialization + round-trip verification + vectorized JSON inference |
| `metrics.py` | held-out accuracy / direction / gated-MAE metrics |
| `report.py` | 5-fold CV + HTML report (MAE chart, feature importance, ablation, optional 81-sample held-out section) |
| `heldout.py` | external validation: apply the exported `.json.gz` to the 81 held-out samples |
| `*_tests.py` | unit tests (`python3 -m unittest discover -p "*_tests.py"`) |

## External validation (optional)

`heldout.py` loads the exported model from its `.json.gz` (the exact format ExpansionHunter
consumes) and **applies it unchanged — no re-fitting** — to the 81 held-out short-read samples absent
from the training pool (see Training data above), scoring against their truth. `heldout.py` itself writes a standalone
`report/heldout.json` benchmark dump; the report's held-out HPRC section is fed by the
`report/eval_heldout_hprc.json` / `report/stacked_heldout_hprc.json` artifacts, which `report.py`
**regenerates by default** from the locally-built held-out parquets (via `gen_datasets.generate`, no
download) — pass `--skip-heldout-samples` to opt out. The parquets are read from the `real_43/` folder of a
held-out tree; when several held-out trees exist side by side, one per ExpansionHunter
extraction and truth version, name the one built from the same extraction the model was trained on with
`report.py --heldout-eval-data-dir` (`gen_datasets.py` takes the same option, `heldout.py` and `compare_models.py` call it
`--data-dir`), and the report's held-out section names the tree it read. `heldout.py --build-only --data-dir
data_eval_43` builds those parquets locally (about 0.7 GB of gzipped JSON per sample on the v2.1 catalog, so about 57 GB for all 81, downloaded
one sample at a time and deleted after use). The shipped model's held-out tree comes from the homopolymer hand-off fix
instead (see [Building the training tables](#building-the-training-tables)), and `train_model.sh` passes it to
`report.py` and `compare_models.py` as `HELDOUT_DATA_DIR`. It is also the default of all four scripts
(`heldout.DEFAULT_HELDOUT_DATA_DIR`); `heldout.py` evaluates such hand-off-fixed parquets as they are and refuses to
rebuild them.

## Tests

```bash
python3 -m unittest discover -p "*_tests.py"
```
