# How each regime's settings are chosen (fixed 2026-12-17, before any tuning results were seen)

Settings are chosen per genotyping regime by 5-fold chromosome-clean cross-validation on the training people only
(`tune_regime_settings.py`: report.make_folds' chromosome groups; each fold trains with `train.fit_genotyping_regime`
leaving the test chromosomes out entirely, then scores the test chromosomes). No held-out person (heldout.SAMPLES, the
untouched spiked test people in `simulated_expansions/untouched_test_people.txt`) is used.

Metrics, pooled over the five folds' test chromosomes:

- **E** (primary; large and pathogenic expansions first): of the spiked samples' simulated expanded alleles (those
  of the simulation manifests; not a carrier's own allele, nor a matched control's alleles) that ExpansionHunter
  called correctly, the share doubted (pTooLong ≥ 0.5).
- **M_nh**, **M_h**: gated MAE (|truth − call|, the call corrected by the LCF where pOk < 0.5) of the real people's
  variant-locus alleles, non-homopolymer and homopolymer motifs.
- **F**: the share of real people's correct calls at loci where the truth equals the reference that are flagged
  (pOk < 0.5) (all-loci rows; reported for every regime, used where the regime has such rows).

Rule, for each regime:

1. Keep the candidates whose M_nh and M_h are each within 1% of the best candidate's.
   1b. (Added 2026-12-21, after the full_spanning results, before choosing or training.) In full_spanning, also drop
   candidates whose F is 5% or more: the ship rule requires under 5% of correct reference-length full_spanning calls
   to get pOk < 0.5, so such a candidate cannot ship. Without this step the rule picked variant_loci_full_logit
   (E 2.56%, F 35.2%) over the all-loci candidates (E 4.3%, F 2.2%). It uses only the training-people CV metrics.
2. Among those, take the one with the lowest E; differences in E smaller than 0.5 percentage points count as ties.
3. Break remaining ties by the lowest F, then by the fewest settings that differ from train.py's defaults.

The chosen settings go into `genotype_quality_model_recipe.json` unchanged, and the model is trained from it in one
`train.py --recipe` run. That model is then scored once on the untouched spiked test people (and, as before, the 81
held-out people and the clinical cases); those results are reported, not used to change the settings.
