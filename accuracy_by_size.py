"""Stacked-bar "tool accuracy by true allele size" plot -- a faithful matplotlib replica of
str-truth-set's ``figures_and_tables/plot_tool_accuracy_by_allele_size.py`` (the figure the
str-truth-set-v2 tool-comparison viewer shows).

Two panels share the x-axis ``True Allele Size - Number of Repeats in Reference`` (= the truth's
``DiffFromRefRepeats``), binned into 27 size bins:
  - left  : stacked allele COUNTS ("Number of Alleles"),
  - right : stacked FRACTIONS ("Fraction of Alleles", to 1.0) with per-bin allele counts on top.

Each allele is colored by how the genotyped call compares to truth (``DiffRepeats = call - truth``):
No Call / Called Hom Ref / Called Het Ref / Wrong Direction, then the signed magnitude bands
(-21 or more ... -2, Same, 2 ... 21 or more). "Same" = within +/-1 repeat (widening for long
alleles), as in str-truth-set. With a corrected cap (gen_datasets' --corrected-cap, 400,000 by
default, counting the called alleles ExpansionHunter scores: one per homozygous call) every panel, raw
included, covers only a seeded whole-locus sample of each parquet, which also keeps both copies of each
homozygous call and the no-calls of those loci, so the counts match str-truth-set's published numbers
only with --corrected-cap 0.

The category boundaries, colors, x-bins and override precedence are transcribed verbatim from that
str-truth-set script; its title calls the "Same" alleles "exactly right", while this one says what
"Same" counts. Pure functions; no global state.
"""

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Stacked categories in ascending hue order (= legend top->bottom). Verbatim from the str-truth-set script's
# hue_sorter ordering; the colors are the exact hex codes it emits (fixed specials + Blues_r(5)/
# Oranges_r(5) ramps for the 5 negative / 5 positive magnitude bands).
CATEGORIES = ("No Call", "Called Hom Ref", "Called Het Ref", "Wrong Direction",
              "-21 or more", "-8 to -20", "-5 to -7", "-3 to -4", "-2", "Same",
              "2", "3 to 4", "5 to 7", "8 to 20", "21 or more")
CATEGORY_COLORS = {
    "No Call": "#C5C5C5", "Called Hom Ref": "#C9342A", "Called Het Ref": "#734B4B",
    "Wrong Direction": "#99FFEF",
    "-21 or more": "#105BA4", "-8 to -20": "#3787C0", "-5 to -7": "#6CAED6",
    "-3 to -4": "#ABD0E6", "-2": "#D6E6F4", "Same": "#50AA44",
    "2": "#FEDFC0", "3 to 4": "#FDB97D", "5 to 7": "#FD8E3D", "8 to 20": "#E95E0D",
    "21 or more": "#B63C02"}

# x-axis bins on (true - ref) repeats. Upper-inclusive integer edge of bins 0..25; bin 26 is the
# open ">= +31" tail and bin 0 the open "<= -31" tail (bin_size=2 pairing, special wide >=21 bins).
_X_UPPER = np.array([-31, -26, -21, -19, -17, -15, -13, -11, -9, -7, -5, -3, -1, 0,
                     2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30], dtype=float)
X_LABELS = ("-31 or more", "-26 to -30", "-21 to -25", "-19 to -20", "-17 to -18", "-15 to -16",
            "-13 to -14", "-11 to -12", "-9 to -10", "-7 to -8", "-5 to -6", "-3 to -4", "-1 to -2",
            "0", "+1 to +2", "+3 to +4", "+5 to +6", "+7 to +8", "+9 to +10", "+11 to +12",
            "+13 to +14", "+15 to +16", "+17 to +18", "+19 to +20", "+21 to +25", "+26 to +30",
            "+31 or more")


def xbin(true_minus_ref):
    """Maps each (true - ref) value to a size-bin index in ``[0, len(X_LABELS))`` (rounded to int); a NaN or
    infinite value (e.g. from a missing reference size) maps to -1, which is in no bin."""
    v = np.round(np.asarray(true_minus_ref, dtype=float))
    return np.where(np.isfinite(v), np.clip(np.searchsorted(_X_UPPER, v, side="left"), 0, len(X_LABELS) - 1), -1)


def classify(d, n, drr_truth, drr_tool, is_ref_allele, is_hom_ref):
    """Returns the per-allele category (one of ``CATEGORIES``) for each allele.

    Mirrors the str-truth-set script exactly. ``d = call - truth`` (NaN => No Call); ``n`` = called NumRepeats
    (for the long-allele "Same" tolerance widening); ``drr_truth``/``drr_tool`` = each side's
    DiffFromRef (for Wrong Direction); ``is_ref_allele``/``is_hom_ref`` = the tool's ref-call flags.
    Override precedence (last wins): magnitude band -> Wrong Direction -> Het Ref -> Hom Ref; No Call
    (NaN d) survives because the override conditions require non-NaN tool columns.
    """
    d = np.asarray(d, dtype=float)
    n = np.asarray(n, dtype=float)
    drr_truth = np.asarray(drr_truth, dtype=float)
    drr_tool = np.asarray(drr_tool, dtype=float)
    is_ref_allele = np.asarray(is_ref_allele, dtype=bool)
    is_hom_ref = np.asarray(is_hom_ref, dtype=bool)

    nocall = np.isnan(d)
    di = np.round(np.where(nocall, 0.0, d))
    a = np.abs(di)
    neg = di < -1
    same = (a <= 1) | ((n > 120) & (a <= 2)) | ((n > 240) & (a <= 3)) | ((n > 360) & (a <= 4))

    lab = np.full(d.shape, "Same", dtype=object)
    for mask, pos_label, neg_label in (
            (a == 2, "2", "-2"),
            ((a >= 3) & (a <= 4), "3 to 4", "-3 to -4"),
            ((a >= 5) & (a <= 7), "5 to 7", "-5 to -7"),
            ((a >= 8) & (a <= 20), "8 to 20", "-8 to -20"),
            (a >= 21, "21 or more", "-21 or more")):
        m = mask & ~same
        lab[m & ~neg] = pos_label
        lab[m & neg] = neg_label

    wrong_dir = ((drr_truth != 0) & (drr_tool != 0) & ~np.isnan(drr_truth) & ~np.isnan(drr_tool)
                 & (np.sign(drr_truth) != np.sign(drr_tool)))
    lab[wrong_dir] = "Wrong Direction"
    lab[(drr_truth != 0) & is_ref_allele] = "Called Het Ref"
    lab[(drr_truth != 0) & is_hom_ref] = "Called Hom Ref"
    lab[nocall] = "No Call"
    return lab


# LCF-correction variants shown on the report's "LCF correction" pill. Each applies
# corrected = round(eh / LCF) only to the alleles passing its gate; "raw" applies no correction.
# (key, pill label, title note, gate). A gate's "pok" is the pOk upper bound; "nonspanning" restricts
# it to full_nonspanning-regime alleles. Gating is on pOk alone (no LCF-magnitude guard), matching the
# eval-side LCF correction.
CORRECTION_VARIANTS = (
    ("raw", "Raw EH", "", None),
    ("p050", "LCF-corrected (pOk < 0.5)", " — LCF-corrected (pOk < 0.5)", {"pok": 0.5}),
    ("p025", "LCF-corrected (pOk < 0.25)", " — LCF-corrected (pOk < 0.25)", {"pok": 0.25}),
    ("p050ns", "LCF-corrected (pOk < 0.5 and non-spanning)",
     " — LCF-corrected (pOk < 0.5, non-spanning only)", {"pok": 0.5, "nonspanning": True}),
)

# Repeat-purity filter for the accuracy-by-size pill. "off" counts every allele; the filtered variant
# keeps only alleles whose truth repeat purity exceeds the threshold (purity is on a 0-1 scale, so 0.95
# = 95% pure). (key, pill label, min purity or None).
PURITY_VARIANTS = (
    ("off", "Off", None),
    ("p95", "> 0.95 pure", 0.95),
)

# pOk-stratum filter for the accuracy-by-size pill: keeps only the alleles on one side of a threshold on
# the model's own predicted confidence, independent of which LCF-correction variant is selected (so e.g.
# "Raw EH, pOk < 0.5" shows how the uncorrected calls look specifically where the model would consider
# applying a correction). (key, pill label, mode) where mode is None (no filter) or (direction, threshold):
# ("lt", t) keeps pOk < t, ("ge", t) keeps pOk >= t. The "lt" strata are nested, not disjoint (pOk < 0.2
# is a subset of pOk < 0.3, etc.); the thresholds below 0.5 show how the calls look as the gate tightens.
POK_VARIANTS = (
    ("all", "All", None),
    ("lt020", "pOk < 0.2", ("lt", 0.2)),
    ("lt030", "pOk < 0.3", ("lt", 0.3)),
    ("lt040", "pOk < 0.4", ("lt", 0.4)),
    ("lt050", "pOk < 0.5", ("lt", 0.5)),
    ("ge050", "pOk ≥ 0.5", ("ge", 0.5)),
)


def _gate_mask(lcf, pok, non_spanning, gate):
    """Boolean mask of the alleles a correction-variant ``gate`` applies to: a valid predicted LCF and
    pOk below the gate's threshold (the non-spanning gate also requires the full_nonspanning regime)."""
    g = (pok < gate["pok"]) & (lcf > 0) & ~np.isnan(lcf) & ~np.isnan(pok)
    if gate.get("nonspanning"):
        g = g & non_spanning
    return g


def _truth_order_source(calls, true, codes):
    """Returns ``src`` such that ``calls[src]`` pairs each locus's calls with its truth alleles by size.

    Raw calls and truth alleles are both size-sorted per locus (``codes``, one integer per locus), so
    they pair in row order. A correction can reverse a locus's two calls (10/18 corrected to 10/6), and
    then row order would compare the 6 with the larger truth allele and the 10 with the smaller one,
    counting two errors where the corrected unphased genotype matches both truth alleles.
    ``calls[src]`` puts the smallest call on the smallest truth allele's row, and so on; NaN calls
    (no-calls) sort last. Anything attached to a call (its pOk) must be moved with ``src`` too.
    """
    pos = np.arange(len(calls))
    src = np.empty(len(calls), dtype=np.intp)
    src[np.lexsort((pos, true, codes))] = np.lexsort((pos, calls, codes))
    return src


def _is_hom_ref_by_codes(is_ref, codes):
    """Returns per-row bool: True iff every allele of the row's locus has ``is_ref == True``."""
    return np.bincount(codes, weights=~is_ref)[codes] == 0


def _categorize_paired_calls(calls, true, ref, drr_truth, locus_codes):
    """Returns ``classify``'s category for each call, already paired with its truth allele ``true``.

    A call is a reference call when it rounds to the reference size ``ref``, and a homozygous-reference
    one when every call of its locus (``locus_codes``) is a reference call.
    """
    drr_tool = np.round(calls - ref)
    is_ref = drr_tool == 0
    return classify(np.round(calls - true), np.round(calls), drr_truth, drr_tool, is_ref,
                    _is_hom_ref_by_codes(is_ref, locus_codes))


def _corrected_category(raw_call, corrected_call, gated, ref, true_round, drr_truth, locus_codes):
    """Recomputes the category for the LCF-corrected scenario of one gate.

    The effective call is the corrected call where the gate applies, else the raw call, re-paired with
    the truth alleles by size (``_truth_order_source``). Crucially
    ``is_hom_ref`` is recomputed per-locus from those effective calls -- so an allele whose corrected
    call leaves the reference no longer counts as a reference call (and its locus is no longer
    homozygous-reference), instead of being frozen in the raw "Called Hom Ref" band. Returns
    ``(category, src)``: the category for every row (callers use it for every row the model was
    applied to, since a gated allele's correction can change its ungated partner's
    homozygous-reference status) and the re-pairing source index, which callers apply to anything
    attached to the calls, such as pOk.
    """
    eff = np.where(gated, corrected_call, raw_call)
    src = _truth_order_source(eff, true_round, locus_codes)
    return _categorize_paired_calls(eff[src], true_round, ref, drr_truth, locus_codes), src


def _share_predictions_within_locus(df, scoreable, called, lcf, pok, non_spanning):
    """Copies each scored allele's prediction onto the duplicate genotype copy of the same call.

    ExpansionHunter makes ONE prediction for a homozygous call, but this report keeps both genotype
    copies (its truth join pairs them with the short and long truth alleles). Only the copy carrying
    its own quality metrics is scored above; this hands the other copy that same prediction, so both
    are categorized under the one correction the deployed binary would actually apply.

    Rows are matched within a ``(locus_id, eh)`` group, which is exactly the set of genotype copies of
    one homozygous call.

    Returns:
        The updated ``(lcf, pok, non_spanning)`` arrays.
    """
    unscored = called & ~scoreable & np.isnan(pok)
    if not unscored.any():
        return lcf, pok, non_spanning
    # ANALYSIS_OK[imputation]: a no-call's NaN eh is in the key only of rows that are never a source (no pok)
    # nor a target (``unscored`` requires ``called``).
    key = pd.MultiIndex.from_arrays([df["locus_id"].to_numpy(),
                                     pd.to_numeric(df["eh"], errors="coerce").to_numpy()])
    scored = ~np.isnan(pok)
    source = pd.DataFrame({"lcf": lcf[scored], "pok": pok[scored],
                           "non_spanning": non_spanning[scored]}, index=key[scored])
    source = source[~source.index.duplicated(keep="first")]
    filled = source.reindex(key[unscored])
    have = filled["pok"].notna().to_numpy()
    target = np.where(unscored)[0][have]
    lcf[target] = filled["lcf"].to_numpy()[have]
    pok[target] = filled["pok"].to_numpy()[have]
    non_spanning[target] = filled["non_spanning"].to_numpy()[have].astype(bool)
    return lcf, pok, non_spanning


def _reference_repeats(df):
    """Returns the integer reference repeat count per row.

    Uses ``truth_reference_repeats`` (exact integer ``NumRepeatsInReference`` from the truth TSV)
    where present and finite, falling back to ``floor(num_repeats_in_reference)`` so half-integer
    catalog lengths do not trigger round-to-even drift in ``true - nref`` / ``eh - nref``.
    """
    # ANALYSIS_OK[imputation]: num_repeats_in_reference is null only where EH reported no reference region or
    # motif (eh_json); it stays NaN, so xbin() puts the row in no size bin, and is used only without
    # truth_reference_repeats.
    fallback = np.floor(pd.to_numeric(df["num_repeats_in_reference"], errors="coerce").to_numpy(dtype=float))
    if "truth_reference_repeats" in df.columns:
        # ANALYSIS_OK[imputation]: a missing truth reference count becomes NaN and so takes the fallback below.
        tref = pd.to_numeric(df["truth_reference_repeats"], errors="coerce").to_numpy(dtype=float)
        return np.where(np.isfinite(tref), tref, fallback)
    return fallback


def categorize_parquet(parquet_path, model_path, corrected_cap=None, compiled_model=None):
    """Categorizes the alleles of a per-allele parquet (raw + each LCF-correction variant).

    Rebuilds the str-truth-set "for_comparison" categorization directly from the parquet -- the EH
    calls come from the JSON (already flattened into ``eh`` by ``eh_json``) and the truth from the
    truth-genotypes TSV (already joined into ``true`` / ``truth_reference_repeats`` / ``purity`` by
    ``dataset.build_combo``) -- so no precomputed comparison TSV is needed. This is the single
    categorization path for every report dataset.

    Rows whose ``eh`` is null are the no-call alleles ``eh_json`` emits for loci EH left uncalled:
    ``classify`` scores them "No Call", in the raw and the corrected panels alike (a no-call can't be
    corrected, so it stays a no-call).

    Applies the deployed model inline (row-aligned, so no join) to a seeded sample of whole loci
    holding at most ``corrected_cap`` called alleles (``_loci_cohort``), and returns a frame covering
    those cohort rows with ``category``, one ``category__<key>`` per ``CORRECTION_VARIANTS`` gate,
    ``xbin``, ``motif``, ``locus``, ``purity``, ``pok``, and ``pok__<key>``. Pass ``compiled_model``
    (from ``model.load_compiled``) when categorizing many parquets to avoid reloading the model JSON.
    """
    import pyarrow.parquet as pq
    import model as M
    import features
    import dataset

    if compiled_model is None:
        compiled_model = M.load_compiled(model_path)
    declared = compiled_model["declared"]
    comp = compiled_model["regimes"]

    # Read only columns needed for cohort selection, categorization, and model scoring.
    schema_cols = pq.ParquetFile(parquet_path).schema_arrow.names
    needed = {
        "eh", "true", "num_repeats_in_reference", "truth_reference_repeats",
        "motif_size", "purity", "locus_id", "genotyping_branch",
        "spanning_at_called", "has_own_quality_metrics", "variant_locus",
    } | set(features.ENGINEERED_RAW_INPUTS)
    for branch_feats in declared.values():
        needed.update(branch_feats)
    read_cols = [c for c in schema_cols if c in needed]
    df = dataset.variant_locus_rows(pd.read_parquet(parquet_path, columns=read_cols))
    # ANALYSIS_OK[imputation]: rows with unparseable truth are dropped by the notna() filter below.
    df = df[pd.to_numeric(df["true"], errors="coerce").notna()].reset_index(drop=True)

    eh = pd.to_numeric(df["eh"], errors="coerce").to_numpy(dtype=float)
    locus = df["locus_id"].astype(str).str.replace(r"^chr", "", regex=True).to_numpy()
    # ANALYSIS_OK[imputation]: eh_json always writes a bool here, so a null can only come from a concatenated part
    # lacking the column; such rows are scored on their own rather than dropped.
    scoreable = df["has_own_quality_metrics"].fillna(True).astype(bool).to_numpy()
    # Select whole-locus cohort BEFORE categorization and scoring so discarded loci do no work.
    in_cohort = _loci_cohort(locus, np.isfinite(eh) & scoreable, corrected_cap)
    if not in_cohort.all():
        df = df.iloc[in_cohort].reset_index(drop=True)
        eh = eh[in_cohort]
        locus = locus[in_cohort]
        scoreable = scoreable[in_cohort]

    # ANALYSIS_OK[imputation]: rows with non-numeric truth were dropped above, so this coercion yields no NaN.
    true = pd.to_numeric(df["true"], errors="coerce").to_numpy(dtype=float)
    nref = _reference_repeats(df)
    # ANALYSIS_OK[imputation]: remaining eh/nref/motif/purity NaNs are kept: a null eh (no-call row) -> classify
    # "No Call", a NaN nref -> xbin -1 (no size bin), and accumulate_all_bin_counts leaves NaN-motif rows out of
    # every slice and NaN-purity rows out of the purity-filtered ones (see their docstrings).
    motif = pd.to_numeric(df["motif_size"], errors="coerce").to_numpy(dtype=float)
    purity = pd.to_numeric(df["purity"], errors="coerce").to_numpy(dtype=float)
    locus_codes = pd.factorize(locus)[0]

    drr_truth = np.round(true - nref)
    cat = _categorize_paired_calls(eh, true, nref, drr_truth, locus_codes)

    lcf = np.full(len(df), np.nan)
    pok = np.full(len(df), np.nan)
    # Only called alleles (finite eh) can be LCF-corrected; no-call rows keep lcf/pok NaN, so they stay
    # "No Call" in the corrected panels too (see docstring).
    #
    # ExpansionHunter emits one AlleleQualityMetrics entry -- and therefore ONE prediction -- per
    # allele it scores, and only one for a homozygous call. eh_json still emits both genotype copies
    # (this report's truth join needs them), so scoring the rank-1 copy independently would invent a
    # prediction the deployed binary never makes: on real data the two copies of a hom call get
    # different rounded LCF/pOk for the large majority of pairs, because allele_rank itself is a
    # feature. Score only the rows EH scores, then give each duplicate its twin's prediction, so the
    # corrected panels describe one correction per scored allele exactly as deployment would.
    sel = np.where(np.isfinite(eh) & scoreable)[0]
    sub_df = df.iloc[sel]
    # ANALYSIS_OK[imputation]: NaN spanning_at_called -> 0 is genotyping_regime_of's documented
    # default (features.py), routing such alleles to full_nonspanning.
    sub_regime = features.genotyping_regime_of(
        sub_df["genotyping_branch"].to_numpy(),
        pd.to_numeric(sub_df["spanning_at_called"], errors="coerce").to_numpy())
    for r, (cg, branch, names) in comp.items():
        rmask = sub_regime == r
        if not rmask.any():
            continue
        X, _ = features.build_matrix(sub_df.iloc[rmask], branch, names)
        rows = sel[rmask]
        # Rounded to the 3 decimals ExpansionHunter emits, so the categories describe the deployed
        # binary's output rather than full-precision predictions (model.round_like_emitted).
        lcf_json, proba_json = M.predict_lcf_and_proba_json(cg, X)
        lcf[rows] = M.round_like_emitted(lcf_json)
        pok[rows] = M.round_like_emitted(proba_json[:, features.OK])
    non_spanning = np.zeros(len(df), dtype=bool)
    non_spanning[sel] = (sub_regime == features.GENOTYPING_REGIME_FULL_NONSPANNING)
    lcf, pok, non_spanning = _share_predictions_within_locus(
        df, scoreable, np.isfinite(eh), lcf, pok, non_spanning)
    corrected = np.round(np.where(lcf > 0, eh / np.where(lcf > 0, lcf, np.nan), eh))
    out = {"category": cat.astype(object), "xbin": xbin(drr_truth), "motif": motif, "locus": locus,
           "purity": purity, "pok": pok}
    for key, _, _, gate in CORRECTION_VARIANTS:
        if gate is None:
            continue
        g = _gate_mask(lcf, pok, non_spanning, gate)
        # Every applied row takes the recomputed category, not just the gated ones: correcting one
        # allele can change whether its UNGATED partner's locus is homozygous-reference, so keeping the
        # partner's raw category would leave the two alleles of one locus in contradictory bands.
        c, src = _corrected_category(eh, corrected, g, nref, true, drr_truth, locus_codes)
        out["category__" + key] = c.astype(object)
        # The re-paired calls carry their own pOk, so the pOk strata of this variant follow the calls.
        out["pok__" + key] = pok[src]
    return pd.DataFrame(out)


def _loci_cohort(locus, scoreable_called, cap, seed=20260616):
    """Returns the rows of a seeded sample of whole loci holding at most ``cap`` scoreable called alleles.

    Sampling loci rather than alleles keeps both alleles of a locus together, so a correction that
    makes one allele reference-sized is judged against its partner's corrected call, not its raw one
    (the homozygous-reference category depends on both). Every row of a chosen locus is in the cohort,
    including no-call rows. With no cap, or few enough alleles, every row is in the cohort.
    """
    if not cap or int(scoreable_called.sum()) <= cap:
        return np.ones(len(locus), dtype=bool)
    loci, inverse = np.unique(locus, return_inverse=True)
    per_locus = np.bincount(inverse, weights=scoreable_called.astype(float), minlength=loci.size)
    order = np.random.default_rng(seed).permutation(loci.size)
    chosen = order[np.cumsum(per_locus[order]) <= cap]
    return np.isin(inverse, chosen)


def empty_bin_counts():
    """Returns an empty ``accumulate_all_bin_counts`` accumulator: every slice with zero counts and no loci."""
    nb = len(X_LABELS)
    return {(h, vk, pk, kk): {"counts": {c: np.zeros(nb, int) for c in CATEGORIES},
                              "alleles_per_bin": np.zeros(nb, int), "same": 0, "total": 0, "loci": set()}
            for h in (False, True) for vk, _, _, _ in CORRECTION_VARIANTS
            for pk, _, _ in PURITY_VARIANTS for kk, _, _ in POK_VARIANTS}


def accumulate_all_bin_counts(cat, acc):
    """Folds one categorized frame into ``acc`` across every (homo, correction, purity, pOk) slice.

    ``acc`` is keyed by ``(homopolymer, correction key, purity key, pOk key)`` over
    ``(False/True) x CORRECTION_VARIANTS x PURITY_VARIANTS x POK_VARIANTS``; each value is a dict with
    ``counts`` (category -> array of ``len(X_LABELS)`` ints), ``alleles_per_bin`` (alleles per x-bin),
    ``same`` / ``total`` scalars and ``loci`` (the set of distinct locus ids kept). A slice keeps the
    homopolymer (motif 1) or non-homopolymer alleles, those whose truth purity strictly exceeds the purity
    variant's threshold, and those whose ``pok`` (a corrected variant's own ``pok__<key>`` column, since
    its calls may have been re-paired with the truth alleles) is ``< threshold`` (``"lt"``) or
    ``>= threshold`` (``"ge"``). Rows whose category is None or whose ``xbin`` is -1 (no finite true - ref) are
    dropped. A row with NaN purity or pok (e.g. a no-call) is kept by the slices that do not filter on that value
    (purity "off", pOk "all") and dropped by the ones that do, since it fails every threshold comparison.
    Categories and loci are factorized once and each slice is tallied with a single 2D ``np.bincount``.
    """
    nb = len(X_LABELS)
    nc = len(CATEGORIES)
    same_idx = CATEGORIES.index("Same")
    motif = cat["motif"].to_numpy(dtype=float)
    homo_masks = {False: motif > 1, True: motif == 1}
    # ANALYSIS_OK[imputation]: NaN purity/pok fail comparisons, so only the filtering slices exclude them, per
    # the docstring above.
    purity = pd.to_numeric(cat["purity"], errors="coerce").to_numpy(dtype=float)
    purity_masks = {pk: (None if pmin is None else purity > pmin) for pk, _, pmin in PURITY_VARIANTS}
    xb = cat["xbin"].to_numpy(dtype=np.intp)
    locus_codes, locus_uniques = pd.factorize(cat["locus"], sort=False)
    n_loci = len(locus_uniques)

    variants = [(key, "category" if gate is None else "category__" + key, "pok" if gate is None else "pok__" + key)
                for key, _, _, gate in CORRECTION_VARIANTS]
    for vk, col, pok_col in variants:
        cat_codes = pd.Categorical(cat[col], categories=CATEGORIES).codes
        valid = (cat_codes >= 0) & (xb >= 0)
        # ANALYSIS_OK[imputation]: NaN pok (a no-call or unscored allele) fails both threshold comparisons below,
        # so only the pOk-filtering slices drop it.
        pok_arr = pd.to_numeric(cat[pok_col], errors="coerce").to_numpy(dtype=float)
        pok_masks = {}
        for kk, _, mode in POK_VARIANTS:
            if mode is None:
                pok_masks[kk] = None
            else:
                direction, threshold = mode
                pok_masks[kk] = (pok_arr < threshold) if direction == "lt" else (pok_arr >= threshold)
        for h in (False, True):
            mh = valid & homo_masks[h]
            if not mh.any():
                continue
            for pk, _, _ in PURITY_VARIANTS:
                pm = purity_masks[pk]
                mp = mh if pm is None else (mh & pm)
                if not mp.any():
                    continue
                for kk, _, _ in POK_VARIANTS:
                    km = pok_masks[kk]
                    m = mp if km is None else (mp & km)
                    if not m.any():
                        continue
                    idx = cat_codes[m].astype(np.intp) * nb + xb[m]
                    grid = np.bincount(idx, minlength=nc * nb).reshape(nc, nb)
                    a = acc[(h, vk, pk, kk)]
                    for ci, cname in enumerate(CATEGORIES):
                        a["counts"][cname] += grid[ci]
                    a["alleles_per_bin"] += grid.sum(axis=0)
                    a["same"] += int(grid[same_idx].sum())
                    a["total"] += int(grid.sum())
                    present = np.zeros(n_loci, dtype=bool)
                    present[locus_codes[m]] = True
                    a["loci"].update(locus_uniques[present].tolist())


# Tool display labels (from the str-truth-set script's TITLE_TOOL_LABELS).
TITLE_TOOL_LABELS = {"EHv5-bw2-optimized": "bw2/EHv5 (optimized-streaming)"}


def plot_accuracy_by_size(data, out_png, tool_label, coverage_label, motif_desc, lcf_note=""):
    """Draws the two-panel stacked-bar accuracy plot from one slice of ``gen_datasets``' accumulated
    counts (one motif set, one correction state: ``counts``, ``alleles_per_bin``, ``same``, ``total`` and
    ``total_loci``). Left = stacked counts, right = stacked fractions + per-bin allele counts.
    """
    nb = len(X_LABELS)
    x = np.arange(nb)
    counts = {c: np.asarray(data["counts"][c], dtype=float) for c in CATEGORIES}
    col_tot = np.sum([counts[c] for c in CATEGORIES], axis=0)
    stack_order = list(reversed(CATEGORIES))  # bottom -> top

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(20, 9), gridspec_kw={"wspace": 0.18})
    # Left: stacked counts.
    bottom = np.zeros(nb)
    for c in stack_order:
        ax_l.bar(x, counts[c], 0.9, bottom=bottom, color=CATEGORY_COLORS[c],
                 edgecolor="black", linewidth=0.2)
        bottom += counts[c]
    ax_l.set_ylabel("Number of Alleles", fontsize=12)
    # Right: stacked fractions.
    frac = {c: np.divide(counts[c], col_tot, out=np.zeros(nb), where=col_tot > 0) for c in CATEGORIES}
    bottom = np.zeros(nb)
    for c in stack_order:
        ax_r.bar(x, frac[c], 0.9, bottom=bottom, color=CATEGORY_COLORS[c],
                 edgecolor="black", linewidth=0.2)
        bottom += frac[c]
    ax_r.set_ylabel("Fraction of Alleles", fontsize=12)
    ax_r.set_ylim(0, 1.0)
    ax_r.text(0.0, 1.15, "Alleles Per Bin", transform=ax_r.transAxes, fontsize=10, color="#777777")
    for xi, n in zip(x, data["alleles_per_bin"]):
        if n:
            ax_r.text(xi, 1.018, "{:,}".format(int(n)), ha="center", va="bottom", rotation=45,
                      fontsize=7, color="#777777")
    for ax in (ax_l, ax_r):
        ax.set_xticks(x)
        ax.set_xticklabels(X_LABELS, rotation=90, fontsize=8)
        ax.set_xlabel("True Allele Size Minus Number of Repeats in Reference Genome", fontsize=12)
        ax.set_xlim(-0.6, nb - 0.4)
    # Legend (top -> bottom = CATEGORIES order), placed between the panels' titles.
    handles = [plt.Rectangle((0, 0), 1, 1, fc=CATEGORY_COLORS[c], ec="black", lw=0.2) for c in CATEGORIES]
    ax_r.legend(handles, CATEGORIES, title="%s Call\nvs\nTrue Allele Size" % tool_label,
                fontsize=8, title_fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5),
                frameon=False)
    pct = 100.0 * data["same"] / data["total"] if data["total"] else float("nan")
    # Reserve the top ~28% of the figure for the title so its lines clear the rotated per-bin allele
    # counts above the right panel; the title is split across 3 lines so the long LCF-correction note
    # fits without widening the figure further.
    fig.subplots_adjust(top=0.72)
    fig.suptitle("%s got %s out of %s alleles (%.1f%%) \"Same\": within 1 repeat of truth (wider for long alleles)\n"
                 "and neither a reference call at a non-reference truth nor in the wrong direction, in %s%s\n"
                 "Showing results for %s loci (%s)"
                 % (tool_label, "{:,}".format(data["same"]), "{:,}".format(data["total"]), pct,
                    coverage_label, lcf_note, "{:,}".format(data["total_loci"]), motif_desc),
                 fontsize=13, y=0.995, va="top")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
