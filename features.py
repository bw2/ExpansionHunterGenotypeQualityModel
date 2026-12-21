"""Model feature contract, size-dependent tolerance, genotyping_regime routing, and labels.

Two disjoint feature contracts (the JSON carries ``feature_names`` so the C++
consumer assembles features in the exact same order):

- ``quick`` -- the optimized-streaming ``processLocusFast`` (QuickGenotype) rows.
- ``full``  -- everything else; ``QUICK_FEATURES`` plus ``hq_unamb_total``, the two
  flank-normalized depths, ``inrepeat_total``, and the full-only derived ratios.

The ``ENGINEERED_FEATURES`` (the CI features and derived ratios/lengths) are computed on
the fly from their raw columns in ``_ENGINEERED_DEPS``. ``build_matrix`` returns a float DataFrame with exactly
the branch's feature columns, NaN preserved for ``HistGradientBoosting`` to handle.

The label helpers turn a joined ``(eh, true)`` frame into the training targets:
``t = log(eh) - log(true)`` (the q head's target; ``LCF = exp(t)``) and the
size-tolerance direction code (the direction head's target). What counts as a
"correct" call is not a fixed +/-1 band -- it widens with the true allele size in
bp, because read length limits how precisely a large repeat can be sized.

Pure functions, no module-level mutable state, no randomness.
"""

import numpy as np
import pandas as pd

# Per-branch model feature lists. Identifiers, labels, and leakage columns are excluded.
# ``n_alleles`` / ``n_distinct_alleles`` describe the shape of the genotype the allele came from:
# without them a hemizygous call and the short allele of a diploid call, or a hom call and a het
# call, are indistinguishable to the model even though their error rates at a given pOk are not.
QUICK_FEATURES = [
    "motif_size",
    "num_repeats_in_reference", "ref_size_bp",
    "eh", "eh_minus_ref", "allele_rank",
    "n_alleles", "n_distinct_alleles",
    "ci_width", "ci_asymmetry", "ci_over_eh",
    "spanning_total", "flanking_total",
    "spanning_at_called", "spanning_above_called", "flanking_above_called",
    "support_frac", "flanking_frac",
    "coverage",
    "depth", "hq_unambiguous_reads", "strand_bias_phred",
    "mean_inserted_bases", "mean_deleted_bases",
    "reference_repeat_purity", "read_repeat_purity",
    # Already-present parquet columns + zero-cost algebraic derived features.
    "het_gap", "het_gap_bp",
    "eh_minus_spanning_mode_naive", "spanning_mode_naive_support",
    "called_bp", "eh_minus_ref_bp", "log_eh_over_ref",
    "depth_over_cov", "spanning_over_cov", "flanking_over_cov",
    "hq_over_cov", "hq_over_depth",
    "spanning_below_called", "spanning_above_frac", "flanking_above_frac",
]

# Full branch adds hq_unamb_total (distinct from spanning_total only on full-genotyper loci),
# the two flank-normalized depths, the in-repeat read count, and full-only derived ratios.
FULL_FEATURES = QUICK_FEATURES + [
    "hq_unamb_total",
    "left_flank_norm_depth", "right_flank_norm_depth", "inrepeat_total",
    "flank_norm_depth_diff", "min_flank_norm_depth",
    "inrepeat_over_cov", "inrepeat_frac",
]

# Raw input columns required by each engineered feature (used by raw_columns_needed so models with a
# subset of features never require raw columns they don't actually use).
_ENGINEERED_DEPS = {
    "ci_asymmetry": ("ci_start", "ci_end", "ci_width", "eh"),
    "ci_over_eh": ("ci_width", "eh"),
    "het_gap_bp": ("het_gap", "motif_size"),
    "called_bp": ("eh", "motif_size"),
    "eh_minus_ref_bp": ("eh_minus_ref", "motif_size"),
    "log_eh_over_ref": ("eh", "num_repeats_in_reference"),
    "depth_over_cov": ("depth", "coverage"),
    "spanning_over_cov": ("spanning_total", "coverage"),
    "flanking_over_cov": ("flanking_total", "coverage"),
    "hq_over_cov": ("hq_unambiguous_reads", "coverage"),
    "hq_over_depth": ("hq_unambiguous_reads", "depth"),
    "spanning_below_called": ("spanning_total", "spanning_at_called", "spanning_above_called"),
    "spanning_above_frac": ("spanning_above_called", "spanning_total"),
    "flanking_above_frac": ("flanking_above_called", "flanking_total"),
    "flank_norm_depth_diff": ("left_flank_norm_depth", "right_flank_norm_depth"),
    "min_flank_norm_depth": ("left_flank_norm_depth", "right_flank_norm_depth"),
    "inrepeat_over_cov": ("inrepeat_total", "coverage"),
    "inrepeat_frac": ("inrepeat_total", "spanning_total", "flanking_total"),
}

# Features ``build_matrix`` computes on the fly, so they are never stored in parquets.
ENGINEERED_FEATURES = tuple(_ENGINEERED_DEPS)

# Raw columns the engineered features derive from (must be loaded alongside stored feature columns).
ENGINEERED_RAW_INPUTS = tuple(sorted(set().union(*_ENGINEERED_DEPS.values())))

# Human-readable definition of every model feature (for the report's glossary).
FEATURE_DEFINITIONS = {
    "motif_size": "Repeat-unit length in bp.",
    "num_repeats_in_reference": "Reference allele size in repeat units (ref_size_bp / motif_size).",
    "ref_size_bp": "Reference repeat-region length in bp.",
    "eh": "ExpansionHunter's called allele size (repeat units) -- the label being corrected.",
    "eh_minus_ref": "Called allele size minus num_repeats_in_reference (expansion/contraction vs the reference).",
    "allele_rank": "0-based allele index within the genotype (size-sorted).",
    "n_alleles": "Number of alleles in EH's genotype call (1 = hemizygous, 2 = diploid).",
    "n_distinct_alleles": "Number of distinct called sizes in the genotype (1 = hom, 2 = het).",
    "ci_width": "Width of EH's genotype confidence interval for this allele (repeats).",
    "ci_asymmetry": "Engineered: CI skew around the call, ((ci_end-eh)-(eh-ci_start))/(ci_width+1).",
    "ci_over_eh": "Engineered: relative CI width, ci_width/(eh+1).",
    "spanning_total": "Total spanning reads at the locus.",
    "hq_unamb_total": "Total high-quality unambiguous reads at the locus (full branch only; identical to spanning_total in quick).",
    "flanking_total": "Total flanking reads at the locus.",
    "spanning_at_called": "Spanning reads supporting the called size.",
    "spanning_above_called": "Spanning reads larger than the called size.",
    "flanking_above_called": "Flanking reads larger than the called size.",
    "support_frac": "Fraction of spanning reads at the call (spanning_at_called / spanning_total).",
    "flanking_frac": "Flanking share of the locus reads, flanking_total / (flanking_total + spanning_total); 0 when there are no flanking reads.",
    "coverage": "Per-locus read depth over the locus's two reference flanks (LocusResults.Coverage), from reads whose alignment starts in a flank. Measured outside the repeat, so unlike the per-allele depth it does not move with the called allele size.",
    "depth": "Per-allele read depth (AlleleQualityMetrics).",
    "hq_unambiguous_reads": "Per-allele high-quality unambiguous read count.",
    "strand_bias_phred": "Strand-bias binomial Phred score for this allele.",
    "mean_inserted_bases": "Mean inserted bases within the repeat for this allele.",
    "mean_deleted_bases": "Mean deleted bases within the repeat for this allele.",
    "reference_repeat_purity": "Fraction of the reference repeat region matching a perfect motif tiling (0-1).",
    "read_repeat_purity": "Pooled base-weighted fraction of this allele's in-repeat read bases matching the motif (0-1).",
    "het_gap": "Signed gap in repeat units between this allele and the other called allele (0 for hom, NaN for hemizygous).",
    "het_gap_bp": "Engineered: het_gap * motif_size (bp).",
    "eh_minus_spanning_mode_naive": "Called allele size minus the naive spanning-read mode (NaN without spanning reads).",
    "spanning_mode_naive_support": "Spanning read count at the naive spanning-read mode (0 without spanning reads).",
    "called_bp": "Engineered: called allele length in bp (eh * motif_size).",
    "eh_minus_ref_bp": "Engineered: expansion/contraction vs reference in bp (eh_minus_ref * motif_size).",
    "log_eh_over_ref": "Engineered: log(eh / num_repeats_in_reference).",
    "depth_over_cov": "Engineered: allele depth normalized by locus flank coverage (depth / coverage).",
    "spanning_over_cov": "Engineered: spanning_total normalized by locus flank coverage.",
    "flanking_over_cov": "Engineered: flanking_total normalized by locus flank coverage.",
    "hq_over_cov": "Engineered: hq_unambiguous_reads normalized by locus flank coverage.",
    "hq_over_depth": "Engineered: hq_unambiguous_reads / depth.",
    "spanning_below_called": "Engineered: spanning reads shorter than the called size (max(0, spanning_total - spanning_at_called - spanning_above_called)).",
    "spanning_above_frac": "Engineered: fraction of spanning reads larger than the called size (spanning_above_called / spanning_total).",
    "flanking_above_frac": "Engineered: fraction of flanking reads larger than the called size (flanking_above_called / flanking_total).",
    "left_flank_norm_depth": "Left-flank-normalized depth (full branch only).",
    "right_flank_norm_depth": "Right-flank-normalized depth (full branch only).",
    "inrepeat_total": "Reads lying entirely inside the repeat at the locus, summed over CountsOfInrepeatReads (full branch only).",
    "flank_norm_depth_diff": "Engineered: |left_flank_norm_depth - right_flank_norm_depth| (full branch only).",
    "min_flank_norm_depth": "Engineered: min(left_flank_norm_depth, right_flank_norm_depth) (full branch only).",
    "inrepeat_over_cov": "Engineered: inrepeat_total normalized by locus flank coverage (full branch only).",
    "inrepeat_frac": "Engineered: inrepeat_total / (spanning_total + flanking_total + inrepeat_total) (full branch only).",
}

# Direction class coding -- also the output column order of every probability vector.
OK, TOO_LONG, TOO_SHORT = 0, 1, 2
DIR_CLASS_NAMES = ["OK", "TOO_LONG", "TOO_SHORT"]

# Genotyping branches (feature contracts) and genotyping_regimes (one model-set each).
BRANCH_QUICK = "quick"
BRANCH_FULL = "full"
GENOTYPING_REGIME_QUICK = "quick"
GENOTYPING_REGIME_FULL_SPANNING = "full_spanning"
GENOTYPING_REGIME_FULL_NONSPANNING = "full_nonspanning"
GENOTYPING_REGIMES = (GENOTYPING_REGIME_QUICK, GENOTYPING_REGIME_FULL_SPANNING, GENOTYPING_REGIME_FULL_NONSPANNING)

# Branch (feature contract) each genotyping_regime reads.
GENOTYPING_REGIME_BRANCH = {GENOTYPING_REGIME_QUICK: BRANCH_QUICK, GENOTYPING_REGIME_FULL_SPANNING: BRANCH_FULL,
                 GENOTYPING_REGIME_FULL_NONSPANNING: BRANCH_FULL}

# Motif-size categories (repeat-unit length in bp): the lower edge of each and its label. Used to spread the training
# sample evenly over motif sizes (``dataset.quota_sample`` with ``by_motif_size_category``) and to report errors per
# category (``heldout.run_eval``'s ``by_motif_size_category``).
MOTIF_SIZE_CATEGORY_LOWER_EDGES = (1, 2, 3, 4, 5, 6, 7, 16, 25)
MOTIF_SIZE_CATEGORY_LABELS = ("1", "2", "3", "4", "5", "6", "7-15", "16-24", "25+")


def motif_size_category(motif_size):
    """Returns the index into ``MOTIF_SIZE_CATEGORY_LABELS`` of each motif size (an array of bp, all 1 or more)."""
    return np.digitize(motif_size, MOTIF_SIZE_CATEGORY_LOWER_EDGES) - 1


def _compute_engineered_arrays(df, requested):
    """Computes the requested engineered feature arrays as float64 numpy arrays."""
    out = {}
    if not requested:
        return out

    cache = {}
    def _col(name):
        if name not in cache:
            # ANALYSIS_OK[imputation]: NaN handling for each engineered feature is explicit below.
            cache[name] = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)
        return cache[name]

    with np.errstate(divide="ignore", invalid="ignore"):
        if "ci_asymmetry" in requested:
            eh, ci_s, ci_e, ci_w = _col("eh"), _col("ci_start"), _col("ci_end"), _col("ci_width")
            ci_missing = np.isnan(ci_s) | np.isnan(ci_e) | np.isnan(ci_w) | np.isnan(eh)
            out["ci_asymmetry"] = np.where(ci_missing, 0.0, ((ci_e - eh) - (eh - ci_s)) / (ci_w + 1.0))
        if "ci_over_eh" in requested:
            eh, ci_w = _col("eh"), _col("ci_width")
            out["ci_over_eh"] = np.where(np.isnan(ci_w) | np.isnan(eh), 0.0, ci_w / (eh + 1.0))
        if "het_gap_bp" in requested:
            out["het_gap_bp"] = _col("het_gap") * _col("motif_size")
        if "called_bp" in requested:
            out["called_bp"] = _col("eh") * _col("motif_size")
        if "eh_minus_ref_bp" in requested:
            out["eh_minus_ref_bp"] = _col("eh_minus_ref") * _col("motif_size")
        if "log_eh_over_ref" in requested:
            eh, ref = _col("eh"), _col("num_repeats_in_reference")
            out["log_eh_over_ref"] = np.where((eh > 0) & (ref > 0), np.log(eh / ref), np.nan)
        if any(k in requested for k in ("depth_over_cov", "spanning_over_cov", "flanking_over_cov",
                                        "hq_over_cov", "inrepeat_over_cov")):
            cov = _col("coverage")
            safe_cov = np.where(cov > 0, cov, np.nan)
            if "depth_over_cov" in requested:
                out["depth_over_cov"] = _col("depth") / safe_cov
            if "spanning_over_cov" in requested:
                out["spanning_over_cov"] = _col("spanning_total") / safe_cov
            if "flanking_over_cov" in requested:
                out["flanking_over_cov"] = _col("flanking_total") / safe_cov
            if "hq_over_cov" in requested:
                out["hq_over_cov"] = _col("hq_unambiguous_reads") / safe_cov
            if "inrepeat_over_cov" in requested:
                out["inrepeat_over_cov"] = _col("inrepeat_total") / safe_cov
        if "hq_over_depth" in requested:
            depth = _col("depth")
            out["hq_over_depth"] = np.where(depth > 0, _col("hq_unambiguous_reads") / depth, np.nan)
        if "spanning_below_called" in requested:
            out["spanning_below_called"] = np.maximum(
                0.0, _col("spanning_total") - _col("spanning_at_called") - _col("spanning_above_called"))
        if "spanning_above_frac" in requested:
            st = _col("spanning_total")
            out["spanning_above_frac"] = np.where(st > 0, _col("spanning_above_called") / st, np.nan)
        if "flanking_above_frac" in requested:
            ft = _col("flanking_total")
            out["flanking_above_frac"] = np.where(ft > 0, _col("flanking_above_called") / ft, np.nan)
        if "flank_norm_depth_diff" in requested:
            out["flank_norm_depth_diff"] = np.abs(_col("left_flank_norm_depth") - _col("right_flank_norm_depth"))
        if "min_flank_norm_depth" in requested:
            out["min_flank_norm_depth"] = np.fmin(_col("left_flank_norm_depth"), _col("right_flank_norm_depth"))
        if "inrepeat_frac" in requested:
            irr = _col("inrepeat_total")
            tot = _col("spanning_total") + _col("flanking_total") + irr
            out["inrepeat_frac"] = np.where(np.isnan(irr), np.nan, np.where(tot > 0, irr / tot, 0.0))
    return out


def raw_columns_needed(names):
    """Returns the stored columns needed to build features ``names``, in first-use order.

    Each engineered feature is replaced by its raw inputs from ``_ENGINEERED_DEPS``.
    """
    return list(dict.fromkeys(
        dep for c in names for dep in (_ENGINEERED_DEPS[c] if c in _ENGINEERED_DEPS else (c,))))


def missing_feature_columns(parquet_paths, names=None):
    """Returns ``{path: [missing feature column, ...]}`` for parquets that cannot supply ``names``.

    A parquet built before a feature was added to the lists above lacks that column. Concatenating
    such a part with an up-to-date one fills the column with NaN instead of failing, and applying the
    model to it fails deep inside ``build_matrix``, so both the training-pool assembly
    (``dataset.assemble_branch``) and the eval path (``gen_datasets.generate``) screen for it first.
    Engineered columns are never stored -- ``build_matrix`` rebuilds them -- so each requested one is
    replaced by the raw columns it derives from. Only paths with at least one missing column are
    returned.

    ``names`` defaults to ``FULL_FEATURES`` (the current contract); pass a MODEL's declared feature
    list to ask instead whether the parquets can supply what that particular model needs.
    """
    import pyarrow.parquet as pq  # local: only the parquet-facing callers need this dependency

    required = set(raw_columns_needed(FULL_FEATURES if names is None else names))
    out = {}
    for path in parquet_paths:
        missing = sorted(required - set(pq.ParquetFile(path).schema.names))
        if missing:
            out[path] = missing
    return out


def feature_names(branch):
    """Returns the ordered feature list for ``branch`` (``"full"`` or ``"quick"``)."""
    if branch not in (BRANCH_FULL, BRANCH_QUICK):
        raise ValueError("branch must be 'full' or 'quick'; got %r" % branch)
    return list(FULL_FEATURES if branch == BRANCH_FULL else QUICK_FEATURES)


def build_matrix(df, branch, names=None):
    """Builds the float feature matrix for one branch.

    Computes any requested engineered columns directly into a single contiguous float64 buffer
    (without copying the full input frame), selects ``names`` in order, and preserves NaN for the
    gradient booster to handle natively.

    Args:
        df: Rows to build from.
        branch: ``"full"`` or ``"quick"`` -- selects the default feature list.
        names: Optional explicit feature list, overriding the branch's. Pass a MODEL's declared
            ``feature_names`` when applying a model that was exported under a different contract: its
            compiled trees index the matrix positionally, so the matrix must carry that model's own
            list in that model's own order, not this checkout's.

    Returns:
        ``(X, names)`` where ``X`` is a float DataFrame whose columns are exactly ``names``.
    """
    names = feature_names(branch) if names is None else list(names)
    eng_set = set(ENGINEERED_FEATURES)
    want_eng = {c for c in names if c in eng_set}

    missing = [c for c in raw_columns_needed(names) if c not in df.columns]
    assert not missing, "missing feature columns for %s branch: %s" % (branch, missing)

    # Guard against a reinstated float32 downcast upstream. Upcasting such a column to float64
    # would hide the damage, but the values would already be quantized, and the tree thresholds
    # fitted on them would then sit ~1 float32 ULP away from what the C++ scorer feeds the model at
    # inference time (it hands over full doubles). That mismatch is silent and routes alleles to
    # the wrong child. Keep every feature column float64 end to end.
    narrowed = [c for c in names if c not in eng_set and df[c].dtype == np.float32]
    assert not narrowed, (
        "feature columns were downcast to float32 before build_matrix: %s. The C++ scorer feeds the "
        "model full float64 values, so training must not quantize them." % narrowed)

    n = len(df)
    buf = np.empty((n, len(names)), dtype=np.float64)
    engineered = _compute_engineered_arrays(df, want_eng)

    for j, c in enumerate(names):
        if c in engineered:
            buf[:, j] = engineered[c]
        else:
            buf[:, j] = df[c].to_numpy(dtype=np.float64, na_value=np.nan)
    return pd.DataFrame(buf, columns=names, index=df.index, copy=False), names


# --- size-dependent tolerance + genotyping_regime + labels ---------------------------

def tol_repeats(bp):
    """Returns the per-allele OK tolerance (in repeats) for true allele sizes ``bp``.

    Tiers keyed on true allele size in bp (``motif_size * round(true)``):
    ``<50 -> 0`` (exact), ``[50,120] -> 1``, ``(120,270) -> 2``, ``[270,600) -> 4``,
    ``>=600 -> 8``.
    """
    bp = np.asarray(bp, dtype=float)
    tol = np.full(bp.shape, 8, dtype=int)   # >= 600
    tol = np.where(bp < 600, 4, tol)        # [270, 600)
    tol = np.where(bp < 270, 2, tol)        # (120, 270)
    tol = np.where(bp <= 120, 1, tol)       # [50, 120]
    tol = np.where(bp < 50, 0, tol)         # < 50
    return tol


def direction_codes(eh, true, tol):
    """Returns ``{OK=0, TOO_LONG=1, TOO_SHORT=2}`` per allele.

    ``dr = round(eh) - round(true)``; OK if ``|dr| <= tol``, TOO_LONG if ``dr > tol``,
    TOO_SHORT if ``dr < -tol``.
    """
    dr = np.round(np.asarray(eh, dtype=float)) - np.round(np.asarray(true, dtype=float))
    tol = np.asarray(tol, dtype=float)
    return np.where(dr > tol, TOO_LONG, np.where(dr < -tol, TOO_SHORT, OK)).astype(int)


def direction_codes_against_truth(eh, true, motif_size):
    """Returns ``direction_codes`` of calls ``eh`` against truth alleles ``true`` (in repeats) of motif size
    ``motif_size``, with the tolerance of each truth allele's size in bp (``tol_repeats(motif_size * round(true))``).

    The rule that decides whether a call is right, shared by the training labels (``add_labels``) and every other
    judge of a call against a truth allele.
    """
    true = np.asarray(true, dtype=float)
    return direction_codes(eh, true, tol_repeats(np.asarray(motif_size, dtype=float) * np.round(true)))


def genotyping_regime_of(genotyping_branch, spanning_at_called):
    """Maps each allele to its genotyping_regime.

    ``quick`` branch -> ``quick``. Full-branch rows split on spanning support at the
    called size: ``>= 1`` -> ``full_spanning`` else ``full_nonspanning`` (NaN -> 0).
    """
    branch = np.asarray(genotyping_branch, dtype=object)
    # ANALYSIS_OK[imputation]: NaN -> 0 is documented above (routes to full_nonspanning).
    span = np.nan_to_num(np.asarray(spanning_at_called, dtype=float), nan=0.0)
    out = np.where(span >= 1, GENOTYPING_REGIME_FULL_SPANNING, GENOTYPING_REGIME_FULL_NONSPANNING).astype(object)
    out[branch == BRANCH_QUICK] = GENOTYPING_REGIME_QUICK
    return out


def add_labels(df):
    """Adds the q/direction targets and routing columns to a joined frame in place.

    Expects numeric-coercible ``eh``, ``true``, ``motif_size``, ``genotyping_branch``
    and ``spanning_at_called``. Adds ``t``, ``allele_bp``, ``tol_repeats``,
    ``dir_code``, ``direction`` and ``genotyping_regime``. Returns the same ``df``.
    """
    # ANALYSIS_OK[imputation]: this function's only caller (dataset.label_and_filter) already drops
    # NaN/nonpositive eh/true/motif before calling it; this re-parse is defensive for other callers.
    eh = pd.to_numeric(df["eh"], errors="coerce").to_numpy(dtype=float)
    true = pd.to_numeric(df["true"], errors="coerce").to_numpy(dtype=float)
    motif = pd.to_numeric(df["motif_size"], errors="coerce").to_numpy(dtype=float)
    df["t"] = np.log(eh) - np.log(true)
    df["allele_bp"] = (motif * np.round(true)).astype("float32")
    df["tol_repeats"] = tol_repeats(df["allele_bp"].to_numpy()).astype("int16")
    df["dir_code"] = direction_codes_against_truth(eh, true, motif)
    df["direction"] = pd.Series(df["dir_code"], index=df.index).map(
        dict(enumerate(DIR_CLASS_NAMES)))
    # ANALYSIS_OK[imputation]: NaN -> 0 is genotyping_regime_of's documented default.
    df["genotyping_regime"] = genotyping_regime_of(
        df["genotyping_branch"].to_numpy(),
        pd.to_numeric(df["spanning_at_called"], errors="coerce").to_numpy())
    return df
