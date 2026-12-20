"""The ExpansionHunter analysis modes the spiked samples are genotyped in, and the names of their per-source parquets
in each (``table_label``), for ``spike_in_expansions.py``, which writes those parquets, and the scripts that read them.
Only the standard library is imported, so reading the parquets needs none of the simulation's dependencies."""

# The training runs' analysis mode; --analysis-mode seeking genotypes the spiked samples with the full genotyper at
# every locus, as seeking-mode runs do, giving full_genotyper rows at the short expansions the fast path calls.
TRAINING_ANALYSIS_MODE = "optimized-streaming"
ANALYSIS_MODES = (TRAINING_ANALYSIS_MODE, "seeking")
# Added to a spiked sample's number to name the per-source parquet of its genotyping in another analysis mode than the
# training runs' (tables --analysis-mode), so both parquets of one sample can be trained on side by side.
OTHER_ANALYSIS_MODE_TABLE_NUMBER_OFFSET = 1000000


def table_label(label, analysis_mode):
    """The sample name of a spiked sample's per-source parquet in ``analysis_mode`` (its number plus
    ``OTHER_ANALYSIS_MODE_TABLE_NUMBER_OFFSET`` outside the training runs' mode)."""
    if analysis_mode == TRAINING_ANALYSIS_MODE:
        return label
    person, k = label.rsplit("_spiked_", 1)
    return "%s_spiked_%d" % (person, int(k) + OTHER_ANALYSIS_MODE_TABLE_NUMBER_OFFSET)


def table_labels(label):
    """The sample names of a spiked sample's per-source parquets in every analysis mode (``table_label``), so a
    parquet of any mode finds the sample's manifest rows."""
    return [table_label(label, analysis_mode) for analysis_mode in ANALYSIS_MODES]
