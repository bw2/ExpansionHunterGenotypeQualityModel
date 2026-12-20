"""Splice an older ExpansionHunter run's homopolymer fast-path comparisons into a newer run's, approximating without
re-genotyping the comparisons that ExpansionHunter-bw2 5656d6a would give.

ExpansionHunter-bw2 85bd281 added an in-repeat read hand-off to the optimized-streaming fast path: a fast-path locus
goes to the full genotyper when enough reads look like the repeat. At C and G homopolymers, poly-G artifact reads from
two-color sequencers trip it, and the full genotyper then calls false alleles of 200-300 repeats where the fast path's
call was right. 5656d6a exempts homopolymers from the hand-off, which restores, for homopolymers, the routing of runs
made before 85bd281.

So, per sample, at every homopolymer locus (catalog motif of 1 base) that the older run (before 85bd281, e.g. b1fbc23)
genotyped on the fast path and the newer run (e.g. e90307c, with the hand-off) did not, every comparison array takes
the older run's value. Every other locus keeps the newer run's values. The same rule picks the loci that
../build_per_source_parquets_with_homopolymer_handoff_fix.py replaces in the training tables.

This reproduces only 5656d6a's homopolymer routing change on the two runs. What it does not reproduce, compared with
re-genotyping with ExpansionHunter-bw2 5656d6a or a later build:
  - commits after the newer run's build that change calls, e.g. f3d540f, which precedes 5656d6a (at loci that reach
    --max-depth, read pairs without a duplicate or QC-fail flag are kept first);
  - at spliced loci, pOk, pTooShort and pTooLong come from the genotype-quality model built into the older run.

Both runs must have been compared against the same truth and catalog (compare_eh_to_truth.py), so that their arrays
line up by catalog row. Each sample gets <sample>.comparison.npz in the output folder, plus
<sample>.homopolymer_splice_summary.json with the counts below.

Usage:
    python3 splice_older_run_homopolymer_fast_path_comparisons.py \\
        --catalog-bed-path gs://tandem-repeat-catalog/v2.1/TRExplorer.repeat_catalog_v2.1.hg38.1_to_1000bp_motifs.bed.gz \\
        --older-comparison-dir gs://.../comparisons_v2.1_with_censat_filter_and_boundary_indel_no_calls \\
        --newer-comparison-dir gs://.../comparisons_v2.1_eh_e90307c_with_censat_filter_and_boundary_indel_no_calls \\
        --output-dir gs://.../comparisons_v2.1_eh_e90307c_with_homopolymer_handoff_fix_with_censat_filter_and_boundary_indel_no_calls
"""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

SAMPLE_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "short_read_samples_with_truth_data.tsv")


def read_catalog_homopolymer_mask(catalog_bed_path):
    """Return a boolean array, one entry per catalog row in file order: is the row's motif a single base?

    compare_eh_to_truth.py aligns its arrays to the catalog's rows in file order, so this lines up with them.

    Args:
        catalog_bed_path (str): local path of the catalog BED (gzipped or not), motif in column 4

    Returns:
        numpy.ndarray: dtype bool
    """
    opener = gzip.open if catalog_bed_path.endswith(".gz") else open
    motif_lengths = []
    with opener(catalog_bed_path, "rt") as f:
        for line in f:
            if line.startswith("#") or line.startswith("track") or not line.strip():
                continue
            motif_lengths.append(len(line.split("\t", 4)[3]))
    return np.array(motif_lengths) == 1


def splice_comparison_arrays(older_arrays, newer_arrays, is_homopolymer):
    """Return the newer run's arrays with the older run's values at the homopolymer loci the hand-off moved.

    A locus takes the older values when it is a homopolymer, the older run genotyped it on the fast path
    (is_quick == 1), and the newer run did not (is_quick == 0, whether it went to the full genotyper or was left
    uncalled).

    Args:
        older_arrays (dict): array name -> numpy array, from the run made before the hand-off
        newer_arrays (dict): array name -> numpy array, from the run with the hand-off
        is_homopolymer (numpy.ndarray): bool, one entry per catalog row

    Returns:
        tuple: (dict of spliced arrays, dict of counts)

    Raises:
        ValueError: if the two runs' arrays differ in names, lengths or types, or don't match the catalog
    """
    if set(older_arrays) != set(newer_arrays):
        raise ValueError("the runs' comparison files hold different arrays: %s" % sorted(
            set(older_arrays) ^ set(newer_arrays)))
    for name, newer in newer_arrays.items():
        older = older_arrays[name]
        if older.shape != newer.shape or older.dtype != newer.dtype or newer.shape != is_homopolymer.shape:
            raise ValueError("array %s: older %s %s, newer %s %s, catalog %s rows" % (
                name, older.dtype, older.shape, newer.dtype, newer.shape, len(is_homopolymer)))

    older_quick = older_arrays["is_quick"] == 1
    newer_quick = newer_arrays["is_quick"] == 1
    take_older = is_homopolymer & older_quick & ~newer_quick
    spliced = {name: np.where(take_older, older_arrays[name], newer) for name, newer in newer_arrays.items()}

    counts = {
        "catalog_loci": int(len(is_homopolymer)),
        "homopolymer_loci": int(is_homopolymer.sum()),
        "homopolymer_loci_on_fast_path_in_both_runs": int((is_homopolymer & older_quick & newer_quick).sum()),
        "homopolymer_loci_taken_from_older_run": int(take_older.sum()),
        "of_those_called_in_newer_run": int((take_older & (newer_arrays["has_call"] == 1)).sum()),
        "of_those_compared_with_truth_in_older_run": int((take_older & (older_arrays["has_truth"] == 1)).sum()),
        # Not expected: the hand-off only moves loci off the fast path. Such loci keep the newer run's values.
        "homopolymer_loci_on_fast_path_only_in_newer_run": int((is_homopolymer & ~older_quick & newer_quick).sum()),
        # The older run left these uncalled, so its routing is unknown. They keep the newer run's values.
        "homopolymer_loci_uncalled_in_older_run_and_on_full_genotyper_in_newer_run": int(
            (is_homopolymer & (older_arrays["has_call"] == 0) & (newer_arrays["has_call"] == 1) & ~newer_quick).sum()),
    }
    return spliced, counts


def gcloud_copy(source, destination):
    """Copy one file with gcloud storage cp, raising on failure."""
    subprocess.run(["gcloud", "storage", "cp", "-q", source, destination], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog-bed-path", required=True, help="the catalog both runs were compared on")
    parser.add_argument("--older-comparison-dir", required=True, help="comparisons of the run made before 85bd281")
    parser.add_argument("--newer-comparison-dir", required=True, help="comparisons of the run with the hand-off")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-table-path", default=SAMPLE_TABLE_PATH,
                        help="the table of the samples to splice, named by its sample_label column, or by sample_id in "
                             "a table without one (default: short_read_samples_with_truth_data.tsv, which is kept out "
                             "of the repository; see run_expansion_hunter_on_selected_samples.py for its columns)")
    parser.add_argument("-s", "--sample-label", action="append", help="splice only this sample (repeatable)")
    args = parser.parse_args()

    sample_table = pd.read_table(args.sample_table_path)
    labels = list(sample_table["sample_label"] if "sample_label" in sample_table.columns else sample_table["sample_id"])
    if args.sample_label:
        missing = sorted(set(args.sample_label) - set(labels))
        if missing:
            parser.error("sample label(s) not in %s: %s" % (args.sample_table_path, ", ".join(missing)))
        labels = [label for label in labels if label in args.sample_label]

    work_dir = tempfile.mkdtemp(prefix="homopolymer_splice_")
    try:
        local_catalog = os.path.join(work_dir, os.path.basename(args.catalog_bed_path))
        if args.catalog_bed_path.startswith("gs://"):
            gcloud_copy(args.catalog_bed_path, local_catalog)
        else:
            shutil.copy(args.catalog_bed_path, local_catalog)
        is_homopolymer = read_catalog_homopolymer_mask(local_catalog)
        print("%d catalog rows, %d homopolymer" % (len(is_homopolymer), is_homopolymer.sum()), flush=True)

        totals = {}
        for label in labels:
            name = "%s.comparison.npz" % label
            older_path, newer_path = os.path.join(work_dir, "older." + name), os.path.join(work_dir, "newer." + name)
            gcloud_copy("%s/%s/%s" % (args.older_comparison_dir, label, name), older_path)
            gcloud_copy("%s/%s/%s" % (args.newer_comparison_dir, label, name), newer_path)
            with np.load(older_path) as older, np.load(newer_path) as newer:
                spliced, counts = splice_comparison_arrays(
                    {key: older[key] for key in older.files}, {key: newer[key] for key in newer.files}, is_homopolymer)
            spliced_path = os.path.join(work_dir, name)
            np.savez_compressed(spliced_path, **spliced)
            summary_path = os.path.join(work_dir, "%s.homopolymer_splice_summary.json" % label)
            with open(summary_path, "w") as f:
                json.dump(dict(counts, sample_label=label, older_comparison=args.older_comparison_dir,
                               newer_comparison=args.newer_comparison_dir), f, indent=1, sort_keys=True)
            gcloud_copy(spliced_path, "%s/%s/%s" % (args.output_dir, label, name))
            gcloud_copy(summary_path, "%s/%s/%s" % (args.output_dir, label, os.path.basename(summary_path)))
            for path in (older_path, newer_path, spliced_path, summary_path):
                os.remove(path)
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
            print("%s: took %d homopolymer loci from the older run (%d of them compared with truth); "
                  "%d on the fast path only in the newer run" % (
                      label, counts["homopolymer_loci_taken_from_older_run"],
                      counts["of_those_compared_with_truth_in_older_run"],
                      counts["homopolymer_loci_on_fast_path_only_in_newer_run"]), flush=True)
        print("totals over %d samples: %s" % (len(labels), json.dumps(totals, sort_keys=True)))
    finally:
        shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()
