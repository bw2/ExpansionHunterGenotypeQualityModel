import gzip
import os
import tempfile
import unittest

import numpy as np

from compare_eh_to_truth import catalog_row_numbers
from splice_older_run_homopolymer_fast_path_comparisons import (
    read_catalog_homopolymer_mask, splice_comparison_arrays)


def _arrays(is_quick, has_call, has_truth, eh_long_allele):
    return {
        "is_quick": np.array(is_quick, dtype=np.uint8),
        "has_call": np.array(has_call, dtype=np.uint8),
        "has_truth": np.array(has_truth, dtype=np.uint8),
        "eh_long_allele": np.array(eh_long_allele, dtype=np.float32),
    }


class SpliceComparisonArraysTests(unittest.TestCase):

    def test_takes_older_values_only_at_homopolymers_moved_off_the_fast_path(self):
        # loci: 0 homopolymer moved fast -> full; 1 homopolymer on the fast path in both; 2 non-homopolymer moved
        # fast -> full (keeps the hand-off); 3 homopolymer moved fast -> uncalled; 4 homopolymer full in both
        is_homopolymer = np.array([True, True, False, True, True])
        older = _arrays([1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [10, 12, 5, 8, 20])
        newer = _arrays([0, 1, 0, 0, 0], [1, 1, 1, 0, 1], [1, 1, 1, 0, 1], [250, 12, 7, np.nan, 21])
        spliced, counts = splice_comparison_arrays(older, newer, is_homopolymer)
        np.testing.assert_array_equal(spliced["eh_long_allele"], np.array([10, 12, 7, 8, 21], dtype=np.float32))
        np.testing.assert_array_equal(spliced["is_quick"], np.array([1, 1, 0, 1, 0], dtype=np.uint8))
        np.testing.assert_array_equal(spliced["has_call"], np.array([1, 1, 1, 1, 1], dtype=np.uint8))
        self.assertEqual(spliced["eh_long_allele"].dtype, np.float32)
        self.assertEqual(counts["homopolymer_loci"], 4)
        self.assertEqual(counts["homopolymer_loci_taken_from_older_run"], 2)
        self.assertEqual(counts["of_those_called_in_newer_run"], 1)
        self.assertEqual(counts["of_those_compared_with_truth_in_older_run"], 2)
        self.assertEqual(counts["homopolymer_loci_on_fast_path_in_both_runs"], 1)
        self.assertEqual(counts["homopolymer_loci_on_fast_path_only_in_newer_run"], 0)

    def test_counts_but_keeps_newer_values_where_routing_is_unexpected_or_unknown(self):
        # 0: on the fast path only in the newer run; 1: uncalled in the older run, full genotyper in the newer run
        is_homopolymer = np.array([True, True])
        older = _arrays([0, 0], [1, 0], [1, 0], [5, np.nan])
        newer = _arrays([1, 0], [1, 1], [1, 1], [6, 9])
        spliced, counts = splice_comparison_arrays(older, newer, is_homopolymer)
        np.testing.assert_array_equal(spliced["eh_long_allele"], newer["eh_long_allele"])
        self.assertEqual(counts["homopolymer_loci_on_fast_path_only_in_newer_run"], 1)
        self.assertEqual(counts["homopolymer_loci_uncalled_in_older_run_and_on_full_genotyper_in_newer_run"], 1)
        self.assertEqual(counts["homopolymer_loci_taken_from_older_run"], 0)

    def test_rejects_runs_whose_arrays_dont_line_up(self):
        is_homopolymer = np.array([True, False])
        older = _arrays([1, 1], [1, 1], [1, 1], [1, 2])
        with self.assertRaises(ValueError):
            splice_comparison_arrays(older, _arrays([1], [1], [1], [1]), is_homopolymer)
        newer = dict(_arrays([1, 1], [1, 1], [1, 1], [1, 2]), extra=np.zeros(2))
        with self.assertRaises(ValueError):
            splice_comparison_arrays(older, newer, is_homopolymer)
        with self.assertRaises(ValueError):
            splice_comparison_arrays(older, _arrays([1, 1], [1, 1], [1, 1], [1, 2]), np.array([True]))


class ReadCatalogHomopolymerMaskTests(unittest.TestCase):

    def test_marks_single_base_motifs_in_file_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "catalog.bed.gz")
            with gzip.open(path, "wt") as f:
                f.write("chr1\t100\t110\tA\t.\nchr1\t200\t212\tCAG\t.\nchr2\t5\t15\tT\t.\n")
            np.testing.assert_array_equal(read_catalog_homopolymer_mask(path), np.array([True, False, True]))

    def test_numbers_every_line_as_compare_eh_to_truth_does(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "catalog.bed")
            with open(path, "wt") as f:
                f.write("#chrom\tstart\tend\tmotif\nchr1\t100\t110\tA\t.\n")
            np.testing.assert_array_equal(read_catalog_homopolymer_mask(path), np.array([False, True]))
            self.assertEqual(catalog_row_numbers(path)["1-100-110-A"], 1)


if __name__ == "__main__":
    unittest.main()
