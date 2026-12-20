import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from simulated_expansions import compare_simulated_and_real_expansions as compare


def allele_row(locus_id, allele_rank, eh, true, has_own_quality_metrics):
    return {"locus_id": locus_id, "allele_rank": allele_rank, "eh": eh, "true": true, "motif_size": 3,
            "is_negative_locus": False, "has_own_quality_metrics": has_own_quality_metrics,
            "genotyping_branch": "full", "spanning_at_called": 0.0}


class SimulatedAllelesTest(unittest.TestCase):
    def simulated_alleles(self, rows, manifest_rows, table_label="P_spiked_0"):
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame(rows).to_parquet(os.path.join(tmp, "%s.parquet" % table_label))
            manifest_tsv = os.path.join(tmp, "manifest.tsv")
            pd.DataFrame(manifest_rows).assign(label="P_spiked_0").to_csv(manifest_tsv, sep="\t", index=False)
            return compare.simulated_alleles(tmp, manifest_tsv)

    def test_a_seeking_mode_parquet_takes_its_samples_manifest_rows(self):
        rows = [allele_row("1-100-112-CCG", 0, 4, 4, True), allele_row("1-100-112-CCG", 1, 14, 16, True)]
        manifest = [{"locus_id": "1-100-112-CCG", "copies": 16, "shorter_simulated_allele_copies": np.nan,
                     "gene": "CARRIER"}]
        # P_spiked_1000000: the seeking-mode parquet of P_spiked_0 (analysis_modes.table_label)
        simulated, _ = self.simulated_alleles(rows, manifest, table_label="P_spiked_1000000")
        self.assertEqual(list(zip(simulated["label"], simulated["gene"], simulated["true"])),
                         [("P_spiked_1000000", "CARRIER", 16)])

    def test_refuses_a_parquet_of_a_sample_the_manifest_does_not_list(self):
        manifest = [{"locus_id": "1-100-112-CCG", "copies": 16, "gene": "CARRIER"}]
        with self.assertRaisesRegex(ValueError, "1 parquets of .* are of samples .* doesn't list, such as Q_spiked_0"):
            self.simulated_alleles([allele_row("1-100-112-CCG", 0, 4, 4, True)], manifest, table_label="Q_spiked_0")

    def test_homozygous_calls_get_the_truth_training_labels_them_with(self):
        rows = [allele_row("1-100-112-CCG", 0, 4, 4, True), allele_row("1-100-112-CCG", 1, 4, 16, False),
                allele_row("2-100-112-CCG", 0, 18, 18, True), allele_row("2-100-112-CCG", 1, 18, 25, False)]
        manifest = [{"locus_id": "1-100-112-CCG", "copies": 16, "shorter_simulated_allele_copies": np.nan,
                     "gene": "CARRIER"},
                    {"locus_id": "2-100-112-CCG", "copies": 25, "shorter_simulated_allele_copies": 18,
                     "gene": "PATIENT"}]
        simulated, n_nonpositive_calls = self.simulated_alleles(rows, manifest)
        self.assertEqual(dict(zip(simulated["gene"], simulated["true"])), {"CARRIER": 16, "PATIENT": 25})
        self.assertEqual(n_nonpositive_calls, 0)

    def test_calls_of_no_repeats_are_left_out_and_counted(self):
        rows = [allele_row("1-100-112-CCG", 0, 10, 10, True), allele_row("1-100-112-CCG", 1, 0, 500, True),
                allele_row("2-100-112-CCG", 0, 10, 10, True), allele_row("2-100-112-CCG", 1, 40, 50, True)]
        manifest = [{"locus_id": "1-100-112-CCG", "copies": 500, "shorter_simulated_allele_copies": np.nan,
                     "gene": "ZERO"},
                    {"locus_id": "2-100-112-CCG", "copies": 50, "shorter_simulated_allele_copies": np.nan,
                     "gene": "CALLED"}]
        simulated, n_nonpositive_calls = self.simulated_alleles(rows, manifest)
        self.assertEqual(list(simulated["gene"]), ["CALLED"])
        self.assertEqual(n_nonpositive_calls, 1)


class BinSummaryTest(unittest.TestCase):
    def test_unscored_rows_are_left_out_of_the_median_and_shares(self):
        group = pd.DataFrame({"pOk": [0.2, 0.8, np.nan], "pTooLong": [0.1, 0.1, np.nan],
                              "pTooShort": [0.7, 0.1, np.nan]})
        summary = compare.bin_summary(group)
        self.assertEqual((summary["n"], summary["n scored"]), (3, 2))
        self.assertAlmostEqual(summary["median pOk"], 0.5)
        self.assertEqual((summary["pTooLong >= 0.5"], summary["pTooShort >= 0.5"]), (0.0, 0.5))

    def test_shares_are_missing_when_no_row_is_scored(self):
        summary = compare.bin_summary(pd.DataFrame({"pOk": [np.nan], "pTooLong": [np.nan], "pTooShort": [np.nan]}))
        self.assertEqual(summary["n scored"], 0)
        self.assertTrue(np.isnan(summary["pTooShort >= 0.5"]) and np.isnan(summary["median pOk"]))


if __name__ == "__main__":
    unittest.main()
