import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import features
import tune_regime_settings as tune


def _rows(**columns):
    n = len(next(iter(columns.values())))
    base = {"is_spiked": [False] * n, "correctly_called_simulated_expansions": [0] * n, "representative": [True] * n,
            "variant_locus": [True] * n, "motif_size": [3] * n, "dir_code": [features.OK] * n, "true": [10.0] * n,
            "p_ok": [0.9] * n, "p_too_long": [0.05] * n, "gated": [10.0] * n}
    base.update(columns)
    return pd.DataFrame(base)


def _calls(individual_locus_true, **columns):
    """Rows of ``(individual, locus_id, true)`` tuples: heterozygous calls of their own truth allele, at loci of 3 bp
    motifs and 20 reference repeats, unless ``columns`` say otherwise."""
    df = pd.DataFrame(individual_locus_true, columns=["individual", "locus_id", "true"])
    return df.assign(eh=df["true"], dir_code=features.OK, motif_size=3, n_alleles=2, n_distinct_alleles=2,
                     truth_reference_repeats=20.0).assign(**columns)


class PooledMetricsTest(unittest.TestCase):
    def test_each_metric_counts_its_own_rows(self):
        rows = _rows(  # the sixth row: a matched control's (or a carrier's own) allele above the reference
            is_spiked=[True, True, False, False, False, True, True],
            correctly_called_simulated_expansions=[1, 1, 0, 0, 0, 0, 2],  # the last: a patient's homozygous call
            variant_locus=[True, True, True, True, False, True, True],
            motif_size=[3, 3, 3, 1, 3, 3, 3],
            true=[20.0, 20.0, 12.0, 12.0, 10.0, 20.0, 20.0],
            p_too_long=[0.7, 0.1, 0.0, 0.0, 0.0, 0.9, 0.8],
            p_ok=[0.2, 0.9, 0.9, 0.9, 0.3, 0.05, 0.1],
            gated=[20.0, 20.0, 11.0, 15.0, 10.0, 20.0, 20.0])
        m = tune.pooled_metrics(rows)
        self.assertEqual((m["E"], m["n_E"]), (0.75, 4))      # three of the four correct simulated expansions doubted
        self.assertEqual((m["M_nh"], m["M_h"]), (1.0, 3.0))  # real variant rows only
        self.assertEqual(m["F"], 1.0)                        # the real hom-ref correct call is flagged


class CorrectlyCalledSimulatedExpansionsTest(unittest.TestCase):
    MANIFEST_COLUMNS = ["label", "person", "locus_id", "simulated_alleles", "copies", "shorter_simulated_allele_copies",
                        "person_allele_repeats"]

    def _correctly_called_simulated_expansions(self, rows):
        with tempfile.TemporaryDirectory() as d:
            spiked = os.path.join(d, "spiked_manifest.tsv")
            pd.DataFrame([["P_spiked_1", "P", "FMR1", 1, 50, None, 29],      # a carrier: simulated 50, own 29
                          ["P_spiked_2", "P", "FMR1", 2, 60, 40, 29],      # a patient: simulated 60 and 40
                          ["P_spiked_1", "P", "PRNP", 1, 5, None, 4],      # a carrier: simulated 5, own 4
                          ["P_spiked_2", "P", "EIF4A3", 2, 7, 7, 6]],      # a patient: simulated 7 and 7
                         columns=self.MANIFEST_COLUMNS).to_csv(spiked, sep="\t", index=False)
            # The lower-coverage manifest: a copy of the carrier and its matched control, which has no simulated allele
            lower_coverage = os.path.join(d, "lower_coverage_manifest.tsv")
            pd.DataFrame([["P_spiked_100001", "P", "FMR1", 1, 50, None, 29],
                          ["P_spiked_200001", "P", "FMR1", 0, None, None, 29]],
                         columns=self.MANIFEST_COLUMNS).drop(columns="shorter_simulated_allele_copies").to_csv(
                lower_coverage, sep="\t", index=False)
            return tune.correctly_called_simulated_expansions(
                rows.assign(is_spiked=rows["individual"].str.contains("_spiked_")), [spiked, lower_coverage])

    def test_only_the_alleles_the_manifests_simulated_count(self):
        rows = _calls([("P_spiked_1", "FMR1", 50.0), ("P_spiked_1", "FMR1", 29.0),
                       ("P_spiked_2", "FMR1", 60.0), ("P_spiked_2", "FMR1", 40.0),
                       ("P_spiked_100001", "FMR1", 50.0), ("P_spiked_100001", "FMR1", 29.0),
                       ("P_spiked_200001", "FMR1", 29.0), ("P_spiked_200001", "FMR1", 50.0),
                       ("P_spiked_1", "HTT", 50.0), ("P", "FMR1", 50.0)])
        np.testing.assert_array_equal(self._correctly_called_simulated_expansions(rows),
                                      [1, 0, 1, 1, 1, 0, 0, 0, 0, 0])

    def test_a_homozygous_calls_row_counts_each_simulated_allele_its_call_gets_right(self):
        rows = _calls([("P_spiked_1", "PRNP", 4.0),    # 5/5 on truth 4/5: the row keeps the carrier's own 4
                       ("P_spiked_2", "EIF4A3", 7.0),  # 7/7 on the patient's simulated 7/7
                       ("P_spiked_1", "FMR1", 29.0)],  # 50/50 on truth 29/50: too long for the carrier's own 29
                      eh=[5.0, 7.0, 50.0], dir_code=[features.OK, features.OK, features.TOO_LONG],
                      motif_size=[24, 20, 3], n_distinct_alleles=1, truth_reference_repeats=[4.0, 6.0, 20.0])
        np.testing.assert_array_equal(self._correctly_called_simulated_expansions(rows), [1, 2, 0])
        # The same rows as heterozygous calls' rows count only their own truth allele
        np.testing.assert_array_equal(self._correctly_called_simulated_expansions(rows.assign(n_distinct_alleles=2)),
                                      [0, 1, 0])

    def test_a_samples_tables_of_both_analysis_modes_take_its_manifest_row(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = os.path.join(d, "manifest.tsv")
            pd.DataFrame([["P_spiked_1", "P", "FMR1", 1, 50, None, 29]], columns=self.MANIFEST_COLUMNS).to_csv(
                manifest, sep="\t", index=False)
            # P_spiked_1000001: the seeking-mode table of P_spiked_1 (analysis_modes.table_label)
            rows = _calls([("P_spiked_1", "FMR1", 50.0), ("P_spiked_1", "FMR1", 29.0),
                           ("P_spiked_1000001", "FMR1", 50.0), ("P_spiked_1000001", "FMR1", 29.0)], is_spiked=True)
            np.testing.assert_array_equal(tune.correctly_called_simulated_expansions(rows, [manifest]), [1, 0, 1, 0])

    def test_refuses_a_spiked_sample_that_no_manifest_lists(self):
        with self.assertRaisesRegex(ValueError, "1 spiked samples are in no --manifest-tsv, such as Q_spiked_1"):
            self._correctly_called_simulated_expansions(_calls([("Q_spiked_1", "FMR1", 50.0)]))


class TestRowsTest(unittest.TestCase):
    def test_real_peoples_rows_come_from_the_all_loci_table_and_spiked_samples_from_the_variant_locus_table(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = os.path.join(d, "manifest.tsv")
            pd.DataFrame([["P_spiked_1", "FMR1", 50, None]],
                         columns=["label", "locus_id", "copies", "shorter_simulated_allele_copies"]).to_csv(
                manifest, sep="\t", index=False)
            # P_spiked_1's correctly called simulated expansion at FMR1 is in the variant-locus table only: the all-loci
            # table's sample, which depends on the called size, left it out.
            rows_by_subdir = {"parquet": [("P", "HTT", 20.0, "quick"), ("P_spiked_1", "FMR1", 50.0, "quick"),
                                          ("P_spiked_1", "FMR1", 50.0, "full_spanning")],
                              "parquet_all_loci": [("P", "HTT", 20.0, "quick"), ("P", "AR", 10.0, "quick"),
                                                   ("P_spiked_1", "HTT", 20.0, "quick")]}
            for subdir, rows in rows_by_subdir.items():
                os.makedirs(os.path.join(d, subdir))
                _calls([r[:3] for r in rows], genotyping_regime=[r[3] for r in rows]).to_parquet(
                    os.path.join(d, subdir, "quick.parquet"))
            rows = tune.test_rows(d, "quick", [manifest])
        self.assertEqual(
            list(zip(rows["individual"], rows["locus_id"], rows["is_spiked"],
                     rows["correctly_called_simulated_expansions"])),
            [("P", "HTT", False, 0), ("P", "AR", False, 0), ("P_spiked_1", "FMR1", True, 1)])


class ScoreFoldTest(unittest.TestCase):
    def test_the_gated_call_divides_by_the_lcf_as_expansion_hunter_writes_it(self):
        with mock.patch.object(tune.features, "build_matrix", return_value=(None, None)), \
             mock.patch.object(tune.M, "predict_proba_and_raw_proba",
                               return_value=(np.array([[0.2, 0.7, 0.1], [0.9, 0.05, 0.05]]), None)), \
             mock.patch.object(tune.M, "predict_lcf", return_value=np.array([0.8004, 0.8004])):
            _, _, gated = tune.score_fold(pd.DataFrame({"eh": [1000.0, 1000.0]}), None, None, "full", None)
        # 1000 / 0.800 (1250), not 1000 / 0.8004 (1249); the call with pOk >= 0.5 stays
        np.testing.assert_array_equal(gated, [1250.0, 1000.0])


class ChooseTest(unittest.TestCase):
    CANDIDATES = {"plain": {}, "weighted": {"spiked_sample_direction_weight": 20},
                  "heavier": {"spiked_sample_direction_weight": 100, "direction_calibration": "full_logit"}}

    def test_lowest_doubt_rate_among_candidates_within_one_percent_of_the_best_mae(self):
        metrics = {"plain": {"M_nh": 6.00, "M_h": 0.60, "E": 0.10, "F": 0.02},
                   "weighted": {"M_nh": 6.05, "M_h": 0.605, "E": 0.03, "F": 0.02},
                   "heavier": {"M_nh": 6.20, "M_h": 0.60, "E": 0.00, "F": 0.02}}  # 3.3% worse M_nh: out
        self.assertEqual(tune.choose(metrics, self.CANDIDATES, "quick"), "weighted")

    def test_ties_in_doubt_rate_go_to_lower_flag_rate_then_fewer_settings(self):
        metrics = {"plain": {"M_nh": 6.0, "M_h": 0.6, "E": 0.030, "F": 0.02},
                   "weighted": {"M_nh": 6.0, "M_h": 0.6, "E": 0.028, "F": 0.02}}
        self.assertEqual(tune.choose(metrics, self.CANDIDATES, "quick"), "plain")
        metrics["weighted"]["F"] = 0.01
        self.assertEqual(tune.choose(metrics, self.CANDIDATES, "quick"), "weighted")

    def test_the_last_tie_break_counts_only_the_settings_that_differ_from_the_defaults(self):
        candidates = {"two_changes": {"direction_calibration": "full_logit", "spiked_sample_direction_weight": 20},
                      "one_change_and_two_defaults": {"hom_ref_importance_weight": "none",
                                                      "quota_by_motif_size_category": False,
                                                      "direction_calibration": "full_logit"}}
        metrics = {n: {"M_nh": 6.0, "M_h": 0.6, "E": 0.03, "F": 0.02} for n in candidates}
        self.assertEqual(tune.choose(metrics, candidates, "quick"), "one_change_and_two_defaults")

    def test_full_spanning_drops_candidates_that_flag_five_percent_or_more_of_correct_reference_length_calls(self):
        metrics = {"plain": {"M_nh": 6.0, "M_h": 0.6, "E": 0.04, "F": 0.02},
                   "weighted": {"M_nh": 6.0, "M_h": 0.6, "E": 0.02, "F": 0.35}}
        self.assertEqual(tune.choose(metrics, self.CANDIDATES, "quick"), "weighted")
        self.assertEqual(tune.choose(metrics, self.CANDIDATES, "full_spanning"), "plain")
        metrics["plain"]["F"] = 0.05
        with self.assertRaisesRegex(ValueError, "no full_spanning candidate"):
            tune.choose(metrics, self.CANDIDATES, "full_spanning")

    def test_refuses_to_choose_when_no_candidate_is_within_one_percent_of_both_best_maes(self):
        metrics = {"plain": {"M_nh": 1.00, "M_h": 1.02, "E": 0.1, "F": 0.02},
                   "weighted": {"M_nh": 1.02, "M_h": 1.00, "E": 0.1, "F": 0.02}}
        with self.assertRaisesRegex(ValueError, "no candidate is within 1% of both the best M_nh"):
            tune.choose(metrics, self.CANDIDATES, "quick")


class MainTest(unittest.TestCase):
    def test_checks_the_regimes_tables_before_reading_any_rows(self):
        checked = []
        with tempfile.TemporaryDirectory() as d:
            candidates = os.path.join(d, "candidates.json")
            with open(candidates, "w") as f:
                json.dump({"full_spanning": {"plain": {}, "full_logit": {"direction_calibration": "full_logit"}}}, f)
            with mock.patch("sys.argv", ["tune_regime_settings.py", "--data-dir", d, "--regime", "full_spanning",
                                         "--candidates", candidates, "--manifest-tsv", "manifest.tsv",
                                         "--out-dir", d]), \
                 mock.patch.object(tune.dataset, "assert_parquets_up_to_date",
                                   side_effect=lambda *args, **kwargs: checked.append((args, kwargs))), \
                 mock.patch.object(tune, "test_rows", side_effect=RuntimeError("rows read")), \
                 self.assertRaisesRegex(RuntimeError, "rows read"):
                tune.main()
        # The candidates' variant-locus table, and the all-loci table the folds are scored on, of the regime's branch
        self.assertEqual(checked, [((d,), {"branches": ("full",), "parquet_subdir": subdir})
                                   for subdir in ("parquet", "parquet_all_loci")])


class ImportTest(unittest.TestCase):
    def test_imports_none_of_the_simulations_dependencies(self):
        loaded = subprocess.run(
            [sys.executable, "-c", "import sys, tune_regime_settings; "
             "print(sorted({'google.auth', 'pyfaidx', 'pysam', 'str_analysis'} & set(sys.modules)))"],
            cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True, check=True).stdout
        self.assertEqual(loaded, "[]\n")


if __name__ == "__main__":
    unittest.main()
