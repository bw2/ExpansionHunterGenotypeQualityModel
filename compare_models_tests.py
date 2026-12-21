"""Tests for compare_models' per-sample paired comparison helpers."""

import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import compare_models
import heldout


PREV = {"S1": {"n": 10, "sum_gated_abs_error": 20.0}, "S2": {"n": 5, "sum_gated_abs_error": 5.0},
        "S3": {"n": 0, "sum_gated_abs_error": 0.0}}
NEW = {"S1": {"n": 10, "sum_gated_abs_error": 10.0}, "S2": {"n": 5, "sum_gated_abs_error": 10.0},
       "S3": {"n": 0, "sum_gated_abs_error": 0.0}}


class PairedComparisonTest(unittest.TestCase):
    def test_per_sample_maes_pair_the_same_samples_and_skip_empty_samples(self):
        prev, new = compare_models._per_sample_gated_maes(PREV, NEW, "n", "sum_gated_abs_error",
                                                          ["S1", "S2", "S3", "S4"])
        np.testing.assert_allclose(prev, [2.0, 1.0])
        np.testing.assert_allclose(new, [1.0, 2.0])

    def test_bootstrap_interval_is_deterministic_and_brackets_the_mean(self):
        values = np.array([-0.3, -0.1, -0.2, 0.05, -0.15])
        first = compare_models._bootstrap_mean_interval(values)
        np.testing.assert_array_equal(first, compare_models._bootstrap_mean_interval(values))
        self.assertLess(first[0], values.mean())
        self.assertGreater(first[1], values.mean())


class PairedGatedMaeComparisonTest(unittest.TestCase):
    """paired_gated_mae_comparison and verdict_of on run_eval-shaped results."""

    @staticmethod
    def _result(errors_by_regime, n_samples=12):
        samples = ["S%02d" % i for i in range(n_samples)]
        regimes = {}
        for regime, error in errors_by_regime.items():
            per_sample = {s: {"n": 10, "sum_gated_abs_error": 10 * error(i), "homopolymer_n": 0,
                              "homopolymer_sum_gated_abs_error": 0.0} for i, s in enumerate(samples)}
            regimes[regime] = {"n": 10 * n_samples, "mae_raw": 2.0, "per_sample": per_sample, "homopolymer": {"n": 0}}
        return {"genotyping_regimes": regimes}, samples

    def test_results_that_scored_different_alleles_are_not_paired(self):
        prev, samples = self._result({r: (lambda i: 1.0) for r in ("quick", "full_spanning", "full_nonspanning")})
        new, _ = self._result({r: (lambda i: 0.5) for r in ("quick", "full_spanning", "full_nonspanning")})
        new["genotyping_regimes"]["full_spanning"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "full_spanning, non-homopolymer"):
            compare_models.paired_gated_mae_comparison(prev, new, samples)

    def test_a_stratum_is_won_only_when_the_interval_excludes_zero_and_needs_enough_samples(self):
        prev, samples = self._result({"quick": lambda i: 1.0, "full_spanning": lambda i: 1.0,
                                      "full_nonspanning": lambda i: 1.0})
        new, _ = self._result({"quick": lambda i: 0.5, "full_spanning": lambda i: 1.5,
                               "full_nonspanning": lambda i: 1.0 + (0.1 if i % 2 else -0.1)})
        rows = compare_models.paired_gated_mae_comparison(prev, new, samples)
        self.assertEqual([(r["regime"], r["stratum"], r["winner"]) for r in rows],
                         [("quick", "non-homopolymer", "new"), ("full_spanning", "non-homopolymer", "prev"),
                          ("full_nonspanning", "non-homopolymer", "tie")])
        self.assertEqual(compare_models.verdict_of(rows),
                         ("MIXED: each model is better in some strata", {"new": 1, "prev": 1, "tie": 1,
                                                                         "too few samples": 0}))
        self.assertEqual([r["new_mean"] - r["prev_mean"] for r in rows], [-0.5, 0.5, 0.0])
        # Without the diagnosis samples (none of S00-S11), the same per-sample statistic and its interval.
        self.assertEqual([r["without_diagnosis"]["new_mean"] - r["without_diagnosis"]["prev_mean"] for r in rows],
                         [-0.5, 0.5, 0.0])
        self.assertEqual(rows[0]["without_diagnosis"]["interval"], (-0.5, -0.5))
        # A one-sided verdict says how many of the judged strata it rests on.
        self.assertEqual(compare_models.verdict_of(rows[:1] + rows[2:])[0],
                         "NEW is better in 1 of 2 judged strata, worse in none")
        few_prev, few = self._result({r: (lambda i: 1.0) for r in ("quick", "full_spanning", "full_nonspanning")}, 5)
        few_new, _ = self._result({r: (lambda i: 0.5) for r in ("quick", "full_spanning", "full_nonspanning")}, 5)
        self.assertEqual({r["winner"] for r in compare_models.paired_gated_mae_comparison(few_prev, few_new, few)},
                         {"too few samples"})

    def test_the_without_diagnosis_statistics_leave_out_the_diagnosis_samples(self):
        regimes = ("quick", "full_spanning", "full_nonspanning")
        prev, samples = self._result({r: (lambda i: 1.0) for r in regimes})
        new, _ = self._result({r: (lambda i: 5.0 if i == 0 else 0.5) for r in regimes})
        with mock.patch.object(compare_models.heldout, "FASTPATH_DIAGNOSIS_SAMPLES", ("S00",)):
            rows = compare_models.paired_gated_mae_comparison(prev, new, samples)
        self.assertEqual([len(r["deltas"]) for r in rows], [12, 12, 12])
        self.assertEqual([r["without_diagnosis"]["n_samples"] for r in rows], [11, 11, 11])
        self.assertEqual(rows[0]["without_diagnosis"]["interval"], (-0.5, -0.5))


class MotifSizeCategoryComparisonTest(unittest.TestCase):
    @staticmethod
    def _result(error_by_category, n_samples=12, raw=2.0):
        samples = ["S%02d" % i for i in range(n_samples)]
        regime = {"by_motif_size_category": {
            category: {"n": 10 * n_samples, "mae_raw": raw, "mae_gated": error,
                       "per_sample": {s: {"n": 10, "sum_gated_abs_error": 10 * error} for s in samples}}
            for category, error in error_by_category.items()}}
        return {"genotyping_regimes": {r: regime for r in ("quick", "full_spanning", "full_nonspanning")}}, samples

    def test_each_category_is_paired_by_sample_and_categories_missing_from_prev_are_skipped(self):
        prev, samples = self._result({"1": 1.0, "3": 2.0})
        new, _ = self._result({"1": 1.5, "3": 1.0, "25+": 9.0})
        rows = compare_models.paired_gated_mae_by_motif_size_category(prev, new, samples)
        self.assertEqual([(r["regime"], r["category"], r["winner"]) for r in rows][:2],
                         [("quick", "1", "prev"), ("quick", "3", "new")])
        self.assertEqual(len(rows), 2 * 3)
        self.assertAlmostEqual(rows[1]["new_mean"] - rows[1]["prev_mean"], -1.0)

    def test_categories_that_scored_different_alleles_are_not_paired(self):
        prev, samples = self._result({"3": 2.0})
        new, _ = self._result({"3": 1.0}, raw=2.5)
        with self.assertRaisesRegex(ValueError, "quick, motif size 3"):
            compare_models.paired_gated_mae_by_motif_size_category(prev, new, samples)

    def test_a_zero_prev_mae_prints_its_change_as_not_applicable(self):
        prev, samples = self._result({"1": 0.0, "3": 0.0, "4": 2.0})
        new, _ = self._result({"1": 0.0, "3": 0.5, "4": 1.0})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            compare_models.print_motif_size_category_comparison(
                compare_models.paired_gated_mae_by_motif_size_category(prev, new, samples))
        lines = [line.split() for line in out.getvalue().splitlines() if line.split()[:1] == ["quick"]]
        self.assertEqual([(line[1], line[5], line[6]) for line in lines],
                         [("1", "N/A", "+0.0000"), ("3", "N/A", "+0.5000"), ("4", "-50.0%", "-1.0000")])


class StaleShortReadMarksTest(unittest.TestCase):
    def test_marks_the_check_refuses_still_leave_the_unfiltered_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "real_43"))
            open(os.path.join(d, "real_43", "%s.parquet" % heldout.SAMPLES[0]), "w").close()
            compiled = {"declared": {"quick": [], "full": []}}
            with mock.patch.object(compare_models.M, "load_compiled", return_value=compiled), \
                    mock.patch.object(compare_models.M, "fingerprint", side_effect=os.path.basename), \
                    mock.patch.object(compare_models.dataset, "assert_parquets_were_checked_against_short_reads",
                                      side_effect=RuntimeError("marked with an earlier judging rule")), \
                    mock.patch.object(compare_models.heldout, "eval_models_single_pass",
                                      side_effect=StopIteration) as evaluate, \
                    mock.patch("builtins.print"):
                with self.assertRaises(StopIteration):
                    compare_models.compare("new.json.gz", "prev.json.gz", d, 0)
            self.assertEqual(evaluate.call_args.kwargs["drop_modes"], (False,))


class StaleAllLociSampleTest(unittest.TestCase):
    def test_parquets_sampled_by_another_hash_cost_only_the_all_loci_checks(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "real_43"))
            path = os.path.join(d, "real_43", "%s.parquet" % heldout.SAMPLES[0])
            open(path, "w").close()
            compiled = {"declared": {"quick": [], "full": []}}
            with mock.patch.object(compare_models.M, "load_compiled", return_value=compiled), \
                    mock.patch.object(compare_models.M, "fingerprint", side_effect=os.path.basename), \
                    mock.patch.object(compare_models.dataset, "assert_parquets_were_checked_against_short_reads"), \
                    mock.patch.object(compare_models.heldout, "assert_all_loci_samples_are_current",
                                      side_effect=RuntimeError("sampled by another hash")), \
                    mock.patch.object(compare_models.heldout, "eval_models_single_pass") as evaluate, \
                    mock.patch.object(compare_models.heldout, "all_loci_early_warning_multi",
                                      side_effect=StopIteration) as early_warning, \
                    mock.patch("builtins.print") as printed:
                with self.assertRaises(StopIteration):
                    compare_models.compare("new.json.gz", "prev.json.gz", d, 0)
            self.assertEqual(evaluate.call_args.args[0], [path])
            self.assertEqual(early_warning.call_args.args[0], [])
            self.assertIn("the all-loci checks are skipped: sampled by another hash", str(printed.call_args_list))


class ComparisonHeaderTest(unittest.TestCase):
    def test_two_models_of_the_same_name_are_told_apart_by_their_content(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "real_43"))
            open(os.path.join(d, "real_43", "%s.parquet" % heldout.SAMPLES[0]), "w").close()
            models = []
            for folder in ("deployed", "retrained"):
                os.makedirs(os.path.join(d, folder))
                models.append(os.path.join(d, folder, "genotype_quality_model.20261216.json.gz"))
                with open(models[-1], "w") as f:
                    f.write(folder)
            with mock.patch.object(compare_models.M, "load_compiled", side_effect=StopIteration), \
                    mock.patch("builtins.print") as printed:
                with self.assertRaises(StopIteration):
                    compare_models.compare(models[1], models[0], d, 0)
            fingerprints = [compare_models.M.fingerprint(path) for path in models]
            self.assertNotEqual(fingerprints[0], fingerprints[1])
            for fingerprint, path in zip(fingerprints, models):
                self.assertIn("%s (%s)" % (fingerprint, path), str(printed.call_args_list))


class DefaultShipGatePathsTest(unittest.TestCase):
    def test_each_default_is_found_without_the_other(self):
        with tempfile.TemporaryDirectory() as d:
            findings = os.path.join(d, "simulated_expansions", "work", "retraining_scripts", "ship_gate", "outside_tests",
                                    "20261201", "known_expansions_scored_entries_only.known_findings.tsv")
            jsons_dir = os.path.join(d, "test_local_cases_with_known_pathogenic_expansions",
                                     "old_results_before_genotype_quality_model_20261028")
            os.makedirs(os.path.dirname(findings))
            open(findings, "w").close()
            os.makedirs(jsons_dir)
            missing = os.path.join(d, "missing")
            for here, repo, expected in ((d, missing, (findings, None)), (missing, d, (None, jsons_dir)),
                                         (d, d, (findings, jsons_dir))):
                with mock.patch.object(compare_models, "HERE", here), \
                        mock.patch.object(compare_models.dataset, "EXPANSIONHUNTER_BW2_REPO", repo):
                    self.assertEqual(compare_models.default_ship_gate_paths(), expected)


class ClinicalShipGateTest(unittest.TestCase):
    RUNS = [run for run, _, _, _ in compare_models.SHIP_GATE_RUNS]

    def _evaluate(self, d, findings_runs, columns=("validated_size",)):
        """Evaluates the gate on one case per run of ``findings_runs`` (P1's JSON of each under ``d``), called at a
        pathogenic size (not an under-call) and not doubted by either model, with the optional findings ``columns``
        (unmeasured); returns the gate and what it printed."""
        findings = os.path.join(d, "findings.tsv")
        pd.DataFrame([dict({"run": run, "sample_id": "P1", "locus_id": "DMPK", "finding": "expected expanded",
                            "long_call": 100, "pathogenic_min": 50}, **{c: np.nan for c in columns})
                      for run in findings_runs]).to_csv(findings, sep="\t", index=False)
        with mock.patch.object(compare_models.eh_json, "extract_rows", return_value=[
                    {"locus_id": "DMPK", "eh": 100, "has_own_quality_metrics": True}]), \
                mock.patch.object(compare_models.M, "predict_proba_of_compiled",
                                  side_effect=lambda df, compiled: np.tile([0.9, 0.05, 0.05], (len(df), 1))), \
                mock.patch("builtins.print") as printed:
            return compare_models.evaluate_clinical_ship_gate(None, None, findings, d), str(printed.call_args_list)

    def _write_jsons(self, d):
        """Writes an (empty) JSON of sample P1 under ``d`` for every ship-gate run; returns their paths by run."""
        jsons = {run: os.path.join(d, run, "P1", "P1.json.gz") for run in self.RUNS}
        for path in jsons.values():
            os.makedirs(os.path.dirname(path))
            open(path, "w").close()
        return jsons

    def test_a_run_with_a_case_left_unscored_or_without_cases_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as d:
            jsons = self._write_jsons(d)
            self.assertTrue(self._evaluate(d, self.RUNS)[0]["passed"])
            os.remove(jsons["seeking_on_minicram"])
            gate, printed = self._evaluate(d, self.RUNS)
            self.assertEqual(gate["failures"], ["ship gate seeking: cases scored (of 1 in the findings)"])
            self.assertIn("1 case(s) not scored, their JSON under %s missing or without the locus: P1 DMPK"
                          % os.path.join(d, "seeking_on_minicram"), printed)
            self.assertEqual(self._evaluate(d, self.RUNS[1:])[0]["failures"],
                             ["ship gate seeking: cases scored (of 0 in the findings)"])

    def test_findings_without_a_validated_size_column_are_evaluated(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_jsons(d)
            self.assertTrue(self._evaluate(d, self.RUNS, columns=())[0]["passed"])


class AllLociVerdictChecksTest(unittest.TestCase):
    def test_early_warning_and_full_spanning_all_loci_paired_checks_flag_regressions(self):
        samples = ["S%02d" % i for i in range(12)]
        ew_prev = {"per_sample": {s: {"auc_miss": 0.93, "recall_at_0.01": 0.34, "recall_at_0.05": 0.69}
                                  for s in samples}}
        ew_new = {"per_sample": {s: {"auc_miss": 0.91, "recall_at_0.01": 0.29, "recall_at_0.05": 0.69}
                                 for s in samples}}
        ew_rows = compare_models.paired_early_warning_comparison(ew_prev, ew_new, samples)
        by_metric = {r["metric"]: r["winner"] for r in ew_rows}
        self.assertEqual(by_metric["auc_miss"], "prev")
        self.assertEqual(by_metric["recall_at_0.01"], "prev")
        self.assertEqual(by_metric["recall_at_0.05"], "tie")

        fs_prev = {"per_sample": {s: {
            "all": {"n": 100, "nll": 0.20, "auc_err": 0.85},
            "hom_ref_exact": {"n": 50, "share_below_half": 0.02},
        } for s in samples}}
        fs_new = {"per_sample": {s: {
            "all": {"n": 100, "nll": 0.15, "auc_err": 0.88},
            "hom_ref_exact": {"n": 50, "share_below_half": 0.52},
        } for s in samples}}
        fs_rows = compare_models.paired_full_spanning_all_loci_comparison(fs_prev, fs_new, samples)
        fs_by_key = {(r["slice"], r["metric"]): r["winner"] for r in fs_rows}
        self.assertEqual(fs_by_key[("all", "nll")], "new")
        self.assertEqual(fs_by_key[("all", "auc_err")], "new")
        self.assertEqual(fs_by_key[("hom_ref_exact", "share_below_half")], "prev")


class DefaultPrevModelTest(unittest.TestCase):
    def test_the_model_cmake_compiles_in_wins_over_a_newer_dated_file_next_to_it(self):
        with tempfile.TemporaryDirectory() as repo:
            data_dir = os.path.join(repo, "ehunter", "data")
            os.makedirs(data_dir)
            for name in ("genotype_quality_model_x.20261216.json.gz", "genotype_quality_model_x.20261217.json.gz"):
                open(os.path.join(data_dir, name), "w").close()
            with open(os.path.join(repo, "ehunter", "CMakeLists.txt"), "w") as f:
                f.write("set(GQ_MODEL_FILE ${CMAKE_CURRENT_SOURCE_DIR}/data/genotype_quality_model_x.20261216.json.gz)\n")
            with mock.patch.object(compare_models.dataset, "EXPANSIONHUNTER_BW2_REPO", repo):
                self.assertEqual(compare_models.default_prev_model("new.json.gz"),
                                 os.path.join(repo, "ehunter", "data", "genotype_quality_model_x.20261216.json.gz"))


if __name__ == "__main__":
    unittest.main()
