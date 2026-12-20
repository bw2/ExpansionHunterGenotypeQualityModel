"""Tests for heldout.py: per-sample build wiring, gated-correction accumulation, run_eval wiring, and the refusal to
score without the rows whose truth short reads contradict on parquets never checked against short reads.

The direction/q-median model heads are mocked out or replaced by given predictions everywhere here
(``model.predict_lcf_and_proba_json`` / ``model.predict_proba_json``) so the gate-and-accumulate arithmetic is
verified against known inputs without needing a trained model -- see ``model_tests.py`` for the actual
head-fitting tests.
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import dataset
import dataset_tests  # for write_contract_parquet and extract_rows_through_locus_filter, so both suites share fixtures
import features
import heldout
import metrics
import model as M


def _raw_feature_row(**overrides):
    """One row with every raw column ``features.build_matrix`` needs (full branch), plus the
    join/labeling columns ``dataset.label_and_filter`` needs; override any field by keyword."""
    row = {c: 1.0 for c in features.FULL_FEATURES if c not in ("ci_asymmetry", "ci_over_eh")}
    row.update({"ci_start": 1.0, "ci_end": 3.0, "locus_id": "1-1-2-AAA",
               "allele_rank": 0, "genotyping_branch": "full", "spanning_at_called": 5,
               # Not a feature, but part of the extractor's contract: run_eval refuses a parquet
               # without it, since label_and_filter could not then drop unscoreable hom copies.
               "has_own_quality_metrics": True})
    row.update(overrides)
    return row


class NewAccTest(unittest.TestCase):
    def test_zero_defaults(self):
        acc = heldout._new_acc()
        self.assertEqual(acc["n"], 0)
        self.assertEqual(acc["sum_db"], 0.0)
        self.assertEqual(acc["err_raw"], [])
        self.assertEqual(acc["h_n"], 0)


class ViolinSampleTest(unittest.TestCase):
    def test_passthrough_when_small(self):
        a = np.array([1.0, 2.0, 3.0])
        out = heldout._sampled(a, heldout._violin_rows(a.size))
        np.testing.assert_array_equal(out, a)
        self.assertEqual(out.dtype, np.float64)
        self.assertAlmostEqual(heldout._sampled(np.array([0.9]), heldout._violin_rows(1))[0], 0.9,
                               delta=1e-12)  # stays 0.900

    def test_large_inputs_are_sampled_deterministically_from_every_part_of_the_rows(self):
        n = 4 * heldout.VIOLIN_PER_SAMPLE + 3000  # a stride of 4 would never reach the last 3,000 rows
        idx = heldout._violin_rows(n)
        self.assertEqual(idx.size, heldout.VIOLIN_PER_SAMPLE)
        self.assertEqual(np.unique(idx).size, idx.size)
        np.testing.assert_array_equal(idx, heldout._violin_rows(n))
        self.assertTrue(((idx >= n - 3000).sum()) > 0)
        counts = np.bincount(idx * 10 // n, minlength=10)  # every tenth of the rows gets about a tenth of the sample
        self.assertTrue((np.abs(counts - idx.size / 10) < 0.2 * idx.size / 10).all())


class AccumulateTest(unittest.TestCase):
    def _sub(self):
        return pd.DataFrame([
            _raw_feature_row(eh=12.0, true=10.0, motif_size=1, dir_code=features.TOO_LONG),   # homopolymer
            _raw_feature_row(eh=14.0, true=10.0, motif_size=3, dir_code=features.TOO_LONG),   # non-homopolymer
        ])

    def _run(self):
        acc = heldout._new_acc()
        heldout._accumulate_predictions(acc, self._sub(), np.array([1.2, 1.4]),
                                        np.array([[0.2, 0.7, 0.1], [0.1, 0.8, 0.1]]), "S1")
        return acc

    def test_gate_decision_accuracy_and_per_sample_totals(self):
        acc = self._run()
        # Both rows are TOO_LONG and both have pOk < 0.5, so the gate decision is right for both.
        self.assertEqual(acc["gate_correct"], 1)
        self.assertEqual(acc["h_gate_correct"], 1)
        self.assertEqual(acc["h_pok_correct"], 1)    # argmax([.2,.7,.1]) = TOO_LONG
        # Homopolymer: 12/1.2 = 10, so its gated error is 0, like the non-homopolymer row.
        self.assertEqual(acc["per_sample"]["S1"], [1, 0.0, 1, 0.0])

    def test_non_homopolymer_scalars(self):
        acc = self._run()
        self.assertEqual(acc["n"], 1)
        self.assertAlmostEqual(acc["sum_db"], 4.0)   # |10-14|
        self.assertAlmostEqual(acc["sum_da"], 0.0)   # gate applies (p_ok=0.1): corrected = 14/1.4 = 10
        self.assertEqual(acc["ex_eh"], 0)            # round(14) != round(10)
        self.assertEqual(acc["ex_gated"], 1)         # round(10) == round(10)
        self.assertEqual(acc["pok_correct"], 1)      # argmax([.1,.8,.1])=1=TOO_LONG=dir_code
        self.assertEqual((acc["n_lt"], acc["helped_lt"], acc["hurt_lt"]), (1, 1, 0))
        self.assertEqual((acc["n_ge"], acc["helped_ge"], acc["hurt_ge"]), (0, 0, 0))
        np.testing.assert_allclose(acc["red_all"][0], [4.0])
        np.testing.assert_allclose(acc["pdiff_all"][0], [0.7])  # p_long - p_short = 0.8 - 0.1

    def test_homopolymer_scalars_and_by_motif_sample_keeps_all(self):
        acc = self._run()
        self.assertEqual(acc["h_n"], 1)
        self.assertAlmostEqual(acc["h_sum_db"], 2.0)  # |10-12|
        self.assertAlmostEqual(acc["h_sum_da"], 0.0)  # gate applies (p_ok=0.2): corrected = 12/1.2 = 10
        self.assertEqual((acc["h_n_lt"], acc["h_helped_lt"], acc["h_hurt_lt"]), (1, 1, 0))
        np.testing.assert_allclose(acc["mred_all"][0], [2.0, 4.0])   # both rows, homopolymer first
        np.testing.assert_allclose(acc["motif_all"][0], [1, 3])

    def test_motif_size_categories_keep_every_row(self):
        by_category = self._run()["per_sample_by_motif_size_category"]["S1"]
        # [n, raw error sum, gated error sum] per category; the homopolymer is "1", the 3 bp motif "3".
        np.testing.assert_allclose(by_category[features.MOTIF_SIZE_CATEGORY_LABELS.index("1")], [1, 2.0, 0.0])
        np.testing.assert_allclose(by_category[features.MOTIF_SIZE_CATEGORY_LABELS.index("3")], [1, 4.0, 0.0])
        self.assertEqual(by_category.sum(axis=0)[0], 2)

    def test_all_homopolymer_rows_skip_non_homopolymer_accumulation(self):
        acc = heldout._new_acc()
        sub = pd.DataFrame([_raw_feature_row(eh=10.0, true=10.0, motif_size=1, dir_code=features.OK)])
        heldout._accumulate_predictions(acc, sub, np.array([1.0]), np.array([[0.9, 0.05, 0.05]]), "S1")
        self.assertEqual(acc["n"], 0)
        self.assertEqual(acc["ex_eh"], 0)
        self.assertEqual(acc["h_n"], 1)


class StratumSummaryTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(heldout._stratum_summary(heldout._new_acc(), "h_"), {"n": 0})

    def test_nonempty(self):
        acc = heldout._new_acc()
        acc.update(h_n=2, h_sum_db=6.0, h_sum_da=2.0, h_err_raw=[np.array([2.0, 4.0], np.float32)],
                  h_err_gated=[np.array([1.0, 1.0], np.float32)], h_n_lt=2, h_helped_lt=2, h_hurt_lt=0,
                  h_n_ge=0, h_helped_ge=0, h_hurt_ge=0)
        summary = heldout._stratum_summary(acc, "h_")
        self.assertEqual(summary["n"], 2)
        self.assertAlmostEqual(summary["mae_raw"], 3.0)
        self.assertAlmostEqual(summary["mae_gated"], 1.0)
        self.assertAlmostEqual(summary["median_raw"], 3.0)


class FinalizeTest(unittest.TestCase):
    def test_empty(self):
        result = heldout._finalize(heldout._new_acc(), n_samples=2)
        self.assertEqual(result, {"n": 0, "homopolymer": {"n": 0}, "per_sample": {}, "by_motif_size_category": {}})

    def test_motif_size_categories_pool_samples_and_keep_per_sample_sums(self):
        acc = heldout._new_acc()
        three_bp = features.MOTIF_SIZE_CATEGORY_LABELS.index("3")
        for sample, totals in (("S1", [2, 6.0, 2.0]), ("S2", [1, 3.0, 4.0])):
            acc["per_sample_by_motif_size_category"][sample] = np.zeros((len(features.MOTIF_SIZE_CATEGORY_LABELS), 3))
            acc["per_sample_by_motif_size_category"][sample][three_bp] = totals
        result = heldout._finalize(acc, n_samples=2)["by_motif_size_category"]
        self.assertEqual(list(result), ["3"])     # categories without alleles are left out
        self.assertEqual(result["3"]["n"], 3)
        self.assertAlmostEqual(result["3"]["mae_raw"], 3.0)
        self.assertAlmostEqual(result["3"]["mae_gated"], 2.0)
        self.assertEqual(result["3"]["per_sample"], {"S1": {"n": 2, "sum_gated_abs_error": 2.0},
                                                     "S2": {"n": 1, "sum_gated_abs_error": 4.0}})

    def test_nonempty(self):
        acc = heldout._new_acc()
        acc.update(n=1, sum_db=4.0, sum_da=0.0, err_raw=[np.array([4.0], np.float32)],
                  err_gated=[np.array([0.0], np.float32)], ex_eh=0, ex_gated=1, pok_correct=1,
                  n_lt=1, helped_lt=1, hurt_lt=0, n_ge=0, helped_ge=0, hurt_ge=0)
        result = heldout._finalize(acc, n_samples=3)
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["n_samples"], 3)
        self.assertAlmostEqual(result["mae_raw"], 4.0)
        self.assertAlmostEqual(result["mae_gated"], 0.0)
        self.assertAlmostEqual(result["dist_reduction"], 1.0)
        self.assertAlmostEqual(result["exact_eh"], 0.0)
        self.assertAlmostEqual(result["exact_gated"], 1.0)

    def test_zero_raw_mae_gives_nan_dist_reduction(self):
        acc = heldout._new_acc()
        acc.update(n=1, sum_db=0.0, sum_da=0.0, err_raw=[np.array([0.0], np.float32)],
                  err_gated=[np.array([0.0], np.float32)], ex_eh=1, ex_gated=1, pok_correct=1,
                  n_lt=0, helped_lt=0, hurt_lt=0, n_ge=1, helped_ge=0, hurt_ge=0)
        self.assertTrue(np.isnan(heldout._finalize(acc, n_samples=1)["dist_reduction"]))


class BuildSampleTest(unittest.TestCase):
    def test_cache_hit_skips_download(self):
        with tempfile.TemporaryDirectory() as d:
            out_path = os.path.join(d, "real_43", "HG00438.parquet")
            os.makedirs(os.path.dirname(out_path))
            # Upstream local sources must exist and be OLDER than the parquet for it to be reused.
            dl_dir = os.path.join(d, "real_43", "_downloads", "HG00438")
            os.makedirs(dl_dir)
            json_local = os.path.join(dl_dir, "a.json.gz")
            tsv_local = os.path.join(dl_dir, "HG00438.tandem_repeat_genotypes.tsv.gz")
            open(json_local, "w").close()
            open(tsv_local, "w").close()
            open(os.path.join(dl_dir, "HG00438.dip.bed.gz"), "w").close()  # basename from high_confidence_beds.tsv
            dataset_tests.write_contract_parquet(out_path, n_rows=2)
            newer = max(os.path.getmtime(json_local), os.path.getmtime(tsv_local)) + 100
            os.utime(out_path, (newer, newer))
            with mock.patch.object(dataset, "_list_json_inputs", return_value=["gs://x/json/a.json.gz"]), \
                 mock.patch.object(dataset, "_check_freshness", return_value=0), \
                 mock.patch.object(dataset, "_download", side_effect=AssertionError("should not download")):
                out = heldout.build_sample("HG00438", d, force=False)
            self.assertEqual(out, out_path)

    def test_fresh_build_joins_and_writes_parquet(self):
        fake_rows = [{"locus_id": "1-1-2-A", "allele_rank": 0, "eh": 10.0,
                     "genotyping_branch": "quick", "sample_id": "HG00438"}]
        fake_tsv_df = pd.DataFrame({"LocusId": ["1-1-2-A"], "allele_rank": [0], "true": [9.0],
                                   "purity": [1.0]})
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(dataset, "_list_json_inputs", return_value=["gs://x/json/a.json.gz"]), \
                 mock.patch.object(dataset, "_download",
                                   side_effect=lambda remote, dest: [os.path.join(dest, os.path.basename(p))
                                                                     for p in remote]), \
                 mock.patch.object(dataset, "assert_eh_build_matches"), \
                 mock.patch.object(dataset, "_gcs_stat", return_value=("md5", 1.0)), \
                 mock.patch.object(dataset, "_json_eh_version", return_value="b1fbc23"), \
                 mock.patch.object(dataset.eh_json, "typical_read_length_in_file", return_value=150), \
                 mock.patch.object(dataset.eh_json, "extract_rows",
                                   side_effect=dataset_tests.extract_rows_through_locus_filter(fake_rows)), \
                 mock.patch.object(dataset, "_load_truth_from_genotypes_tsv",
                                   return_value=(fake_tsv_df, {"1-1-2-A"}, None)):
                out_path = heldout.build_sample("HG00438", d, force=True)
            merged = pd.read_parquet(out_path)
            self.assertEqual(len(merged), 1)
            self.assertNotIn("sample_id", merged.columns)
            self.assertEqual(merged["true"].iloc[0], 9.0)


class AssertParquetsCarryContractTest(unittest.TestCase):
    """The eval-path guard must enforce the SAME contract as the training path, or a parquet the
    training path would rebuild slips into a benchmark."""

    def _pair(self, d, damage):
        """Writes a contract-clean NEW.parquet and an OLD.parquet damaged the given way."""
        fresh, stale = os.path.join(d, "NEW.parquet"), os.path.join(d, "OLD.parquet")
        dataset_tests.write_contract_parquet(fresh)
        df = dataset_tests.write_contract_parquet(stale)
        if damage == "missing_column":
            df = df.drop(columns=["coverage"])
        elif damage == "float32":
            df["coverage"] = df["coverage"].astype(np.float32)
        elif damage == "no_extraction_version":
            df.attrs = {}
        else:
            df = df.drop(columns=["has_own_quality_metrics"])
        df.to_parquet(stale, index=False)
        return fresh, stale

    def test_names_only_the_offending_parquet(self):
        with tempfile.TemporaryDirectory() as d:
            fresh, stale = self._pair(d, "missing_column")
            heldout.assert_parquets_carry_contract([fresh])  # must not raise
            with self.assertRaises(RuntimeError) as ctx:
                heldout.assert_parquets_carry_contract([fresh, stale])
            self.assertIn("OLD.parquet", str(ctx.exception))
            self.assertIn("coverage", str(ctx.exception))
            self.assertNotIn("NEW.parquet", str(ctx.exception))

    def test_float32_and_missing_quality_metrics_column_are_caught_too(self):
        # Neither is a missing feature NAME, so a name-only check let both through: float32 died
        # later inside build_matrix, and the missing column silently kept unscoreable alleles.
        for damage in ("float32", "missing_quality_metrics"):
            with tempfile.TemporaryDirectory() as d:
                _, stale = self._pair(d, damage)
                with self.assertRaises(RuntimeError, msg=damage):
                    heldout.assert_parquets_carry_contract([stale])

    def test_a_parquet_that_records_no_extraction_version_is_caught_though_its_columns_are_current(self):
        # Its rows can differ from the ones extracted now, e.g. two no-call rows at a hemizygous locus, which the
        # accuracy-by-size report would count as two No Calls.
        with tempfile.TemporaryDirectory() as d:
            fresh, stale = self._pair(d, "no_extraction_version")
            heldout.assert_parquets_carry_contract([fresh])  # must not raise
            with self.assertRaisesRegex(RuntimeError, "OLD.parquet its metadata records extraction version None"):
                heldout.assert_parquets_carry_contract([stale])

    def test_error_names_the_command_that_can_actually_rebuild_the_path(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "real_43"))
            os.makedirs(os.path.join(d, "real_quick"))
            sample = os.path.join(d, "real_43", "HG00438.parquet")
            combo = os.path.join(d, "real_quick", "HG002_31x.parquet")
            for path in (sample, combo):
                dataset_tests.write_contract_parquet(path).drop(
                    columns=["coverage"]).to_parquet(path, index=False)
            with self.assertRaises(RuntimeError) as ctx:
                heldout.assert_parquets_carry_contract([sample, combo])
            msg = str(ctx.exception)
            # heldout.py cannot rebuild a training-combo parquet and dataset.py cannot rebuild a
            # held-out sample's, so one blanket command would send the reader to a no-op.
            self.assertIn("heldout.py --build-only --force --data-dir %s --samples HG00438" % os.path.realpath(d), msg)
            self.assertIn("dataset.py --build-only --data-dir %s`" % os.path.realpath(d), msg)

    def test_the_command_keeps_the_hom_ref_loci_of_a_parquet_built_with_them(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "real_43"))
            os.makedirs(os.path.join(d, "real_quick"))
            sample = os.path.join(d, "real_43", "HG00438.parquet")
            combo = os.path.join(d, "real_quick", "HG002_31x.parquet")
            for path in (sample, combo):
                dataset_tests.write_contract_parquet(path).assign(variant_locus=True).to_parquet(path, index=False)
            self.assertEqual(dataset.rebuild_command_for(sample),
                             "python3 heldout.py --build-only --force --data-dir %s --keep-hom-ref-loci --samples "
                             "HG00438" % os.path.realpath(d))
            self.assertEqual(dataset.rebuild_command_for(combo),
                             "`python3 dataset.py --build-only --data-dir {d} --keep-hom-ref-loci`, then "
                             "`python3 check_truth_genotypes_against_short_reads.py --mark --data-dir {d} "
                             "--heldout-data-dir {h}` (after its measuring jobs: the same without --mark), then "
                             "`python3 dataset.py --data-dir {d} --keep-hom-ref-loci`"
                             .format(d=os.path.realpath(d), h=os.path.join(dataset.HERE, "data_eval_43")))


class RunEvalTest(unittest.TestCase):
    def test_writes_metrics_and_violin_npz(self):
        rows = [
            _raw_feature_row(eh=10.0, true=9.0, motif_size=3, genotyping_branch="quick",
                             spanning_at_called=5, locus_id="1-1-2-AAA"),
            _raw_feature_row(eh=10.0, true=8.0, motif_size=3, genotyping_branch="full",
                             spanning_at_called=5, locus_id="1-3-4-AAA"),
            _raw_feature_row(eh=20.0, true=10.0, motif_size=3, genotyping_branch="full",
                             spanning_at_called=0, locus_id="1-5-6-AAA"),
        ]
        with tempfile.TemporaryDirectory() as d:
            parquet_path = os.path.join(d, "S.parquet")
            dataset_tests.with_extraction_version(pd.DataFrame(rows)).to_parquet(parquet_path)
            out_json = os.path.join(d, "eval.json")
            # A model declaring the current contract. (run_eval builds each matrix from the MODEL's
            # declared feature_names, so a model exported under an older contract is applied too; see
            # the older-contract block below.)
            fake_model = {"feature_names": {b: features.feature_names(b)
                                            for b in (features.BRANCH_QUICK, features.BRANCH_FULL)},
                          "genotyping_regimes": {r: {} for r in features.GENOTYPING_REGIMES}}
            with mock.patch.object(M, "load", return_value=fake_model), \
                 mock.patch.object(M, "fingerprint", return_value="fake_model.json.gz@0"), \
                 mock.patch.object(M, "compile_genotyping_regime", side_effect=lambda regime_json: regime_json), \
                 mock.patch.object(M, "predict_lcf_and_proba_json", side_effect=lambda comp, X: (
                     np.ones(len(X)), np.tile([0.9, 0.05, 0.05], (len(X), 1)))):
                out = heldout.run_eval([parquet_path], "fake_model.json.gz", out_json, max_alleles=0)

            self.assertEqual(out["n_samples"], 1)
            regimes = out["genotyping_regimes"]
            self.assertEqual(regimes[features.GENOTYPING_REGIME_QUICK]["n"], 1)
            self.assertAlmostEqual(regimes[features.GENOTYPING_REGIME_QUICK]["mae_raw"], 1.0)
            self.assertEqual(regimes[features.GENOTYPING_REGIME_FULL_SPANNING]["n"], 1)
            self.assertAlmostEqual(regimes[features.GENOTYPING_REGIME_FULL_SPANNING]["mae_raw"], 2.0)
            self.assertEqual(regimes[features.GENOTYPING_REGIME_FULL_NONSPANNING]["n"], 1)
            self.assertAlmostEqual(regimes[features.GENOTYPING_REGIME_FULL_NONSPANNING]["mae_raw"], 10.0)
            # gate never applies (p_ok=0.9 fixed): gated MAE == raw MAE everywhere
            self.assertAlmostEqual(regimes[features.GENOTYPING_REGIME_FULL_NONSPANNING]["mae_gated"], 10.0)

            self.assertTrue(os.path.exists(out_json))
            with open(out_json) as f:
                self.assertEqual(json.load(f), out)
            self.assertTrue(os.path.exists(os.path.join(d, "eval_violin.npz")))

            # An older-contract model (a shorter, reordered list) gets matrices with exactly its own
            # columns in its own order, which is what compare_models relies on.
            older = {b: list(reversed(features.feature_names(b)))[:5]
                     for b in (features.BRANCH_QUICK, features.BRANCH_FULL)}
            seen = []
            with mock.patch.object(M, "load", return_value=dict(fake_model, feature_names=older)), \
                 mock.patch.object(M, "fingerprint", return_value="older_model.json.gz@0"), \
                 mock.patch.object(M, "compile_genotyping_regime", side_effect=lambda regime_json: regime_json), \
                 mock.patch.object(M, "predict_lcf_and_proba_json", side_effect=lambda comp, X: (
                     seen.append(list(X.columns)) or np.ones(len(X)), np.tile([0.9, 0.05, 0.05], (len(X), 1)))):
                heldout.run_eval([parquet_path], "older_model.json.gz", out_json, max_alleles=0)
            self.assertEqual(sorted(map(tuple, seen)),
                             sorted([tuple(older["quick"]), tuple(older["full"]), tuple(older["full"])]))


class DiploidPairingTest(unittest.TestCase):
    def test_reversed_gated_calls_pair_with_the_truth_by_size(self):
        # Raw 71/102 on truth 65/154, corrected to 130/86: by size, 86 pairs with 65 and 130 with 154, so the diploid
        # gated error is (21 + 24) / 2 = 22.5, not (65 + 68) / 2 = 66.5 in row order. The emitted-entry gated MAE
        # still scores each row against its own truth allele.
        sub = pd.DataFrame([_raw_feature_row(eh=71.0, true=65.0, motif_size=2, dir_code=features.TOO_SHORT),
                            _raw_feature_row(eh=102.0, true=154.0, motif_size=2, dir_code=features.TOO_SHORT,
                                             allele_rank=1)])
        acc = heldout._new_acc()
        heldout._accumulate_predictions(acc, sub, np.array([71 / 130, 102 / 86]), np.tile([0.1, 0.45, 0.45], (2, 1)),
                                        "S1")
        fin = heldout._finalize(acc, 1)
        self.assertAlmostEqual(fin["diploid_mae_gated"], 22.5)
        self.assertAlmostEqual(fin["diploid_mae_raw"], 29.0)  # raw calls pair in row order: (6 + 52) / 2
        self.assertAlmostEqual(fin["mae_gated"], 66.5)

    def test_a_locus_whose_alleles_fall_in_two_regimes_keeps_its_row_order(self):
        # Raw 10 (full_spanning, kept) / 18 (full_nonspanning, corrected to 6) on truth 7/10: each regime's call is
        # scored against its own row's truth allele, so neither regime is scored on the other's correction.
        rows = [_raw_feature_row(eh=10.0, true=7.0, motif_size=3, spanning_at_called=5),
                _raw_feature_row(eh=18.0, true=10.0, motif_size=3, spanning_at_called=0, allele_rank=1)]
        fake_model = {"feature_names": {b: features.feature_names(b)
                                        for b in (features.BRANCH_QUICK, features.BRANCH_FULL)},
                      "genotyping_regimes": {r: r for r in features.GENOTYPING_REGIMES}}

        def predict(regime, X):
            lcf, p_ok = (3.0, 0.1) if regime == features.GENOTYPING_REGIME_FULL_NONSPANNING else (1.0, 0.9)
            return np.full(len(X), lcf), np.tile([p_ok, (1 - p_ok) / 2, (1 - p_ok) / 2], (len(X), 1))

        with tempfile.TemporaryDirectory() as d:
            parquet_path = os.path.join(d, "S.parquet")
            dataset_tests.with_extraction_version(pd.DataFrame(rows)).to_parquet(parquet_path)
            with mock.patch.object(M, "load", return_value=fake_model), \
                 mock.patch.object(M, "fingerprint", return_value="fake_model.json.gz@0"), \
                 mock.patch.object(M, "compile_genotyping_regime", side_effect=lambda regime_json: regime_json), \
                 mock.patch.object(M, "predict_lcf_and_proba_json", side_effect=predict):
                regimes = heldout.run_eval([parquet_path], "fake_model.json.gz", os.path.join(d, "eval.json"),
                                           max_alleles=0)["genotyping_regimes"]
        spanning = regimes[features.GENOTYPING_REGIME_FULL_SPANNING]
        nonspanning = regimes[features.GENOTYPING_REGIME_FULL_NONSPANNING]
        self.assertEqual((spanning["mae_gated"], spanning["diploid_mae_gated"]), (3.0, 3.0))
        self.assertEqual((nonspanning["mae_gated"], nonspanning["diploid_mae_gated"]), (4.0, 4.0))


def _write_all_loci_parquet(path, rows, hom_ref_loci_sampling=dataset.HOM_REF_LOCI_SAMPLING):
    """Writes ``rows`` to ``path`` as a held-out parquet whose hom-ref loci the hash ``hom_ref_loci_sampling``
    sampled."""
    df = pd.DataFrame(rows)
    df.attrs[dataset.HOM_REF_LOCI_SAMPLING_ATTR] = hom_ref_loci_sampling
    df.to_parquet(path)


class AllLociEarlyWarningTest(unittest.TestCase):
    """heldout.all_loci_early_warning_multi on hand-made all-loci parquets; the model's pOk is read from ``depth``."""

    @staticmethod
    def _locus_rows(locus_id, calls, truths, reference, pok, representative=True):
        rows = []
        for rank, (call, truth) in enumerate(zip(calls, truths)):
            rows.append(_raw_feature_row(
                locus_id=locus_id, allele_rank=rank, eh=call, true=truth, truth_reference_repeats=reference,
                motif_size=3, depth=pok, genotyping_branch=features.BRANCH_QUICK, n_alleles=len(calls),
                has_own_quality_metrics=rank == 0 or calls[rank] != calls[0], variant_locus=truth != reference,
                in_all_loci_pool=representative, all_loci_representative=representative,
                all_loci_keep_probability=0.02))
        return rows

    def _run(self, parquets):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name, rows in parquets.items():
                paths.append(os.path.join(d, "%s.parquet" % name))
                _write_all_loci_parquet(paths[-1], rows)
            compiled = {"regimes": {features.GENOTYPING_REGIME_QUICK: (None, features.BRANCH_QUICK,
                                                                       features.QUICK_FEATURES)}}
            with mock.patch.object(M, "predict_proba_json", side_effect=lambda comp, X: np.column_stack(
                    [X["depth"], 1 - X["depth"], np.zeros(len(X))])):
                return heldout.all_loci_early_warning_multi(paths, {"m": compiled})[("m", False)]

    def test_per_locus_misses_auc_and_sex(self):
        rows = (self._locus_rows("1-10-40-CAG", [10, 10], [10, 15], 10, pok=0.2)      # hidden expansion: a miss
                + self._locus_rows("1-50-80-CAG", [10, 10], [10, 10], 10, pok=0.9)    # right
                + self._locus_rows("1-90-120-CAG", [10, 20], [10, 20], 10, pok=0.3)   # not a reference call
                + self._locus_rows("1-130-160-CAG", [10, 10], [10, 15], 10, pok=0.1, representative=False)
                + self._locus_rows("X-10-40-CAG", [10], [10], 10, pok=0.8)            # one allele on chrX
                + self._locus_rows("X-50-80-CAG", [10], [10], 10, pok=0.8))
        result = self._run({"male_sample": rows})
        sample = result["per_sample"]["male_sample"]
        self.assertEqual(sample["sex"], "male")
        self.assertEqual(sample["n_reference_calls"], 4)   # the het call and the non-representative locus are out
        self.assertEqual(sample["n_misses"], 1)
        self.assertEqual(sample["auc_miss"], 1.0)          # the miss has the lowest pOk
        self.assertAlmostEqual(sample["share_below_half"], 2 / 5)
        self.assertEqual(set(result["recall"]), {"all", "chrX/chrY left out", "female", "male"})

    def test_variant_only_parquets_are_skipped(self):
        self.assertIsNone(self._run({"old": [_raw_feature_row(eh=10.0, true=12.0)]}))

    def test_equal_locus_pok_means_from_different_allele_pairs_tie_exactly(self):
        df = pd.DataFrame({"locus_id": ["1-10-40-CAG", "1-10-40-CAG", "1-50-80-CAG", "1-50-80-CAG"],
                           "truth_reference_repeats": 10.0, "eh": 10.0, "true": [10.0, 10.0, 10.0, 15.0],
                           "n_alleles": 2})
        self.assertNotEqual((0.001 + 0.009) / 2, (0.0 + 0.01) / 2)   # the unrounded means differ in their last bits
        loci = heldout._loci_from_fast_path_df(df, np.array([0.001, 0.009, 0.0, 0.01]))
        self.assertEqual(loci["pok"].tolist(), [0.005, 0.005])
        self.assertEqual(metrics.safe_auc(loci["miss"].to_numpy(bool), 1.0 - loci["pok"].to_numpy()), 0.5)

    def test_tie_aware_recall(self):
        # 10 calls: one at 0.9 (a miss), 3 at 0.5 (one a miss), one at 0.1 and 5 at 0.0, in no particular order.
        suspicion = np.array([0.0, 0.5, 0.9, 0.1])
        n_calls = np.array([5, 3, 1, 1])
        n_misses = np.array([0, 1, 1, 0])
        # 2 of 10 flagged: the 0.9 call, then 1 of the 3 tied at 0.5 (a third of a miss on average).
        self.assertAlmostEqual(heldout._tie_aware_recall(suspicion, n_calls, n_misses, 0.2), (1 + 1 / 3) / 2)
        self.assertTrue(np.isnan(heldout._tie_aware_recall(suspicion, n_calls, np.zeros(4, dtype=int), 0.2)))
        self.assertTrue(np.isnan(heldout._tie_aware_recall(suspicion, n_calls, n_misses, 0.05)))

    def test_pooled_recall_matches_a_per_call_computation(self):
        rng = np.random.default_rng(0)
        samples = {}
        for i in range(6):
            n = int(rng.integers(50, 400))
            samples["s%d" % i] = pd.DataFrame({
                "pok": rng.choice([0.0, 0.2, 0.2005, 0.5, 0.8, 0.9995, 1.0], size=n),   # many ties at every score
                "on_chrx_or_chry": rng.random(n) < 0.2, "miss": rng.random(n) < 0.1})
        sexes = {"s%d" % i: ("male" if i % 2 else "female") for i in range(6)}
        pooled = [loci.groupby(["pok", "on_chrx_or_chry"])["miss"].agg(n_calls="size", n_misses="sum")
                  .reset_index().assign(sex=sexes[s]) for s, loci in samples.items()]
        per_sample = {s: {"auc_miss": 0.5, "share_below_half": 0.5} for s in samples}
        recall = heldout._finalize_early_warning(per_sample, pooled)["recall"]

        def per_call_recall(calls, rate):
            suspicion, is_miss = 1.0 - calls["pok"].to_numpy(), calls["miss"].to_numpy(bool)
            n_flag = int(rate * len(suspicion))
            if n_flag == 0 or not is_miss.any():
                return float("nan")
            cutoff = np.sort(suspicion)[::-1][n_flag - 1]
            tied = suspicion == cutoff
            weights = (suspicion > cutoff).astype(float)
            weights[tied] = (n_flag - weights.sum()) / tied.sum()
            return float((weights * is_miss).sum() / is_miss.sum())

        calls = pd.concat([loci.assign(sex=sexes[s]) for s, loci in samples.items()], ignore_index=True)
        for subset_name, subset in (("all", calls), ("chrX/chrY left out", calls[~calls["on_chrx_or_chry"]]),
                                    ("female", calls[calls["sex"] == "female"]),
                                    ("male", calls[calls["sex"] == "male"])):
            for rate in heldout.EARLY_WARNING_FLAG_RATES:
                self.assertAlmostEqual(recall[subset_name][rate], per_call_recall(subset, rate), places=12,
                                       msg="%s %s" % (subset_name, rate))


def _full_spanning_all_loci_slices(rows):
    """Writes ``rows`` to a held-out parquet and returns ``all_loci_full_spanning_multi``'s slices for a stub
    full_spanning model whose pOk is each row's ``depth``."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s1.parquet")
        _write_all_loci_parquet(path, rows)
        compiled = {"regimes": {features.GENOTYPING_REGIME_FULL_SPANNING: (
            None, features.BRANCH_FULL, features.FULL_FEATURES)}}
        with mock.patch.object(M, "predict_proba_json", side_effect=lambda comp, X: np.column_stack(
                [X["depth"], 1 - X["depth"], np.zeros(len(X))])):
            return heldout.all_loci_full_spanning_multi([path], {"m": compiled})[("m", False)]["slices"]


class AllLociSamplingCheckTest(unittest.TestCase):
    def test_parquets_sampled_by_another_hash_are_refused_with_their_rebuild_command(self):
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)
            os.makedirs(os.path.join(d, "real_43"))
            current, stale, variant_only = (os.path.join(d, "real_43", "%s.parquet" % s)
                                            for s in ("HG00423", "HG00438", "HG00099"))
            row = _raw_feature_row(variant_locus=False, all_loci_representative=True, in_all_loci_pool=True,
                                   all_loci_keep_probability=1.0)
            _write_all_loci_parquet(current, [row])
            _write_all_loci_parquet(stale, [row], hom_ref_loci_sampling="crc32")
            pd.DataFrame([_raw_feature_row()]).to_parquet(variant_only)
            heldout.assert_all_loci_samples_are_current([current, variant_only])
            for evaluate in (heldout.all_loci_early_warning_multi, heldout.all_loci_full_spanning_multi):
                with self.assertRaises(RuntimeError) as raised:
                    evaluate([current, stale, variant_only], {})
                self.assertIn("1 held-out parquet(s) hold hom-ref loci sampled by another hash than %s"
                              % dataset.HOM_REF_LOCI_SAMPLING, str(raised.exception))
                self.assertIn("(e.g. %s) -- rebuild with: python3 heldout.py --build-only --force --data-dir %s "
                              "--keep-hom-ref-loci --samples HG00438" % (stale, d), str(raised.exception))


class ShortReadTruthCheckTest(unittest.TestCase):
    def test_scoring_without_contradicted_rows_refuses_parquets_never_checked(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.parquet")
            pd.DataFrame([_raw_feature_row(eh=10.0, true=12.0)]).to_parquet(path)
            for score in (lambda: heldout.run_eval([path], "unused.json.gz", os.path.join(d, "out.json"), 0,
                                                   drop_truth_contradicted_by_short_reads=True),
                          lambda: heldout.all_loci_early_warning_multi([path], {}, drop_modes=(True,)),
                          lambda: heldout.all_loci_full_spanning_multi([path], {}, drop_modes=(True,))):
                with self.assertRaisesRegex(RuntimeError, "truth_contradicted_by_short_reads"):
                    score()

    def test_all_loci_full_spanning_multi_scores_variant_and_hom_ref_slices(self):
        rows = [
            _raw_feature_row(eh=10.0, true=10.0, num_repeats_in_reference=10, variant_locus=False,
                             genotyping_branch=features.BRANCH_FULL, spanning_total=12, depth=0.9,
                             all_loci_representative=True, in_all_loci_pool=True, all_loci_keep_probability=1.0),
            _raw_feature_row(eh=12.0, true=10.0, num_repeats_in_reference=10, variant_locus=False,
                             genotyping_branch=features.BRANCH_FULL, spanning_total=12, depth=0.2,
                             all_loci_representative=True, in_all_loci_pool=True, all_loci_keep_probability=1.0),
            _raw_feature_row(eh=15.0, true=15.0, num_repeats_in_reference=10, variant_locus=True,
                             genotyping_branch=features.BRANCH_FULL, spanning_total=12, depth=0.8,
                             all_loci_representative=True, in_all_loci_pool=True, all_loci_keep_probability=1.0),
            _raw_feature_row(eh=10.0, true=15.0, num_repeats_in_reference=10, variant_locus=True,
                             genotyping_branch=features.BRANCH_FULL, spanning_total=12, depth=0.1,
                             all_loci_representative=True, in_all_loci_pool=True, all_loci_keep_probability=1.0),
        ]
        slices = _full_spanning_all_loci_slices(rows)
        self.assertEqual(slices["all"]["n"], 4)
        self.assertEqual(slices["variant"]["n"], 2)
        self.assertEqual(slices["hom_ref"]["n"], 2)
        self.assertEqual(slices["hom_ref_exact"]["n"], 1)
        self.assertAlmostEqual(slices["hom_ref_exact"]["mean_pok_mean"], 0.9, places=3)
        self.assertAlmostEqual(slices["hom_ref_exact"]["share_below_half_mean"], 0.0, places=3)
        self.assertAlmostEqual(slices["hom_ref"]["auc_err_mean"], 1.0, places=3)
        self.assertAlmostEqual(slices["variant"]["auc_err_mean"], 1.0, places=3)


class AllLociFullSpanningLabelsTest(unittest.TestCase):
    """``all_loci_full_spanning_multi`` selects and labels rows the way ``dataset.label_and_filter`` does."""

    @staticmethod
    def _row(locus_id, **overrides):
        return _raw_feature_row(**{"locus_id": locus_id, "motif_size": 1, "num_repeats_in_reference": 10,
                                   "variant_locus": True, "genotyping_branch": features.BRANCH_FULL,
                                   "spanning_total": 12, "depth": 0.9, "all_loci_representative": True,
                                   "in_all_loci_pool": True, "all_loci_keep_probability": 1.0, **overrides})

    def test_rows_without_spanning_reads_at_the_called_size_are_full_nonspanning(self):
        slices = _full_spanning_all_loci_slices([self._row("1-1-2-A", eh=10.0, true=10.0),
                                                 self._row("1-3-4-A", eh=10.0, true=10.0, spanning_at_called=0)])
        self.assertEqual(slices["all"]["n"], 1)

    def test_homozygous_call_is_labeled_by_its_dropped_twins_truth_allele(self):
        slices = _full_spanning_all_loci_slices([
            self._row("1-1-2-A", eh=10.0, true=10.0, allele_rank=0),
            self._row("1-1-2-A", eh=10.0, true=50.0, allele_rank=1, has_own_quality_metrics=False)])
        self.assertEqual(slices["all"]["n"], 1)
        self.assertEqual(slices["all"]["err_rate_mean"], 1.0)

    def test_error_target_is_the_direction_code_with_its_size_tolerance(self):
        # 66 bp true allele -> 1 repeat of tolerance, so eh=12 on true=11 is OK, not an error.
        slices = _full_spanning_all_loci_slices([self._row("1-1-2-AAAAAA", motif_size=6, eh=12.0, true=11.0)])
        self.assertEqual(slices["all"]["err_rate_mean"], 0.0)

    def test_hom_ref_exact_compares_to_the_truth_reference_count_not_the_fractional_reference(self):
        slices = _full_spanning_all_loci_slices([self._row("1-1-2-A", eh=5.0, true=5.0,
                                                           num_repeats_in_reference=5.75, variant_locus=False)])
        self.assertEqual(slices["hom_ref_exact"]["n"], 1)


class LoadSampledForEvalTest(unittest.TestCase):
    def test_capped_sampling_selects_the_rows_reading_the_whole_parquet_would(self):
        rows = []
        for i in range(40):
            locus = "1-%d-%d-AAA" % (10 * i, 10 * i + 5)
            if i % 5 == 0:   # a homozygous call whose rank-1 twin carries the other truth allele
                rows += [_raw_feature_row(locus_id=locus, eh=10.0, true=10.0, motif_size=3, allele_rank=0),
                         _raw_feature_row(locus_id=locus, eh=10.0, true=30.0, motif_size=3, allele_rank=1,
                                          has_own_quality_metrics=False)]
            elif i % 7 == 0:   # ineligible: a nonpositive call, an unknown contig, no truth
                rows += [_raw_feature_row(locus_id=locus, eh=0.0, true=12.0, motif_size=3),
                         _raw_feature_row(locus_id="chrUn" + locus[1:], eh=10.0, true=12.0, motif_size=3),
                         _raw_feature_row(locus_id=locus, eh=10.0, true=np.nan, motif_size=3, allele_rank=1)]
            else:
                rows.append(_raw_feature_row(locus_id=locus, eh=10.0 + i, true=12.0, motif_size=3))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "S.parquet")
            pd.DataFrame(rows).to_parquet(path)
            needed = set(pd.DataFrame(rows).columns)
            capped = heldout._load_sampled_for_eval(path, needed, 12)
            whole, _ = dataset.label_and_filter(pd.read_parquet(path, columns=sorted(needed & set(rows[0]))))
        self.assertEqual(len(capped), 12)
        expected = whole[whole["locus_id"].isin(capped["locus_id"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(capped[expected.columns], expected)

    def test_capped_sampling_keeps_a_locus_whole_so_a_reversed_correction_pairs_with_the_truth_by_size(self):
        # 30 heterozygous quick loci called 5/6 on truth 6/7 and corrected to 7/6 (the LCF is read from depth): by
        # size the corrected genotype is the truth, so its diploid gated error is 0, though each row's own error is 1.
        rows = []
        for i in range(30):
            locus = "1-%d-%d-AAA" % (10 * i, 10 * i + 5)
            rows += [_raw_feature_row(locus_id=locus, eh=5.0, true=6.0, motif_size=3, depth=5 / 7,
                                      genotyping_branch="quick"),
                     _raw_feature_row(locus_id=locus, eh=6.0, true=7.0, motif_size=3, depth=1.0, allele_rank=1,
                                      genotyping_branch="quick")]
        fake_model = {"feature_names": {b: features.feature_names(b)
                                        for b in (features.BRANCH_QUICK, features.BRANCH_FULL)},
                      "genotyping_regimes": {r: r for r in features.GENOTYPING_REGIMES}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "S.parquet")
            dataset_tests.with_extraction_version(pd.DataFrame(rows)).to_parquet(path)
            capped = heldout._load_sampled_for_eval(path, set(rows[0]), 25)
            with mock.patch.object(M, "load", return_value=fake_model), \
                 mock.patch.object(M, "fingerprint", return_value="fake_model.json.gz@0"), \
                 mock.patch.object(M, "compile_genotyping_regime", side_effect=lambda regime_json: regime_json), \
                 mock.patch.object(M, "predict_lcf_and_proba_json", side_effect=lambda regime, X: (
                     X["depth"].to_numpy(), np.tile([0.1, 0.45, 0.45], (len(X), 1)))):
                quick = heldout.run_eval([path], "fake_model.json.gz", os.path.join(d, "eval.json"),
                                         max_alleles=25)["genotyping_regimes"][features.GENOTYPING_REGIME_QUICK]
        self.assertEqual(capped.groupby("locus_id").size().tolist(), [2] * 12)  # 12 whole loci fit in 25 rows
        self.assertEqual((quick["n"], quick["mae_gated"], quick["diploid_mae_gated"]), (24, 1.0, 0.0))

    def test_per_regime_cap_does_not_starve_full_nonspanning_behind_quick(self):
        rows = []
        for i in range(30):
            rows.append(_raw_feature_row(locus_id="1-%d-%d-AAA" % (100 + 10 * i, 105 + 10 * i),
                                         eh=10.0, true=12.0, motif_size=3,
                                         genotyping_branch="quick", spanning_at_called=10.0))
        for i in range(6):
            rows.append(_raw_feature_row(locus_id="2-%d-%d-CAG" % (100 + 10 * i, 105 + 10 * i),
                                         eh=60.0, true=80.0, motif_size=3,
                                         genotyping_branch="full", spanning_at_called=0.0))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "S.parquet")
            pd.DataFrame(rows).to_parquet(path)
            capped = heldout._load_sampled_for_eval(path, set(rows[0].keys()), 10)
        counts = capped["genotyping_regime"].value_counts().to_dict()
        self.assertEqual(counts["quick"], 10)
        self.assertEqual(counts["full_nonspanning"], 6)

    def test_a_parquet_whose_regimes_all_fit_under_the_cap_is_read_whole(self):
        rows = ([_raw_feature_row(locus_id="1-%d-%d-AAA" % (100 + 10 * i, 105 + 10 * i), eh=10.0, true=12.0,
                                  motif_size=3, genotyping_branch="quick", spanning_at_called=10.0)
                 for i in range(30)]
                + [_raw_feature_row(locus_id="2-%d-%d-CAG" % (100 + 10 * i, 105 + 10 * i), eh=60.0, true=80.0,
                                    motif_size=3, genotyping_branch="full", spanning_at_called=0.0)
                   for i in range(6)])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "S.parquet")
            pd.DataFrame(rows).to_parquet(path)
            # 36 rows, more than the cap, but no regime has more than 30.
            capped = heldout._load_sampled_for_eval(path, set(rows[0].keys()), 30)
            whole, _ = dataset.label_and_filter(pd.read_parquet(path), keep_hom_twin_true=True)
        pd.testing.assert_frame_equal(capped, whole[capped.columns])

    def test_diploid_companion_mae_accounts_for_both_alleles_of_hom_call(self):
        # Hom 10/10 call on het 10/50 truth: relabeled row has true=50, hom_twin_true=10.
        # Applying LCF=0.2 (pOk=0.1) shifts both copies to 50/50 -> 1-row gated error is 0,
        # but true 2-allele diploid error is (|50-50| + |10-50|)/2 = 20.0 (same as raw (40+0)/2 = 20.0).
        acc = heldout._new_acc()
        sub = pd.DataFrame({"locus_id": ["1-1-2-AAA"], "eh": [10.0], "true": [50.0], "hom_twin_true": [10.0],
                            "motif_size": [3.0], "dir_code": [features.TOO_SHORT]})
        lcf = np.array([0.2])
        proba = np.array([[0.1, 0.0, 0.9]])
        heldout._accumulate_predictions(acc, sub, lcf, proba, "S1")
        fin = heldout._finalize(acc, 1)
        self.assertAlmostEqual(fin["mae_raw"], 40.0)
        self.assertAlmostEqual(fin["mae_gated"], 0.0)
        self.assertEqual(fin["diploid_n"], 2)
        self.assertAlmostEqual(fin["diploid_mae_raw"], 20.0)
        self.assertAlmostEqual(fin["diploid_mae_gated"], 20.0)
        self.assertAlmostEqual(fin["diploid_dist_reduction"], 0.0)


class MainTest(unittest.TestCase):
    def test_a_missing_model_is_refused_before_any_sample_is_built(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch("sys.argv", ["heldout.py", "--data-dir", d, "--model", os.path.join(d, "missing.json.gz")]), \
             mock.patch.object(heldout, "build_sample", side_effect=AssertionError("should not build")), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            heldout.main()

    def _write_handoff_fixed_parquet(self, d, sample):
        os.makedirs(os.path.join(d, "real_43"), exist_ok=True)
        path = os.path.join(d, "real_43", "%s.parquet" % sample)
        open(path, "w").close()
        open(path + dataset.HOMOPOLYMER_HANDOFF_FIX_SUMMARY_SUFFIX, "w").close()
        return path

    def test_handoff_fixed_parquets_are_evaluated_without_a_build(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._write_handoff_fixed_parquet(d, "HG00438")
            model_path = os.path.join(d, "m.json.gz")
            open(model_path, "w").close()
            with mock.patch("sys.argv", ["heldout.py", "--data-dir", d, "--model", model_path,
                                         "--samples", "HG00438"]), \
                 mock.patch.object(heldout, "build_sample", side_effect=AssertionError("should not build")), \
                 mock.patch.object(heldout, "run_eval") as run_eval:
                heldout.main()
            self.assertEqual(run_eval.call_args[0][0], [path])

    def test_a_plain_build_of_handoff_fixed_parquets_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_handoff_fixed_parquet(d, "HG00438")
            with mock.patch("sys.argv", ["heldout.py", "--data-dir", d, "--build-only", "--samples", "HG00438"]), \
                 mock.patch.object(heldout, "build_sample", side_effect=AssertionError("should not build")), \
                 mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                heldout.main()

    def test_the_default_data_dir_is_the_held_out_tree_train_model_sh_scores(self):
        with open(os.path.join(heldout.HERE, "train_model.sh")) as f:
            line = next(line for line in f if line.startswith("HELDOUT_DATA_DIR="))
        self.assertEqual(line.strip(), 'HELDOUT_DATA_DIR="${HELDOUT_DATA_DIR:-$HERE/%s}"'
                         % os.path.relpath(heldout.DEFAULT_HELDOUT_DATA_DIR, heldout.HERE))


if __name__ == "__main__":
    unittest.main()
