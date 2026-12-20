"""Tests for accuracy_by_size.py's prediction-sharing rule.

``categorize_parquet`` itself needs a real parquet plus a real exported model, so it is exercised
end to end by the report pipeline, apart from one tiny parquet scored with the model's predictions
mocked. What IS unit-tested is the rule that decides
which alleles get a model prediction: ExpansionHunter makes one prediction per allele it scores
(one for a whole homozygous call), while this report keeps both genotype copies for its truth join,
so a copy without its own quality metrics must inherit its twin's prediction rather than getting an
independently-scored one the deployed binary would never emit.
"""

import os
import tempfile
import unittest
from unittest import mock

import matplotlib.figure
import numpy as np
import pandas as pd

import accuracy_by_size as A


def _accumulate(cat):
    """Returns ``accumulate_all_bin_counts``' slices of ``cat``; a corrected variant without its own columns
    takes the raw ones."""
    acc = A.empty_bin_counts()
    for key, _, _, gate in A.CORRECTION_VARIANTS:
        if gate is not None and "category__" + key not in cat.columns:
            cat = cat.assign(**{"category__" + key: cat["category"], "pok__" + key: cat["pok"]})
    A.accumulate_all_bin_counts(cat, acc)
    return acc


def _reference_bin_counts(cat, category_col, homopolymer, purity_min=None, pok_stratum=None):
    """A row-by-row tally of one ``accumulate_all_bin_counts`` slice, as the test oracle."""
    nb = len(A.X_LABELS)
    out = {"counts": {c: [0] * nb for c in A.CATEGORIES}, "alleles_per_bin": [0] * nb, "same": 0, "total": 0,
           "loci": set()}
    pok_col = "pok__" + category_col[len("category__"):] if category_col.startswith("category__") else "pok"
    for row in cat.to_dict("records"):
        pok = row[pok_col]
        if ((row["motif"] == 1) != homopolymer or row[category_col] is None
                or (purity_min is not None and not row["purity"] > purity_min)
                or (pok_stratum is not None and not (pok < pok_stratum[1] if pok_stratum[0] == "lt"
                                                     else pok >= pok_stratum[1]))):
            continue
        out["counts"][row[category_col]][row["xbin"]] += 1
        out["alleles_per_bin"][row["xbin"]] += 1
        out["same"] += row[category_col] == "Same"
        out["total"] += 1
        out["loci"].add(row["locus"])
    return out


class CorrectedCategoryTest(unittest.TestCase):
    def test_correcting_one_allele_changes_its_ungated_partners_category(self):
        # Reference 7 repeats, truth 9/9, raw call 5/7. Correcting only the 5 to 7 makes the locus
        # homozygous-reference, so the UNGATED 7 must move from Het Ref to Hom Ref with it; this is why
        # categorize_parquet takes the recomputed category for every applied row, not just gated ones.
        raw, ref, true, drr_truth = np.array([5.0, 7.0]), np.full(2, 7.0), np.full(2, 9.0), np.full(2, 2.0)
        out, _ = A._corrected_category(raw, np.array([7.0, 7.0]), np.array([True, False]), ref, true,
                                       drr_truth, np.array([0, 0]))
        self.assertEqual(list(out), ["Called Hom Ref", "Called Hom Ref"])
        raw_cat = A.classify(raw - true, raw, drr_truth, raw - ref, raw == ref, np.array([False, False]))
        self.assertEqual(raw_cat[1], "Called Het Ref")


class TruthOrderSourceTest(unittest.TestCase):
    def test_reversed_corrected_calls_are_repaired_by_size(self):
        # Raw 10/18, truth 7/10; correcting the 18 to 6 gives 10/6, which matches the truth unphased.
        locus_codes = np.array([0, 0, 1, 1])
        calls = np.array([10.0, 6.0, 5.0, 9.0])
        true = np.array([7.0, 10.0, 5.0, 9.0])
        src = A._truth_order_source(calls, true, locus_codes)
        np.testing.assert_array_equal(calls[src], [6.0, 10.0, 5.0, 9.0])
        out, src = A._corrected_category(np.array([10.0, 18.0]), np.array([10.0, 6.0]), np.array([False, True]),
                                         np.full(2, 10.0), np.array([7.0, 10.0]), np.array([-3.0, 0.0]),
                                         np.array([0, 0]))
        self.assertEqual(list(out), ["Same", "Same"])
        pok = np.array([0.9, 0.1])  # each call's own pOk travels with it: the 6 (pOk 0.1) is now row 0
        np.testing.assert_array_equal(pok[src], [0.1, 0.9])

    def test_pok_strata_of_a_corrected_variant_use_its_own_pok_column(self):
        cat = pd.DataFrame({"motif": [3, 3], "purity": [1.0, 1.0], "xbin": [0, 0], "locus": ["L", "L"],
                            "category": ["Same", "Same"], "pok": [0.9, 0.1],
                            "category__p050": ["Same", "2"], "pok__p050": [0.1, 0.9]})
        lt = _accumulate(cat)[(False, "p050", "off", "lt050")]
        self.assertEqual(lt["total"], 1)
        self.assertEqual(sum(lt["counts"]["Same"]), 1)  # the row whose re-paired call has pOk 0.1

    def test_pok_strata_use_their_own_threshold(self):
        # One pOk between each pair of thresholds, plus one exactly at 0.3 to check the strict "<".
        cat = pd.DataFrame({"motif": [3] * 6, "purity": [1.0] * 6, "xbin": [0] * 6, "locus": list("ABCDEF"),
                            "category": ["Same"] * 6, "pok": [0.15, 0.25, 0.3, 0.35, 0.45, 0.6]})
        acc = _accumulate(cat)
        totals = {key: acc[(False, "raw", "off", key)]["total"] for key, _, _ in A.POK_VARIANTS}
        self.assertEqual(totals, {"all": 6, "lt020": 1, "lt030": 2, "lt040": 4, "lt050": 5, "ge050": 1})


class LociCohortTest(unittest.TestCase):
    def test_whole_loci_are_kept_together_within_the_cap(self):
        locus = np.array(["A", "A", "B", "B", "C", "C", "D"], dtype=object)
        scoreable = np.array([True, True, True, False, True, True, False])  # D is a no-call locus
        cohort = A._loci_cohort(locus, scoreable, 3)
        for loc in set(locus):  # a locus is in or out as a whole
            self.assertEqual(len(set(cohort[locus == loc])), 1)
        self.assertLessEqual(int((cohort & scoreable).sum()), 3)
        np.testing.assert_array_equal(cohort, A._loci_cohort(locus, scoreable, 3))

    def test_no_cap_keeps_everything(self):
        locus = np.array(["A", "B"], dtype=object)
        self.assertTrue(A._loci_cohort(locus, np.array([True, True]), None).all())
        self.assertTrue(A._loci_cohort(locus, np.array([True, True]), 5).all())


def _frame(locus_ids, ehs):
    return pd.DataFrame({"locus_id": locus_ids, "eh": ehs})


class SharePredictionsWithinLocusTest(unittest.TestCase):
    def test_duplicate_copy_inherits_its_twins_prediction(self):
        df = _frame(["L1", "L1", "L2"], [20.0, 20.0, 15.0])
        lcf, pok, ns = A._share_predictions_within_locus(
            df,
            scoreable=np.array([True, False, True]),
            called=np.array([True, True, True]),
            lcf=np.array([1.25, np.nan, 0.9]),
            pok=np.array([0.3, np.nan, 0.8]),
            non_spanning=np.array([True, False, False]))
        np.testing.assert_allclose(lcf, [1.25, 1.25, 0.9])
        np.testing.assert_allclose(pok, [0.3, 0.3, 0.8])
        np.testing.assert_array_equal(ns, [True, True, False])

    def test_a_different_call_at_the_same_locus_does_not_inherit(self):
        # Only genotype copies of the SAME call share a prediction; a het locus has two real alleles,
        # each of which ExpansionHunter scores on its own.
        df = _frame(["L1", "L1"], [20.0, 97.0])
        lcf, pok, _ = A._share_predictions_within_locus(
            df,
            scoreable=np.array([True, False]),
            called=np.array([True, True]),
            lcf=np.array([1.25, np.nan]),
            pok=np.array([0.3, np.nan]),
            non_spanning=np.zeros(2, dtype=bool))
        self.assertTrue(np.isnan(pok[1]))
        self.assertTrue(np.isnan(lcf[1]))

    def test_parquet_scores_only_the_copy_with_its_own_metrics_and_shares_its_prediction(self):
        # categorize_parquet scores only the copy of a homozygous call that carries its own quality metrics, and
        # its twin inherits that one prediction.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "S.parquet")
            pd.DataFrame({"locus_id": ["L1", "L1"], "eh": [20.0, 20.0], "true": [20.0, 21.0],
                          "num_repeats_in_reference": [10.0, 10.0], "motif_size": [3.0, 3.0], "purity": [1.0, 1.0],
                          "genotyping_branch": ["quick", "quick"], "spanning_at_called": [1.0, 1.0],
                          "has_own_quality_metrics": [True, False]}).to_parquet(path)
            compiled = {"declared": {"quick": []}, "regimes": {"quick": (None, "quick", [])}}
            with mock.patch("features.build_matrix",
                            side_effect=lambda df, branch, names: (np.zeros((len(df), 0)), None)), \
                    mock.patch("model.predict_lcf_and_proba_json",
                               return_value=(np.array([1.25]), np.array([[0.3, 0.4, 0.3]]))) as predict:
                out = A.categorize_parquet(path, None, compiled_model=compiled)
        self.assertEqual(len(predict.call_args[0][1]), 1)
        np.testing.assert_allclose(out["pok"], [0.3, 0.3])

    def test_uncalled_row_never_inherits(self):
        # A no-call allele has no eh to correct; it must stay out of the corrected panels.
        df = _frame(["L1", "L1"], [20.0, np.nan])
        _, pok, _ = A._share_predictions_within_locus(
            df,
            scoreable=np.array([True, False]),
            called=np.array([True, False]),
            lcf=np.array([1.25, np.nan]),
            pok=np.array([0.3, np.nan]),
            non_spanning=np.zeros(2, dtype=bool))
        self.assertTrue(np.isnan(pok[1]))

    def test_scoreable_row_without_a_prediction_is_not_filled_in(self):
        # A scoreable row without a prediction must stay NaN (left uncorrected in the corrected panels and
        # dropped only from their pOk-filtered subsets) rather than borrowing a neighbour's prediction.
        df = _frame(["L1", "L1"], [20.0, 20.0])
        _, pok, _ = A._share_predictions_within_locus(
            df,
            scoreable=np.array([True, True]),
            called=np.array([True, True]),
            lcf=np.array([1.25, np.nan]),
            pok=np.array([0.3, np.nan]),
            non_spanning=np.zeros(2, dtype=bool))
        self.assertTrue(np.isnan(pok[1]))


class ReferenceRepeatsTest(unittest.TestCase):
    def test_prefers_integer_truth_reference_repeats_and_floors_fallback(self):
        df = pd.DataFrame({
            "num_repeats_in_reference": [16.25, 37.75, 8.5],
            "truth_reference_repeats": [16.0, np.nan, 8.0],
        })
        np.testing.assert_array_equal(A._reference_repeats(df), [16.0, 37.0, 8.0])

    def test_without_truth_reference_repeats_floors_fractional_values(self):
        df = pd.DataFrame({"num_repeats_in_reference": [16.25, 37.75, 8.5]})
        np.testing.assert_array_equal(A._reference_repeats(df), [16.0, 37.0, 8.0])


class XbinTest(unittest.TestCase):
    def test_a_missing_size_is_in_no_bin(self):
        np.testing.assert_array_equal(A.xbin(np.array([np.nan, np.inf, 0.0, 40.0, -40.0])),
                                      [-1, -1, A.X_LABELS.index("0"), len(A.X_LABELS) - 1, 0])

    def test_rows_in_no_bin_are_left_out_of_every_slice(self):
        cat = pd.DataFrame({"motif": [3, 3], "purity": [1.0, 1.0], "xbin": A.xbin(np.array([np.nan, 0.0])),
                            "locus": ["L", "M"], "category": ["Same", "Same"], "pok": [np.nan, np.nan]})
        got = _accumulate(cat)[(False, "raw", "off", "all")]
        self.assertEqual(got["total"], 1)
        self.assertEqual(got["loci"], {"M"})
        self.assertEqual(got["alleles_per_bin"][-1], 0)


class AccumulateAllBinCountsTest(unittest.TestCase):
    def test_matches_a_row_by_row_tally_of_every_slice(self):
        rng = np.random.default_rng(7)
        n = 500
        cats = list(A.CATEGORIES) + [None]
        df = pd.DataFrame({
            "motif": rng.choice([1.0, 2.0, 3.0, 6.0], size=n),
            "purity": rng.choice([0.8, 0.96, 1.0, np.nan], size=n),
            "xbin": rng.integers(0, len(A.X_LABELS), size=n),
            "locus": ["L%d" % i for i in rng.integers(0, 80, size=n)],
            "category": rng.choice(cats, size=n),
            "pok": rng.choice([0.1, 0.25, 0.35, 0.45, 0.7, np.nan], size=n),
        })
        for key, _, _, gate in A.CORRECTION_VARIANTS:
            if gate is not None:
                df["category__" + key] = rng.choice(cats, size=n)
                df["pok__" + key] = rng.choice([0.1, 0.25, 0.35, 0.45, 0.7, np.nan], size=n)

        variants = [(key, "category" if gate is None else "category__" + key)
                    for key, _, _, gate in A.CORRECTION_VARIANTS]
        acc = _accumulate(df)

        for h in (False, True):
            for vk, col in variants:
                for pk, _, pmin in A.PURITY_VARIANTS:
                    for kk, _, mode in A.POK_VARIANTS:
                        ref = _reference_bin_counts(df, col, h, purity_min=pmin, pok_stratum=mode)
                        got = acc[(h, vk, pk, kk)]
                        self.assertEqual(got["same"], ref["same"])
                        self.assertEqual(got["total"], ref["total"])
                        self.assertEqual(got["loci"], ref["loci"])
                        self.assertEqual(got["alleles_per_bin"].tolist(), ref["alleles_per_bin"])
                        for c in A.CATEGORIES:
                            self.assertEqual(got["counts"][c].tolist(), ref["counts"][c])



class PlotAccuracyBySizeTest(unittest.TestCase):
    def test_the_title_counts_one_repeat_misses_as_same_not_as_exactly_right(self):
        # Reference 10, truth 7/10 called 6/10: the 6 misses by one repeat and the 10 is a reference call at the
        # reference-sized truth allele, yet classify calls both alleles "Same".
        true, calls = np.array([7.0, 10.0]), np.array([6.0, 10.0])
        cat = pd.DataFrame({"motif": [3, 3], "purity": [1.0, 1.0], "xbin": A.xbin(true - 10),
                            "locus": ["L", "L"], "pok": [np.nan, np.nan],
                            "category": A.classify(calls - true, calls, true - 10, calls - 10, calls == 10,
                                                   np.array([False, False]))})
        data = dict(_accumulate(cat)[(False, "raw", "off", "all")], total_loci=1)
        self.assertEqual(data["same"], 2)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(matplotlib.figure.Figure, "suptitle", autospec=True) as suptitle:
            A.plot_accuracy_by_size(data, os.path.join(d, "p.png"), "EH", "HG002", "non-homopolymer")
        title = suptitle.call_args[0][1]
        self.assertNotIn("exactly right", title)
        self.assertIn("got 2 out of 2 alleles (100.0%) \"Same\": within 1 repeat", title)
        self.assertIn("neither a reference call at a non-reference truth nor in the wrong direction", title)

    def test_the_title_says_a_reference_call_one_repeat_off_is_not_same(self):
        # Reference 9, truth 10/10, called 9/10: the reference call one repeat off is Called Het Ref, not Same.
        true, calls = np.array([10.0, 10.0]), np.array([9.0, 10.0])
        cat = pd.DataFrame({"motif": [3, 3], "purity": [1.0, 1.0], "xbin": A.xbin(true - 9),
                            "locus": ["L", "L"], "pok": [np.nan, np.nan],
                            "category": A.classify(calls - true, calls, true - 9, calls - 9, calls == 9,
                                                   np.array([False, False]))})
        self.assertEqual(list(cat["category"]), ["Called Het Ref", "Same"])
        data = dict(_accumulate(cat)[(False, "raw", "off", "all")], total_loci=1)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(matplotlib.figure.Figure, "suptitle", autospec=True) as suptitle:
            A.plot_accuracy_by_size(data, os.path.join(d, "p.png"), "EH", "HG002", "non-homopolymer")
        title = suptitle.call_args[0][1]
        self.assertIn("got 1 out of 2 alleles (50.0%) \"Same\"", title)
        self.assertIn("neither a reference call at a non-reference truth nor in the wrong direction", title)


if __name__ == "__main__":
    unittest.main()
