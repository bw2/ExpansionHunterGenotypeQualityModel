"""Tests for features: tolerance tiers, direction codes, genotyping_regime routing, engineered cols, labels."""

import os
import re
import tempfile
import unittest

import numpy as np
import pandas as pd

import dataset
import eh_json
import features

# The C++ side's copy of the feature-name lists (gq::featureNamesForGenotypingRegime).
CPP_FEATURES_SOURCE = os.path.join(
    dataset.EXPANSIONHUNTER_BW2_REPO, "ehunter", "genotype_quality", "GenotypeQualityFeatures.cpp")


def _cpp_feature_names(source):
    """Parses ``featureNamesForGenotypingRegime``'s two name lists out of the C++ source text.

    Returns:
        ``(quick_names, full_names)`` in declaration order. ``full`` is built in the C++ as ``quick``
        plus ``push_back``ed names, so it is reassembled the same way here.
    """
    quick_block = re.search(r"std::vector<std::string>\s+quick\s*=\s*\{(.*?)\};", source, re.S)
    full_block = re.search(r"std::vector<std::string>\s+full\s*=\s*\[\]\s*\{(.*?)\}\(\);", source, re.S)
    assert quick_block and full_block, "could not locate the C++ feature-name lists"
    quick = re.findall(r'"([^"]*)"', quick_block.group(1))
    return quick, quick + re.findall(r'names\.push_back\("([^"]*)"\)', full_block.group(1))


class TolRepeatsTest(unittest.TestCase):
    def test_tiers(self):
        # boundaries: <50->0, [50,120]->1, (120,270)->2, [270,600)->4, >=600->8
        bp = np.array([0, 49, 50, 120, 121, 269, 270, 599, 600, 1000])
        self.assertEqual(list(features.tol_repeats(bp)), [0, 0, 1, 1, 2, 2, 4, 4, 8, 8])


class DirectionCodesTest(unittest.TestCase):
    def test_ok_long_short(self):
        eh = np.array([10, 14, 6, 12])
        true = np.array([10, 10, 10, 10])
        tol = np.array([0, 1, 1, 1])
        # dr = 0,+4,-4,+2 ; tol = 0,1,1,1 -> OK, TOO_LONG, TOO_SHORT, TOO_LONG
        self.assertEqual(list(features.direction_codes(eh, true, tol)),
                         [features.OK, features.TOO_LONG, features.TOO_SHORT, features.TOO_LONG])

    def test_against_truth_uses_the_tolerance_of_the_rounded_truth_allele_size(self):
        # 3 x round(16.6) = 51 bp -> 1 repeat of tolerance (16.6 x 3 = 49.8 bp would give none); 6 x 11 = 66 bp -> 1.
        # A motif-size Series is used by position, whatever its index.
        codes = features.direction_codes_against_truth(np.array([18.0, 12.0, 13.0]), np.array([16.6, 11.0, 11.0]),
                                                        pd.Series([3, 6, 6], index=[7, 8, 9]))
        self.assertEqual(list(codes), [features.OK, features.OK, features.TOO_LONG])


class GenotypingRegimeOfTest(unittest.TestCase):
    def test_routing(self):
        branch = np.array(["quick", "full", "full"], dtype=object)
        span = np.array([5.0, 2.0, 0.0])
        self.assertEqual(list(features.genotyping_regime_of(branch, span)),
                         [features.GENOTYPING_REGIME_QUICK, features.GENOTYPING_REGIME_FULL_SPANNING,
                          features.GENOTYPING_REGIME_FULL_NONSPANNING])

    def test_nan_spanning_is_nonspanning(self):
        self.assertEqual(features.genotyping_regime_of(np.array(["full"], dtype=object),
                                            np.array([np.nan]))[0],
                         features.GENOTYPING_REGIME_FULL_NONSPANNING)


class EngineeredTest(unittest.TestCase):
    def test_values_and_missing_fill(self):
        df = pd.DataFrame({"eh": [10, 10], "ci_start": [8, np.nan], "ci_end": [14, 20],
                           "ci_width": [6, np.nan]})
        out, _ = features.build_matrix(df, "quick", names=["ci_asymmetry", "ci_over_eh"])
        # row0: ((14-10)-(10-8))/(6+1) = 2/7 ; ci_over_eh = 6/11
        self.assertAlmostEqual(out["ci_asymmetry"].iloc[0], 2.0 / 7.0)
        self.assertAlmostEqual(out["ci_over_eh"].iloc[0], 6.0 / 11.0)
        # row1: ci inputs missing -> 0
        self.assertEqual(out["ci_asymmetry"].iloc[1], 0.0)
        self.assertEqual(out["ci_over_eh"].iloc[1], 0.0)


class BuildMatrixTest(unittest.TestCase):
    def _raw_row(self):
        row = {c: 1.0 for c in features.raw_columns_needed(features.FULL_FEATURES)}
        row.update({"ci_start": 1.0, "ci_end": 3.0})
        return pd.DataFrame([row])

    def test_full_order_and_count(self):
        X, names = features.build_matrix(self._raw_row(), "full")
        self.assertEqual(names, features.FULL_FEATURES)
        self.assertEqual(list(X.columns), features.FULL_FEATURES)

    def test_quick_order(self):
        _, names = features.build_matrix(self._raw_row(), "quick")
        self.assertEqual(names, features.QUICK_FEATURES)

    def test_bad_branch(self):
        with self.assertRaises(ValueError):
            features.build_matrix(self._raw_row(), "fast")


class MissingFeatureColumnsTest(unittest.TestCase):
    def _write(self, path, columns):
        pd.DataFrame({c: [1.0] for c in columns}).to_parquet(path, index=False)

    def test_reports_a_missing_raw_input_of_an_engineered_feature(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.parquet")
            self._write(path, [c for c in features.raw_columns_needed(features.FULL_FEATURES)
                               if c not in ("ci_start", "ci_end")])
            self.assertEqual(features.missing_feature_columns([path]), {path: ["ci_end", "ci_start"]})

    def test_model_requesting_only_an_engineered_feature_needs_its_raw_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.parquet")
            self._write(path, ["eh", "ci_width"])
            self.assertEqual(features.missing_feature_columns([path], ["ci_over_eh"]), {})
            self.assertEqual(features.missing_feature_columns([path], ["ci_asymmetry"]),
                             {path: ["ci_end", "ci_start"]})


class FeatureContractTest(unittest.TestCase):
    def test_full_is_quick_plus_full_only_features(self):
        self.assertEqual(features.FULL_FEATURES,
                         features.QUICK_FEATURES
                         + ["hq_unamb_total", "left_flank_norm_depth", "right_flank_norm_depth",
                            "inrepeat_total", "flank_norm_depth_diff", "min_flank_norm_depth",
                            "inrepeat_over_cov", "inrepeat_frac"])

    def test_names_match_the_cpp_assembler(self):
        # The C++ consumer keeps its own copy of this list in GenotypeQualityFeatures.cpp
        # (featureNamesForGenotypingRegime) and nothing reads features.py from there, so a rename or
        # reorder on one side would otherwise go unnoticed until a retrained model was deployed and
        # GenotypeQualityAnnotator.cpp threw "requires feature 'x' that ExpansionHunter does not
        # produce". Spelling the names out here forces any edit to features.py to be a deliberate,
        # mirrored one. Counts are covered too, since an added/removed name changes the list.
        self.assertEqual(features.QUICK_FEATURES, [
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
            "het_gap", "het_gap_bp",
            "eh_minus_spanning_mode_naive", "spanning_mode_naive_support",
            "called_bp", "eh_minus_ref_bp", "log_eh_over_ref",
            "depth_over_cov", "spanning_over_cov", "flanking_over_cov",
            "hq_over_cov", "hq_over_depth",
            "spanning_below_called", "spanning_above_frac", "flanking_above_frac",
        ], "feature list changed -- mirror it in GenotypeQualityFeatures.cpp's "
           "featureNamesForGenotypingRegime and GenotypeQualityFeaturesTest.cpp, then update this list")

    @unittest.skipUnless(os.path.exists(CPP_FEATURES_SOURCE),
                         "no local ExpansionHunter-bw2 checkout at %s" % CPP_FEATURES_SOURCE)
    def test_names_match_the_cpp_source_on_disk(self):
        # The literal above only proves features.py and this file agree; both can be edited together
        # while GenotypeQualityFeatures.cpp is left behind. This reads the C++ list itself, so the
        # two repos are checked against each other whenever the checkout is present. (In CI, where
        # it is not, the test skips and the literal above is the remaining guard.)
        with open(CPP_FEATURES_SOURCE) as f:
            cpp_quick, cpp_full = _cpp_feature_names(f.read())
        message = ("features.py and %s disagree -- the model's feature_names are resolved by name at "
                   "load time, so a model trained under this contract would be rejected by that "
                   "binary with 'requires feature ... that ExpansionHunter does not produce'"
                   % CPP_FEATURES_SOURCE)
        self.assertEqual(features.QUICK_FEATURES, cpp_quick, message)
        self.assertEqual(features.FULL_FEATURES, cpp_full, message)

    def test_every_feature_is_emitted_by_the_extractor(self):
        # build_matrix asserts on the columns at fit/apply time; catching it here instead means a
        # feature added to the list without a matching eh_json column fails fast, not after a rebuild.
        row = next(iter(eh_json.extract_rows(
            {"LocusResults": {"x": {
                "LocusId": "1-1000-1030-CAG", "Coverage": 30.0,
                "Variants": {"L": {
                    "RepeatUnit": "CAG", "ReferenceRegion": "chr1:1000-1030", "Genotype": "20/97",
                    "GenotypeConfidenceInterval": "20-20/90-105",
                    "CountsOfSpanningReads": "(20, 8)", "CountsOfFlankingReads": "(98, 2)",
                    "CountsOfHighQualityUnambiguousReads": "(20, 6)"}}}}}, sample_id="S")))
        # build_matrix computes engineered features from their raw inputs, so those must be emitted.
        self.assertEqual([c for c in features.raw_columns_needed(features.FULL_FEATURES)
                          if c not in row], [])

    def test_every_engineered_feature_is_computed_from_its_declared_raw_inputs_alone(self):
        for name in features.ENGINEERED_FEATURES:
            df = pd.DataFrame({c: [2.0] for c in features._ENGINEERED_DEPS[name]})
            X, _ = features.build_matrix(df, "full", names=[name])  # a KeyError means an undeclared input
            self.assertEqual(list(X.columns), [name])

    def test_names_are_unique(self):
        self.assertEqual(len(set(features.FULL_FEATURES)), len(features.FULL_FEATURES))

    def test_every_feature_is_documented(self):
        # The report's glossary renders FEATURE_DEFINITIONS; a feature added without one shows blank.
        self.assertEqual([f for f in features.FULL_FEATURES if f not in features.FEATURE_DEFINITIONS], [])


class AddLabelsTest(unittest.TestCase):
    def test_labels(self):
        df = pd.DataFrame({"eh": [10.0, 30.0], "true": [10.0, 10.0], "motif_size": [3, 3],
                           "genotyping_branch": ["quick", "full"], "spanning_at_called": [4, 0]})
        features.add_labels(df)
        self.assertAlmostEqual(df["t"].iloc[0], 0.0)
        self.assertAlmostEqual(df["t"].iloc[1], np.log(3.0))  # eh/true = 30/10 = 3
        # allele_bp = 3 * round(10) = 30 -> tol 0 -> eh==true OK ; row1 dr=+20 -> TOO_LONG
        self.assertEqual(df["dir_code"].iloc[0], features.OK)
        self.assertEqual(df["direction"].iloc[1], "TOO_LONG")
        self.assertEqual(df["genotyping_regime"].iloc[0], features.GENOTYPING_REGIME_QUICK)
        self.assertEqual(df["genotyping_regime"].iloc[1], features.GENOTYPING_REGIME_FULL_NONSPANNING)


class MotifSizeCategoryTest(unittest.TestCase):
    def test_each_motif_size_gets_its_category(self):
        sizes = np.array([1, 2, 3, 4, 5, 6, 7, 15, 16, 24, 25, 60], dtype=float)
        self.assertEqual([features.MOTIF_SIZE_CATEGORY_LABELS[i] for i in features.motif_size_category(sizes)],
                         ["1", "2", "3", "4", "5", "6", "7-15", "7-15", "16-24", "16-24", "25+", "25+"])


if __name__ == "__main__":
    unittest.main()
