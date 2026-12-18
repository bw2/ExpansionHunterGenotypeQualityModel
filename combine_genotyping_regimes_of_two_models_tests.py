import unittest

import combine_genotyping_regimes_of_two_models as combine


def _model(tag, feature_names=("a", "b"), format_version=2):
    return {"format_version": format_version, "feature_names": list(feature_names),
            "genotyping_regimes": {"quick": {"from": tag}, "full_spanning": {"from": tag},
                                   "full_nonspanning": {"from": tag}}}


class CombineGenotypingRegimesTest(unittest.TestCase):

    def test_takes_quick_from_one_model_and_everything_else_from_the_other(self):
        combined = combine.combine_genotyping_regimes(_model("quick source"), _model("full source"))
        self.assertEqual(combined["genotyping_regimes"], {"quick": {"from": "quick source"},
                                                          "full_spanning": {"from": "full source"},
                                                          "full_nonspanning": {"from": "full source"}})
        self.assertEqual(list(combined), ["format_version", "feature_names", "genotyping_regimes"])
        self.assertEqual(list(combined["genotyping_regimes"]), ["quick", "full_spanning", "full_nonspanning"])

    def test_leaves_the_input_models_unchanged(self):
        first_model, second_model = _model("quick source"), _model("full source")
        combine.combine_genotyping_regimes(first_model, second_model)
        self.assertEqual(second_model, _model("full source"))
        self.assertEqual(first_model, _model("quick source"))

    def test_refuses_models_with_different_feature_names_or_format_versions(self):
        with self.assertRaisesRegex(ValueError, "feature_names"):
            combine.combine_genotyping_regimes(_model("q", feature_names=("a", "c")), _model("f"))
        with self.assertRaisesRegex(ValueError, "format_version"):
            combine.combine_genotyping_regimes(_model("q", format_version=3), _model("f"))

    def test_refuses_a_model_with_unexpected_keys(self):
        model_with_extra_key = dict(_model("q"), extra=1)
        with self.assertRaisesRegex(ValueError, "unexpected model keys"):
            combine.combine_genotyping_regimes(model_with_extra_key, _model("f"))
        with self.assertRaisesRegex(ValueError, "unexpected model keys"):
            combine.combine_genotyping_regimes(_model("q"), model_with_extra_key)

    def test_carries_each_regimes_training_provenance_from_the_model_it_comes_from(self):
        first_model = dict(_model("quick source"), training_provenance={
            r: {"command": "first"} for r in ("quick", "full_spanning", "full_nonspanning")})
        second_model = dict(_model("full source"), training_provenance={"full_nonspanning": {"command": "second"}})
        combined = combine.combine_genotyping_regimes(first_model, second_model)
        self.assertEqual(combined["training_provenance"],
                         {"quick": {"command": "first"}, "full_nonspanning": {"command": "second"}})

    def test_omits_training_provenance_when_neither_model_has_any(self):
        self.assertNotIn("training_provenance",
                         combine.combine_genotyping_regimes(_model("quick source"), _model("full source")))

    def test_combines_partial_regime_models_in_canonical_order(self):
        quick_only = {"format_version": 2, "feature_names": ["a", "b"],
                      "genotyping_regimes": {"quick": {"from": "quick source"}}}
        full_only = {"format_version": 2, "feature_names": ["a", "b"],
                     "genotyping_regimes": {"full_spanning": {"from": "full source"},
                                            "full_nonspanning": {"from": "full source"}}}
        combined = combine.combine_genotyping_regimes(quick_only, full_only)
        self.assertEqual(combined, _model("full source") | {
            "genotyping_regimes": {"quick": {"from": "quick source"},
                                   "full_spanning": {"from": "full source"},
                                   "full_nonspanning": {"from": "full source"}}})
        self.assertEqual(list(combined["genotyping_regimes"]), ["quick", "full_spanning", "full_nonspanning"])

    def test_refuses_models_missing_required_regimes(self):
        no_quick = {"format_version": 2, "feature_names": ["a", "b"],
                    "genotyping_regimes": {"full_spanning": {"from": "q"}}}
        no_full = {"format_version": 2, "feature_names": ["a", "b"],
                   "genotyping_regimes": {"quick": {"from": "f"}}}
        with self.assertRaisesRegex(ValueError, "quick"):
            combine.combine_genotyping_regimes(no_quick, _model("f"))
        with self.assertRaisesRegex(ValueError, "full_spanning"):
            combine.combine_genotyping_regimes(_model("q"), no_full)

    def test_can_take_quick_and_full_spanning_from_first_model(self):
        all_loci_model = {"format_version": 3, "feature_names": ["a", "b"],
                          "genotyping_regimes": {"quick": {"from": "all_loci"},
                                                 "full_spanning": {"from": "all_loci"}}}
        variant_only_model = {"format_version": 3, "feature_names": ["a", "b"],
                              "genotyping_regimes": {"full_nonspanning": {"from": "variant_loci"}}}
        combined = combine.combine_genotyping_regimes(
            all_loci_model, variant_only_model, regimes_from_first_model=("quick", "full_spanning"))
        self.assertEqual(combined["genotyping_regimes"], {
            "quick": {"from": "all_loci"},
            "full_spanning": {"from": "all_loci"},
            "full_nonspanning": {"from": "variant_loci"},
        })
        self.assertEqual(list(combined["genotyping_regimes"]), ["quick", "full_spanning", "full_nonspanning"])

if __name__ == "__main__":
    unittest.main()
