"""Tests for report.py's non-plotting logic: fold partitioning, table/HTML string builders, pill
switchers, and the fully-wired ``render_html`` output.

Plot-rendering functions (matplotlib figures) are mostly not covered here -- they have no meaningful
assertions beyond "a PNG got written", which would just re-test matplotlib itself. Only plots with edge cases
(empty genotyping regimes, missing rankings, bin boundaries) are tested.
"""

import base64
import contextlib
import datetime
import io
import json
import os
import tempfile
import unittest

import numpy as np

import accuracy_by_size as ABS
import eh_json
import features
import report as R


def _write_png(path):
    """Writes a tiny real PNG; ``_img`` decodes and re-encodes it, so it must be a valid image."""
    from PIL import Image
    Image.new("RGB", (4, 3), (10, 20, 30)).save(path, format="PNG")


class MakeFoldsTest(unittest.TestCase):
    def test_partitions_all_chroms_exactly_once(self):
        folds = R.make_folds(n_folds=5, n_calib=2, seed=R.SEED)
        self.assertEqual(len(folds), 5)
        seen_test = []
        for f in folds:
            groups = [set(f[k]) for k in ("train", "calib", "test")]
            for a in range(len(groups)):
                for b in range(a + 1, len(groups)):
                    self.assertEqual(set(), groups[a] & groups[b])
            self.assertEqual(len(f["calib"]), 2)
            self.assertEqual(sum(len(g) for g in groups), len(R.ALL_CHROMS))
            seen_test += f["test"]
        self.assertEqual(sorted(seen_test), sorted(R.ALL_CHROMS))

    def test_deterministic_given_seed(self):
        self.assertEqual(R.make_folds(seed=42), R.make_folds(seed=42))

    def test_different_seeds_differ(self):
        self.assertNotEqual(R.make_folds(seed=1), R.make_folds(seed=2))


class MotifBinTest(unittest.TestCase):
    def test_bin_edges(self):
        motif = [1, 2, 3, 4, 5, 6, 7, 24, 25, 100, 0, np.nan]
        self.assertEqual(list(R._motif_bin(motif)), [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, -1, -1])


class HoldoutResultsTest(unittest.TestCase):
    def _holdout(self):
        return {"genotyping_regimes": {
            features.GENOTYPING_REGIME_QUICK: {"n": 10, "mae_raw": 1.0, "mae_gated": 0.5,
                                               "homopolymer": {"n": 0}},
            features.GENOTYPING_REGIME_FULL_SPANNING: {"n": 0, "mae_raw": 0.0, "mae_gated": 0.0,
                                                        "homopolymer": {"n": 4, "mae_raw": 2.0, "mae_gated": 1.0}},
            features.GENOTYPING_REGIME_FULL_NONSPANNING: {"n": 5, "mae_raw": 3.0, "mae_gated": 2.0,
                                                           "homopolymer": {"n": 0}},
        }}

    def test_only_regimes_with_n_are_included(self):
        results = R._holdout_results(self._holdout())
        regimes = [r["genotyping_regime"] for r in results]
        self.assertEqual(regimes, [features.GENOTYPING_REGIME_QUICK, features.GENOTYPING_REGIME_FULL_NONSPANNING])

    def test_homopolymer_variant_reads_the_sub_dict(self):
        results = R._holdout_results(self._holdout(), homopolymer=True)
        self.assertEqual([r["genotyping_regime"] for r in results], [features.GENOTYPING_REGIME_FULL_SPANNING])
        self.assertEqual(results[0]["gated"]["mae_raw"], 2.0)


def _fake_results():
    """One metrics bundle per genotyping regime, shaped like ``evaluate_genotyping_regime``'s output."""
    out = []
    for i, regime in enumerate(features.GENOTYPING_REGIMES):
        out.append({
            "genotyping_regime": regime,
            "q": {"n": 100 + i, "mae_eh": 2.0, "mae_true": 1.0, "dist_reduction": 0.5,
                 "median_ae_eh": 1.5, "median_ae_true": 0.5, "eh_exact_match_rate": 0.4,
                 "exact_match_rate": 0.7},
            "direction": {"log_loss": 0.3, "too_long_auc": 0.9, "too_short_auc": 0.85, "ece": 0.02,
                         "p_ok_accuracy": 0.88, "confusion": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
            "importance": [("eh", 0.9, 0.01), ("depth", 0.5, 0.02)],
            "importance_direction": [("depth", 0.7, 0.03), ("eh", 0.2, 0.01)],
            "ablation": [{"k": 0, "feature": "(raw EH)", "mae": 2.0},
                         {"k": 1, "feature": "eh", "mae": 1.4}],
            "dir_ablation": [{"k": 0, "feature": "(class prior)", "log_loss": 1.0},
                             {"k": 1, "feature": "depth", "log_loss": 0.6}],
        })
    return out


class TableBuildersTest(unittest.TestCase):
    def test_feature_glossary_ranked_by_full_nonspanning_importance(self):
        # Only full_nonspanning ranks depth above eh, so the order shows which regime's ranking was read.
        results = [dict(r, importance=[("depth", 0.9, 0.01), ("eh", 0.5, 0.02)])
                   if r["genotyping_regime"] == features.GENOTYPING_REGIME_FULL_NONSPANNING else r
                   for r in _fake_results()]
        html = R._feature_glossary(results)
        self.assertIn("<td>#1</td><td><code>depth</code>", html)
        self.assertLess(html.index(">depth<"), html.index(">eh<"))  # #1 (depth) listed before #2 (eh)

    def test_feature_glossary_lists_every_current_feature_even_if_the_cache_is_short(self):
        # Every current feature gets a row even when the cached ranking predates it.
        html = R._feature_glossary(_fake_results())   # its ranking covers only eh + depth
        for feat in features.FULL_FEATURES:
            self.assertIn(">%s<" % feat, html, feat)
        self.assertIn("#-", html)                     # unranked features are marked, not dropped
        self.assertLess(html.index(">eh<"), html.index(">coverage<"))  # ranked ones still sort first

    def test_stale_cache_warning_names_the_missing_features(self):
        note = R._stale_contract_warning(_fake_results())
        self.assertIn("Stale cache", note)
        self.assertIn("coverage", note)

    def test_no_stale_warning_when_the_ranking_covers_the_contract(self):
        full = [(f, 1.0, 0.0) for f in features.FULL_FEATURES]
        quick = [(f, 1.0, 0.0) for f in features.QUICK_FEATURES]
        results = [dict(r, importance=(quick if r["genotyping_regime"] == features.GENOTYPING_REGIME_QUICK
                                       else full))
                   for r in _fake_results()]
        self.assertEqual(R._stale_contract_warning(results), "")

    def test_eh_output_glossary_lists_every_field(self):
        html = R._eh_output_glossary()
        for field, _ in eh_json.EH_OUTPUT_FIELDS:
            self.assertIn(field, html)

    def test_model_outputs_table_lists_all_four_outputs(self):
        html = R._model_outputs_table()
        for name in ("pOk", "pTooLong", "pTooShort", "LCF"):
            self.assertIn(name, html)

    def test_holdout_table_skips_empty_regimes(self):
        holdout = {"genotyping_regimes": {
            features.GENOTYPING_REGIME_QUICK: {"n": 0},
            features.GENOTYPING_REGIME_FULL_SPANNING: {"n": 3, "mae_raw": 1.0, "mae_gated": 0.5,
                                                        "dist_reduction": 0.5, "median_raw": 1.0,
                                                        "median_gated": 0.5, "exact_eh": 0.3,
                                                        "exact_gated": 0.6, "p_ok_accuracy": 0.9},
            features.GENOTYPING_REGIME_FULL_NONSPANNING: {"n": 0},
        }}
        html = R._holdout_table(holdout)
        self.assertEqual(html.count("<tr>"), 2)  # header + the one nonempty regime


class ImgTest(unittest.TestCase):
    def test_embeds_base64_data_uri(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.png")
            _write_png(path)
            html = R._img(path)
            self.assertTrue(html.startswith('<img src="data:image/png;base64,'))
            embedded = base64.b64decode(html.split("base64,", 1)[1].split('"', 1)[0])
            self.assertTrue(embedded.startswith(b"\x89PNG\r\n\x1a\n"))  # re-encoded to a valid PNG

    def test_fixed_palette_keeps_every_category_color_exactly(self):
        # One 1-pixel column per accuracy-by-size category plus a column of the plot's gray text color:
        # the categories come back unchanged, and the gray maps to a nearby gray, not a category color.
        from PIL import Image
        cats = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in ABS.CATEGORY_COLORS.values()]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.png")
            src = Image.new("RGB", (len(cats) + 1, 1))
            src.putdata(cats + [(0x77, 0x77, 0x77)])
            src.save(path, format="PNG")
            html = R._img(path, palette=R._fixed_palette(ABS.CATEGORY_COLORS.values()))
            out = list(Image.open(io.BytesIO(base64.b64decode(html.split("base64,", 1)[1].split('"', 1)[0])))
                       .convert("RGB").getdata())
        self.assertEqual(out[:-1], cats)
        r, g, b = out[-1]
        self.assertTrue(r == g == b and abs(r - 0x77) <= 8)


class ReportHtmlNameTest(unittest.TestCase):
    def test_dated_model_gets_its_date(self):
        self.assertEqual(
            R.report_html_name("/m/genotype_quality_model_from_HG002_and_CHM1_CHM13.20261008.json.gz"),
            "model_report.2026-10-08_model.html")

    def test_what_the_name_has_before_the_date_follows_the_date(self):
        self.assertEqual(
            R.report_html_name("/m/genotype_quality_model_from_HG002_and_CHM1_CHM13_plus50.20261017.json.gz"),
            "model_report.2026-10-17_plus50_model.html")

    def test_same_day_models_of_different_training_choices_get_different_names(self):
        paths = [R.train._default_out(population, quota_by_motif_size_category=by_category)
                 for population in ("variant_loci", "all_loci") for by_category in (False, True)]
        names = [R.report_html_name(path) for path in paths]
        self.assertEqual(len(set(names)), len(paths))
        self.assertEqual(R.report_html_name(R.train._default_out("all_loci")),
                         "model_report.%s_all_loci_model.html" % datetime.date.today().isoformat())

    def test_same_day_models_without_the_standard_prefix_keep_their_whole_names(self):
        self.assertEqual(R.report_html_name("/m/genotype_quality_model.20261216.json.gz"),
                         "model_report.2026-12-16_genotype_quality_model_model.html")
        self.assertEqual(R.report_html_name("/m/genotype_quality_model_x.20261216.json.gz"),
                         "model_report.2026-12-16_genotype_quality_model_x_model.html")

    def test_model_name_not_ending_in_a_date_is_used_whole(self):
        self.assertEqual(R.report_html_name("model/q_plus50.20261006.quick500.json.gz"),
                         "model_report.q_plus50.20261006.quick500_model.html")

    def test_no_model_keeps_the_plain_name(self):
        self.assertEqual(R.report_html_name(""), "model_report.html")


class StackedHasEveryPillOptionTest(unittest.TestCase):
    @staticmethod
    def _stacked(pok_keys):
        return {h: {vk: {pk: {kk: {} for kk in pok_keys} for pk, _, _ in ABS.PURITY_VARIANTS}
                    for vk, _, _, _ in ABS.CORRECTION_VARIANTS} for h in ("nonhomo", "homo")}

    def test_current_layout_passes(self):
        self.assertTrue(R._stacked_has_every_pill_option(self._stacked([k for k, _, _ in ABS.POK_VARIANTS])))

    def test_json_written_before_the_lower_pok_thresholds_is_out_of_date(self):
        self.assertFalse(R._stacked_has_every_pill_option(self._stacked(["all", "lt050", "ge050"])))


class BuildDatasetSectionsTest(unittest.TestCase):
    def test_no_accuracy_table_section_without_eval_jsons(self):
        # Only a stacked JSON (e.g. gen_datasets.py --skip-eval): the accuracy table has no data to show.
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "stacked_hg002_genome.json"), "w") as f:
                json.dump(StackedHasEveryPillOptionTest._stacked([k for k, _, _ in ABS.POK_VARIANTS]), f)
            with contextlib.redirect_stdout(io.StringIO()):
                html = R.build_dataset_sections(d, regenerate=False)
        self.assertIn("Accuracy by dataset", html)
        self.assertNotIn("Accuracy table", html)

    def test_names_the_truth_release_each_dataset_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            stacked = StackedHasEveryPillOptionTest._stacked([k for k, _, _ in ABS.POK_VARIANTS])
            with open(os.path.join(d, "stacked_hg002_genome.json"), "w") as f:
                json.dump(dict(stacked, **{R.TRUTH_RELEASES_KEY: ["release_a"]}), f)
            with contextlib.redirect_stdout(io.StringIO()):
                html = R.build_dataset_sections(d, regenerate=False)
            self.assertIn("<b>Truth set</b> of each dataset: <b>HG002 genome", html)
            self.assertIn("<code>release_a</code>", html)
            with open(os.path.join(d, "stacked_hg002_genome.json"), "w") as f:
                json.dump(stacked, f)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIn("an unrecorded release", R.build_dataset_sections(d, regenerate=False))

    def test_cached_artifacts_of_a_dataset_whose_regeneration_failed_are_skipped_and_named(self):
        import argparse
        from unittest import mock
        import gen_datasets

        def fake_generate(key, model_path, out_dir, **kwargs):
            if key in failing:
                raise RuntimeError("parquet no longer matches the current feature contract")
            return 0  # no local parquets: the cached artifacts are kept
        for failing in (["heldout_hprc"], ["heldout_hprc", "hg002_genome"]):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as d:
                for key, _ in R.DATASETS:
                    with open(os.path.join(d, "stacked_%s.json" % key), "w") as f:
                        json.dump(StackedHasEveryPillOptionTest._stacked([k for k, _, _ in ABS.POK_VARIANTS]), f)
                args = argparse.Namespace(skip_heldout_samples=False, render_text_only=False, model="m.json.gz",
                                          out_dir=d, data_dir=d, heldout_eval_data_dir=d)
                with mock.patch.object(gen_datasets, "generate", fake_generate), \
                        contextlib.redirect_stdout(io.StringIO()):
                    html = R.build_dataset_sections(d, regenerate=False,
                                                    failed_regenerations=R._maybe_regenerate_dataset_artifacts(args))
                self.assertNotIn("<b>held-out HPRC</b>", html)
                for key in failing:
                    self.assertIn("%s (its regeneration failed; see the report.py log)" % key, html)
                self.assertEqual("<b>HG002 genome" in html, "hg002_genome" not in failing)


class ImgToggleTest(unittest.TestCase):
    def test_both_missing_is_empty(self):
        self.assertEqual(R._img_toggle(None, None, "g"), "")

    def test_only_excluded_present_has_no_toggle_markup(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.png")
            _write_png(path)
            html = R._img_toggle(path, None, "g")
            self.assertNotIn("pillbox", html)

    def test_both_present_renders_toggle(self):
        with tempfile.TemporaryDirectory() as d:
            ex, ho = os.path.join(d, "ex.png"), os.path.join(d, "ho.png")
            _write_png(ex)
            _write_png(ho)
            html = R._img_toggle(ex, ho, "mygroup")
            self.assertIn("pillbox", html)
            self.assertIn("mygroup", html)


class PillsTest(unittest.TestCase):
    def test_renders_one_radio_per_value_and_one_content_per_present_combo(self):
        dims = [("ds", "Dataset", [("a", "A"), ("b", "B")])]
        contents = {("a",): "<p>content-a</p>", ("b",): "<p>content-b</p>"}
        html = R._pills("g1", dims, contents)
        self.assertIn("content-a", html)
        self.assertIn("content-b", html)
        self.assertEqual(html.count("type='radio'"), 2)

    def test_missing_combo_is_skipped(self):
        dims = [("ds", "Dataset", [("a", "A"), ("b", "B")])]
        html = R._pills("g1", dims, {("a",): "<p>only-a</p>"})
        self.assertIn("only-a", html)
        self.assertNotIn("class='pc c-b'", html)


class DsDimForTest(unittest.TestCase):
    def test_restricts_to_datasets_present_in_contents(self):
        present = [("hg002_genome", "HG002 genome"), ("heldout_hprc", "held-out HPRC")]
        dim = R._ds_dim_for({("hg002_genome", "nh"): "x"}, present)
        self.assertEqual(dim, ("ds", "Dataset", [("hg002_genome", "HG002 genome")]))


class ViolinsSkippingEmptyBinsTest(unittest.TestCase):
    def test_empty_bins_get_no_violin_and_keep_their_slot(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        try:
            data = [np.array([1.0, 2.0]), np.array([]), np.array([-1.0, 0.5, 3.0])]
            vp = R._violins_skipping_empty_bins(ax, data, ["#111111", "#222222", "#333333"], 0.5)
            self.assertEqual(len(vp["bodies"]), 2)
            # Medians sit at x positions 1 and 3; nothing is drawn at the empty bin's position 2.
            xs = sorted(seg[0][0] for seg in vp["cmedians"].get_segments())
            np.testing.assert_allclose(xs, [1 - 0.85 / 4, 3 - 0.85 / 4])
            self.assertIsNone(R._violins_skipping_empty_bins(ax, [np.array([])], ["#111111"], 0.5))
        finally:
            plt.close(fig)


class ViolinYlimTest(unittest.TestCase):
    def test_a_small_far_bin_keeps_its_median_in_view(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        try:
            # A large bin near 0 sets the pooled 1st-99th percentile; the 5-allele bin around 88 lies outside it.
            data = [np.linspace(-3, 2, 1000), np.array([-9.0, 80.0, 88.0, 120.0, 159.0])]
            R._violin_ylim(ax, data)
            lo, hi = ax.get_ylim()
            self.assertLess(lo, -2.9)
            self.assertGreater(hi, 88.0)
        finally:
            plt.close(fig)


class PlotViolinsTest(unittest.TestCase):
    def test_all_empty_regime_does_not_raise(self):
        # every threshold bin is empty for "quick"; the plot must still be written.
        violin = {"quick__red": np.zeros(0, dtype=np.float32), "quick__pok": np.zeros(0, dtype=np.float32)}
        with tempfile.TemporaryDirectory() as d:
            out_png = os.path.join(d, "violins.png")
            R.plot_violins(violin, out_png)  # must not raise
            self.assertTrue(os.path.exists(out_png))


    def test_binned_reduction_violins_write_a_png_even_with_an_empty_regime(self):
        rng = np.random.default_rng(0)
        violin = {"quick__red": rng.normal(size=50), "quick__pdiff": rng.uniform(-1, 1, 50),
                  "quick__lcf": rng.uniform(0.1, 6, 50), "quick__pok": rng.uniform(size=50),
                  "full_spanning__red": np.zeros(0), "full_spanning__pdiff": np.zeros(0),
                  "full_spanning__lcf": np.zeros(0), "full_spanning__pok": np.zeros(0)}
        with tempfile.TemporaryDirectory() as d:
            for plot in (R.plot_violins_pdiff, R.plot_violins_lcf_bins, R.plot_violins_lcf):
                out_png = os.path.join(d, "%s.png" % plot.__name__)
                plot(violin, out_png)
                self.assertTrue(os.path.exists(out_png))

    def test_probability_violins_write_a_png(self):
        rng = np.random.default_rng(0)
        oof = {"quick__delta": rng.integers(-40, 40, 200).astype(float), "quick__p_ok": rng.uniform(size=200),
               "quick__p_long": rng.uniform(size=200), "quick__p_short": rng.uniform(size=200)}
        with tempfile.TemporaryDirectory() as d:
            out_png = os.path.join(d, "prob_violins.png")
            R.plot_prob_violins(oof, out_png)
            self.assertTrue(os.path.exists(out_png))

    def test_probability_violin_medians_use_every_allele_of_a_capped_bin(self):
        from unittest import mock
        # Five alleles in the "0" bin with the KDE sample capped at two: no two of them have 0.3 as their median.
        p = np.array([0.1, 0.2, 0.3, 0.9, 1.0])
        oof = {"quick__delta": np.zeros(5), "quick__p_ok": p, "quick__p_long": p, "quick__p_short": p}
        drawn = []
        draw = R._violins_skipping_empty_bins

        def record(*args, **kwargs):
            drawn.append(draw(*args, **kwargs))
            return drawn[-1]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(R, "_DELTA_VIOLIN_CAP", 2), \
                mock.patch.object(R, "_violins_skipping_empty_bins", side_effect=record):
            R.plot_prob_violins(oof, os.path.join(d, "prob_violins.png"))
        self.assertEqual(len(drawn), len(R._PROB_ROWS))
        for vp in drawn:
            np.testing.assert_allclose([seg[0][1] for seg in vp["cmedians"].get_segments()], [0.3])

    def test_delta_bin_labels_name_the_xbin_bins(self):
        labels = R._DELTA_BIN_LABELS
        self.assertEqual(len(labels), len(ABS.X_LABELS))
        self.assertEqual((labels[0], labels[ABS.X_LABELS.index("0")], labels[-1]), ("≤-31", "0", "≥31"))
        for i, label in enumerate(labels):
            # A label's endpoints are in its own bin, and one repeat past them is in the neighboring bins.
            ends = [float(v) for v in label.lstrip("≤≥").split(":")]
            self.assertEqual(ABS.xbin([ends[0] - 1, ends[0], ends[-1], ends[-1] + 1]).tolist(),
                             [max(i - 1, 0), i, i, min(i + 1, len(labels) - 1)], label)

    def test_direction_leans_on_a_bin_edge_go_into_the_bin_above_it(self):
        from unittest import mock
        # 0.3 - 0.2 and 0.1 - 0.4 are 0.09999999999999998 and -0.30000000000000004 in floating point.
        violin = {"quick__red": np.array([1.0, 2.0, 3.0, 4.0]),
                  "quick__pdiff": np.array([0.3 - 0.2, 0.1 - 0.4, -1.0, 1.0])}
        drawn = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(R, "_violins_skipping_empty_bins",
                                  side_effect=lambda ax, data, *args: drawn.append(data)):
            R.plot_violins_pdiff(violin, os.path.join(d, "pdiff.png"))
        self.assertEqual({R._PDIFF_BIN_LABELS[b]: d.tolist() for b, d in enumerate(drawn[0]) if d.size},
                         {"0.1:0.2": [1.0], "-0.3:-0.2": [2.0], "-1.0:-0.9": [3.0], "0.9:1.0": [4.0]})


class RegeneratedPngTest(unittest.TestCase):
    def test_a_plot_with_nothing_to_draw_does_not_reuse_an_old_png(self):
        with tempfile.TemporaryDirectory() as d:
            _write_png(os.path.join(d, "old.png"))
            drawn = {}
            self.assertIsNone(R._regenerated_png(d, "old.png", lambda p: False, True, drawn))
            self.assertIs(drawn["old.png"], False)

    def test_text_only_reuses_the_cached_png_without_plotting(self):
        with tempfile.TemporaryDirectory() as d:
            _write_png(os.path.join(d, "old.png"))
            path = R._regenerated_png(d, "old.png", lambda p: self.fail("must not plot"), False, {})
            self.assertEqual(path, os.path.join(d, "old.png"))

    def test_a_drawn_png_is_returned(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(R._regenerated_png(d, "new.png", _write_png, True, {}), os.path.join(d, "new.png"))


class LoadGenotypingRegimeDfTest(unittest.TestCase):
    def test_reads_the_regimes_non_homopolymer_or_only_its_homopolymer_rows(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as data_dir:
            os.makedirs(os.path.join(data_dir, "parquet"))
            pd.DataFrame({"motif_size": [1, 3, 3, 1], "eh": [1.0, 2.0, 3.0, 4.0], "chrom": ["1", "1", "2", "2"],
                          "genotyping_regime": ["full_spanning"] * 3 + ["full_nonspanning"],
                          "individual": ["HG002"] * 4, "representative": [True] * 4, "unused": [0] * 4},
                         ).to_parquet(os.path.join(data_dir, "parquet", "full.parquet"))
            df, branch = R._load_genotyping_regime_df("full_spanning", data_dir)
            homopolymers, _ = R._load_genotyping_regime_df("full_spanning", data_dir, homopolymers_only=True)
        self.assertEqual(branch, features.BRANCH_FULL)
        self.assertEqual(df["eh"].tolist(), [2.0, 3.0])
        self.assertEqual(df.index.tolist(), [0, 1])
        self.assertNotIn("unused", df.columns)
        self.assertEqual(df["chrom"].dtype, "category")
        self.assertEqual(homopolymers["eh"].tolist(), [1.0])


class CheckpointResumeTest(unittest.TestCase):
    @staticmethod
    def _write_pool(data_dir, n_rows):
        import pandas as pd
        os.makedirs(os.path.join(data_dir, "parquet"), exist_ok=True)
        pd.DataFrame({"x": np.arange(n_rows)}).to_parquet(os.path.join(data_dir, "parquet", "quick.parquet"))

    def _run(self, data_dir, out_dir):
        from unittest import mock
        calls = []

        def fake_evaluate(regime, *args, **kwargs):
            calls.append(regime)
            return {"genotyping_regime": regime}, {"eh": np.zeros(2)}
        with mock.patch.object(R, "evaluate_genotyping_regime", fake_evaluate):
            R._evaluate_all_regimes_checkpointed(data_dir, [{"test": ["chr1"]}], 10, out_dir)
        return calls

    def test_resumes_only_from_checkpoints_of_the_same_data_pool(self):
        with tempfile.TemporaryDirectory() as data_dir, tempfile.TemporaryDirectory() as out_dir:
            self._write_pool(data_dir, 5)
            self.assertEqual(len(self._run(data_dir, out_dir)), len(features.GENOTYPING_REGIMES))
            self.assertEqual(self._run(data_dir, out_dir), [])
            self._write_pool(data_dir, 6)  # the pool was rebuilt after the interrupted run
            self.assertEqual(len(self._run(data_dir, out_dir)), len(features.GENOTYPING_REGIMES))

    def test_a_checkpoint_without_a_recorded_pool_is_stale(self):
        with tempfile.TemporaryDirectory() as data_dir, tempfile.TemporaryDirectory() as out_dir:
            self._write_pool(data_dir, 5)
            self._run(data_dir, out_dir)
            for regime in features.GENOTYPING_REGIMES:
                path = os.path.join(out_dir, ".cv_ckpt_main_%s.json" % regime)
                with open(path) as f:
                    payload = json.load(f)
                del payload["meta"]["pool"]
                with open(path, "w") as f:
                    json.dump(payload, f)
            self.assertEqual(len(self._run(data_dir, out_dir)), len(features.GENOTYPING_REGIMES))


class RenderFromCacheTest(unittest.TestCase):
    """Re-rendering describes the pool the cached CV came from, not the --data-dir it is given."""

    def test_spiked_training_samples_come_from_the_cache(self):
        self.assertTrue(R._trained_on_spiked_samples([{"spiked_training_samples": True}]))
        self.assertFalse(R._trained_on_spiked_samples([{"spiked_training_samples": False}]))
        # A cache without the record cannot say whether its CV scored spiked rows.
        self.assertIsNone(R._trained_on_spiked_samples([{"spiked_training_samples": True}, {}]))

    def test_homopolymer_cache_is_compared_with_the_main_cache_s_pool(self):
        pool, other_pool = {"data_dir": "/a", "quick": [5, 1, 1]}, {"data_dir": "/a", "quick": [6, 1, 1]}
        results = [{"genotyping_regime": r, "pool": pool} for r in features.GENOTYPING_REGIMES]
        with tempfile.TemporaryDirectory() as data_dir:
            # A --data-dir whose homopolymer row counts differ from the caches' n_rows.
            import pandas as pd
            os.makedirs(os.path.join(data_dir, "parquet"))
            pd.DataFrame({"motif_size": [1, 1], "genotyping_regime": list(features.GENOTYPING_REGIMES[:2])}).to_parquet(
                os.path.join(data_dir, "parquet", "quick.parquet"))
            homo = [{"genotyping_regime": r, "n_rows": 5, "pool": pool} for r in features.GENOTYPING_REGIMES]
            self.assertEqual(R._stale_homopolymer_regimes(results, homo, data_dir), {})
            homo[0]["pool"] = other_pool
            self.assertEqual(list(R._stale_homopolymer_regimes(results, homo, data_dir)),
                             [features.GENOTYPING_REGIMES[0]])
            # Caches from before the record fall back to the data folder's row counts.
            for r in homo:
                del r["pool"]
            self.assertEqual(list(R._stale_homopolymer_regimes(results, homo, data_dir)),
                             list(features.GENOTYPING_REGIMES))


class HeldoutEvalTreeNoteTest(unittest.TestCase):
    def test_names_the_recorded_tree_not_the_command_lines(self):
        recorded = {R.EVAL_TREE_KEY: "/x/data_eval_43.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth"}
        note = R._heldout_eval_tree_note([recorded, recorded], heldout_eval_data_dir="/x/data_eval_43")
        self.assertIn("<code>data_eval_43.eh_e90307c_with_homopolymer_handoff_fix_and_new_truth</code>", note)
        self.assertNotIn("<code>data_eval_43</code>", note)
        self.assertNotIn("/x/", note)

    def test_artifacts_without_a_record_have_unknown_provenance(self):
        note = R._heldout_eval_tree_note([{}, {R.EVAL_TREE_KEY: "/x/data_eval_43"}], heldout_eval_data_dir="")
        self.assertIn("provenance is unknown", note)


def _write_parquet_with_truth_record(path, release):
    """Writes a stand-in parquet and its record of sources naming ``release``'s truth-genotypes TSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    with open(R.dataset._sources_record_path(path), "w") as f:
        json.dump({"cloud_versions": {
            "gs://b/tool_genotype_quality/%s/S/S.tandem_repeat_genotypes.tsv.gz" % release: [None, 1.0],
            "gs://b/S/S.dip.bed.gz": ["x", 1.0]}}, f)


class TruthReleasesTest(unittest.TestCase):
    def test_reads_the_record_next_to_each_resolved_parquet(self):
        with tempfile.TemporaryDirectory() as d:
            _write_parquet_with_truth_record(os.path.join(d, "a", "real_quick", "S1.parquet"), "release_a")
            _write_parquet_with_truth_record(os.path.join(d, "b", "real_43", "S2.parquet"), "release_b")
            os.symlink(os.path.join(d, "b", "real_43", "S2.parquet"), os.path.join(d, "a", "real_quick", "S2.parquet"))
            open(os.path.join(d, "a", "real_quick", "S3.parquet"), "w").close()  # no record
            self.assertEqual(R._truth_releases([os.path.join(d, "a", "real_quick", "S1.parquet"),
                                                os.path.join(d, "a", "real_quick", "S2.parquet")]),
                             ["release_a", "release_b"])
            self.assertEqual(R._truth_releases([os.path.join(d, "a", "real_quick", "S1.parquet"),
                                                os.path.join(d, "a", "real_quick", "S3.parquet")]),
                             ["", "release_a"])
        self.assertEqual(R._truth_releases([]), [""])

    def test_html_names_an_unrecorded_release_explicitly(self):
        self.assertEqual(R._truth_releases_html(["release_a"]), "<code>release_a</code>")
        self.assertIn("an unrecorded release", R._truth_releases_html(["", "release_a"]))

    def test_regenerated_dataset_artifacts_record_the_truth_releases_of_their_parquets(self):
        import argparse
        from unittest import mock
        import gen_datasets

        def fake_generate(key, model_path, out_dir, **kwargs):
            if key != "hg002_genome":
                return 0
            for name in ("eval_%s.json" % key, "stacked_%s.json" % key):
                with open(os.path.join(out_dir, name), "w") as f:
                    json.dump({}, f)
            return 1
        with tempfile.TemporaryDirectory() as d:
            data_dir = os.path.join(d, "data")
            _write_parquet_with_truth_record(os.path.join(data_dir, "real_quick", "HG002_31x.parquet"), "release_a")
            args = argparse.Namespace(skip_heldout_samples=False, render_text_only=False, model="m.json.gz",
                                      out_dir=d, data_dir=data_dir, heldout_eval_data_dir=os.path.join(d, "heldout"))
            with mock.patch.object(gen_datasets, "generate", fake_generate), \
                    contextlib.redirect_stdout(io.StringIO()):
                R._maybe_regenerate_dataset_artifacts(args)
            for name in ("eval_hg002_genome.json", "stacked_hg002_genome.json"):
                with open(os.path.join(d, name)) as f:
                    self.assertEqual(json.load(f)[R.TRUTH_RELEASES_KEY], ["release_a"])


class DirAblationTest(unittest.TestCase):
    """The direction-head ablation's pure pieces (the fitting loop itself needs a real pool)."""

    def test_scores_drop_the_non_plottable_entries(self):
        y = np.array([0, 0, 1, 2, 1, 0, 2, 0])
        proba = np.full((y.size, 3), 1.0 / 3)
        scored = R._dir_ablation_scores(y, proba)
        self.assertIn("log_loss", scored)
        self.assertIn("too_short_ap", scored)
        # "n" and the 3x3 confusion matrix are per-k noise in a curve, not something to plot vs k.
        self.assertNotIn("confusion", scored)
        self.assertNotIn("n", scored)

    def test_uniform_proba_log_loss_is_log_three(self):
        y = np.array([0, 1, 2])
        scored = R._dir_ablation_scores(y, np.full((3, 3), 1.0 / 3))
        self.assertAlmostEqual(scored["log_loss"], float(np.log(3)), places=6)

    def test_plot_returns_false_and_writes_nothing_without_a_curve(self):
        cached_without_curve = [{"genotyping_regime": r} for r in features.GENOTYPING_REGIMES]
        with tempfile.TemporaryDirectory() as d:
            out_png = os.path.join(d, "dir_ablation.png")
            self.assertFalse(R.plot_dir_ablation(cached_without_curve, out_png))
            self.assertFalse(os.path.exists(out_png))

    def test_plot_draws_when_every_regime_has_a_curve(self):
        with tempfile.TemporaryDirectory() as d:
            out_png = os.path.join(d, "dir_ablation.png")
            self.assertTrue(R.plot_dir_ablation(_fake_results(), out_png))
            self.assertTrue(os.path.exists(out_png))


class DirImportanceTest(unittest.TestCase):
    """Direct coverage of the in-place column shuffle in ``_dir_importance``."""

    def _fitted(self, columns, signal_columns, threshold, seed):
        """Fits a small direction head on standard-normal ``columns``, labeled TOO_LONG where the sum of
        ``signal_columns`` is above ``threshold``, TOO_SHORT where it is below ``-threshold`` and OK in between.

        The fixture needs enough rows to learn a non-constant predictor with a clear signal: against
        a constant predictor, permuting any feature is a genuine no-op and the test would assert
        nothing.

        Returns:
            ``(dmodel, X, y)``: the head, fit on the first half of the rows and calibrated on the second,
            and the second half's features and labels.
        """
        import pandas as pd
        import model as M
        rng = np.random.default_rng(seed)
        n = 4000
        X = pd.DataFrame({c: rng.normal(size=n) for c in columns})
        signal = X[signal_columns].sum(axis=1)
        y = np.where(signal > threshold, features.TOO_LONG,
                     np.where(signal < -threshold, features.TOO_SHORT, features.OK)).astype(int)
        half = n // 2
        dmodel = M.train_direction(X.iloc[:half], y[:half], X.iloc[half:], y[half:])
        return dmodel, X.iloc[half:].reset_index(drop=True), y[half:]

    def test_a_shuffled_column_is_restored_before_the_next_feature_is_measured(self):
        # depth and coverage BOTH carry signal and noise none. Every rise is measured against one log-loss of
        # the unshuffled rows, so a column that is shuffled and not restored adds its loss rise to every feature
        # measured after it: the noise column, measured last, would carry the informative columns' rises.
        dmodel, X, y = self._fitted(["depth", "coverage", "noise"], ["depth", "coverage"], 0.7, 1)
        ranked = dict((f, m) for f, m, _ in R._dir_importance(dmodel, X, y, list(X.columns)))
        # Both informative features must score well above the noise one, which a leaked shuffle would inflate.
        self.assertGreater(ranked["depth"], 10 * abs(ranked["noise"]) + 0.01)
        self.assertGreater(ranked["coverage"], 10 * abs(ranked["noise"]) + 0.01)

    def test_ranks_the_informative_feature_first_and_leaves_the_caller_frame_untouched(self):
        dmodel, X, y = self._fitted(["depth", "noise"], ["depth"], 0.4, 0)
        before = X.copy()
        ranked = R._dir_importance(dmodel, X, y, list(X.columns))
        self.assertEqual([f for f, _, _ in ranked], ["depth", "noise"])
        self.assertGreater(ranked[0][1], 0.0)  # permuting the signal raises log-loss
        # The permutation is applied in place on an internal copy; the caller's frame and dtypes
        # must come back exactly as they went in.
        self.assertTrue(before.equals(X))
        self.assertEqual(list(before.dtypes), list(X.dtypes))

    def test_is_deterministic(self):
        dmodel, X, y = self._fitted(["depth", "noise"], ["depth"], 0.4, 0)
        first = R._dir_importance(dmodel, X, y, list(X.columns))
        second = R._dir_importance(dmodel, X, y, list(X.columns))
        self.assertEqual(first, second)


class QImportanceTest(unittest.TestCase):
    def test_ranks_the_informative_feature_of_a_stacked_q_head_first(self):
        import pandas as pd
        import model as M
        rng = np.random.default_rng(2)
        n = 2000
        X = pd.DataFrame({"depth": rng.normal(size=n), "noise": rng.normal(size=n)})
        t = 0.5 * X["depth"].to_numpy() + rng.normal(scale=0.05, size=n)
        y = np.where(t > 0.3, features.TOO_LONG, np.where(t < -0.3, features.TOO_SHORT, features.OK)).astype(int)
        dmodel = M.train_direction(X, y, X, y, n_iter=20)
        qreg = M.train_q_median(X, t, n_iter=50, dir_raw_proba=M.raw_proba(dmodel, X))
        ranked = R._importance(qreg, X, t, list(X.columns), dmodel=dmodel)
        self.assertEqual([name for name, _, _ in ranked], ["depth", "noise"])
        self.assertGreater(ranked[0][1], 0)


class ImportancePanelTest(unittest.TestCase):
    def test_missing_ranking_returns_false_and_writes_nothing(self):
        # a results.json cached before the direction ranking existed must skip the panel, not crash
        stale = [{"genotyping_regime": r, "importance": [("eh", 1.0, 0.0)]}
                 for r in features.GENOTYPING_REGIMES]
        with tempfile.TemporaryDirectory() as d:
            out_png = os.path.join(d, "imp.png")
            self.assertFalse(R.plot_importance_panel(stale, out_png, key="importance_direction"))
            self.assertFalse(os.path.exists(out_png))

    def test_panel_rows_read_the_requested_ranking(self):
        # _fake_results gives the two keys OPPOSITE orders (importance: eh > depth,
        # importance_direction: depth > eh), so the first row identifies which one was read.
        # Asserting on _panel_rows rather than on "a PNG appeared" is what makes this catch a panel
        # that plots the q-head bars under a direction-head title.
        results = _fake_results()
        for key, expected_first in (("importance", "eh"), ("importance_direction", "depth")):
            rank, by_reg = R._panel_rows(results, key, top_n=R.TOP_N)
            self.assertEqual(rank[expected_first], 1, key)
            for regime, ranked in by_reg.items():
                self.assertEqual(ranked[0][0], expected_first, "%s / %s" % (key, regime))

    def test_panel_rows_returns_nothing_when_a_regime_lacks_the_ranking(self):
        partial = _fake_results()
        del partial[1]["importance_direction"]
        self.assertEqual(R._panel_rows(partial, "importance_direction", top_n=5), ({}, {}))

    def test_direction_panel_is_drawn_when_every_regime_has_its_ranking(self):
        with tempfile.TemporaryDirectory() as d:
            out_png = os.path.join(d, "imp.png")
            self.assertTrue(R.plot_importance_panel(_fake_results(), out_png,
                                                    key="importance_direction"))
            self.assertTrue(os.path.exists(out_png))


def _rendered_html(results, model_path="m.json.gz", png_kwargs=(), **kwargs):
    """Returns the HTML ``R.render_html`` writes for ``results``, with one tiny PNG as every required plot and as
    each optional plot named in ``png_kwargs``; ``kwargs`` are passed to ``render_html`` as-is."""
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, "p.png")
        _write_png(png)
        out_html = os.path.join(d, "report.html")
        R.render_html(results, png, png, png, model_path, out_html, **{k: png for k in png_kwargs}, **kwargs)
        with open(out_html) as f:
            return f.read()


class RenderHtmlTest(unittest.TestCase):
    def test_writes_html_and_skips_missing_optional_sections(self):
        # pr/roc/prob_violins left as None (optional)
        html = _rendered_html(_fake_results(), "some_model.20260707.json.gz", png_kwargs=["confusion_png"])
        self.assertTrue(html.startswith("<!doctype html>"))
        self.assertIn("some_model.20260707.json.gz", html)
        self.assertIn("Feature definitions", html)
        self.assertNotIn("PR-ROC curves", html)               # pr_png=None -> section skipped
        # the direction-head panels are optional too
        self.assertNotIn("Add-one-feature ablation (direction prediction)", html)

    def test_direction_ablation_sections_render_when_their_pngs_are_supplied(self):
        html = _rendered_html(_fake_results(), png_kwargs=["dir_importance_png", "dir_ablation_png"])
        self.assertIn("Add-one-feature ablation (direction prediction)", html)
        self.assertIn("Relative feature importance (per allele size bucket, direction prediction)", html)

    def test_simulated_expansions_are_described_only_when_training_holds_spiked_samples(self):
        for spiked in (False, True, None):
            html = _rendered_html(_fake_results(), spiked_training_samples=spiked)
            self.assertEqual("Simulated expansions:" in html, spiked is not False)
            self.assertEqual("come from real samples only" in html, spiked is True)
            self.assertEqual("may include spiked rows" in html, spiked is None)

    def test_truth_set_is_the_one_the_cached_cross_validation_recorded(self):
        html = _rendered_html([dict(r, **{R.TRUTH_RELEASES_KEY: ["release_a"]}) for r in _fake_results()])
        self.assertIn("<b>Truth set</b> of the cross-validation: <code>release_a</code>", html)
        self.assertNotIn(os.path.basename(R.dataset.TRUTH_GENOTYPES_ROOT), html)
        self.assertIn("of the cross-validation: <b>an unrecorded release</b>", _rendered_html(_fake_results()))


class SpikedSampleExclusionAndAblationCapTest(unittest.TestCase):
    def test_real_sample_mask_excludes_spiked_individuals(self):
        import pandas as pd
        df = pd.DataFrame({"individual": ["HG002", "HG002_spiked_0", "CHM1_CHM13", "HG00408_spiked_200001"]})
        np.testing.assert_array_equal(R._real_sample_mask(df), [True, False, True, False])
        # Frame without individual column keeps all rows.
        np.testing.assert_array_equal(R._real_sample_mask(pd.DataFrame({"chrom": ["1", "2"]})), [True, True])

    def test_ablation_split_caps_calib_and_excludes_spiked_from_calib_and_test(self):
        import pandas as pd
        n = 120
        row = {c: 1.0 for c in features.QUICK_FEATURES if c not in ("ci_asymmetry", "ci_over_eh")}
        row.update({"ci_start": 1.0, "ci_end": 3.0, "representative": True})
        rows = []
        for i in range(n):
            r = dict(row)
            r["chrom"] = "1" if i < 40 else ("2" if i < 80 else "3")
            r["individual"] = "HG002_spiked_1" if i % 2 == 0 else "HG002"
            rows.append(r)
        df = pd.DataFrame(rows)
        fold = {"train": ["1"], "calib": ["2"], "test": ["3"]}
        orig_cap = R.ABLATION_CALIB_CAP
        try:
            R.ABLATION_CALIB_CAP = 5
            _, Xca, Xte, tr_idx, ca_idx, te_idx = R._ablation_split(df, features.BRANCH_QUICK, fold)
        finally:
            R.ABLATION_CALIB_CAP = orig_cap
        # Training keeps spiked rows; calib and test drop them, and calib is capped to 5.
        self.assertEqual(len(tr_idx), 40)
        self.assertEqual(len(ca_idx), 5)
        self.assertEqual(len(Xca), 5)
        self.assertEqual(len(te_idx), 20)
        self.assertEqual(len(Xte), 20)
        self.assertTrue((df.iloc[ca_idx]["individual"] == "HG002").all())
        self.assertTrue((df.iloc[te_idx]["individual"] == "HG002").all())

    def test_dir_ablation_class_prior_leaves_out_spiked_training_rows(self):
        import pandas as pd
        row = {c: 1.0 for c in features.QUICK_FEATURES if c not in ("ci_asymmetry", "ci_over_eh")}
        row.update({"ci_start": 1.0, "ci_end": 3.0, "representative": True})
        # Real rows are all OK and spiked training rows all TOO_LONG: a prior counting the spiked rows would give
        # the OK test rows probability 0.5 instead of 1.
        df = pd.DataFrame([dict(row, chrom=chrom, individual=individual,
                                dir_code=features.TOO_LONG if individual.endswith("_spiked_1") else features.OK)
                           for chrom in ("1", "2", "3") for individual in ("HG002", "HG002_spiked_1") * 5])
        curve = R._dir_ablation_curve(df, features.BRANCH_QUICK, {"train": ["1"], "calib": ["2"], "test": ["3"]}, [])
        self.assertEqual([point["k"] for point in curve], [0])
        self.assertAlmostEqual(curve[0]["log_loss"], 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
