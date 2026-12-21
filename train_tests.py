"""Tests for train's held-out calibration rows and per-regime model sizes."""

import contextlib
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import features
import train


def _empty_provenance(data_dir, settings_by_regime, training_args):
    return {regime: {} for regime in settings_by_regime}


@contextlib.contextmanager
def _stubbed_fit_heads_collaborators(train_direction=None, train_q_median=None):
    """Patches fit_heads' collaborators: a pass-through feature builder, a gate that always fires with uniform raw
    probabilities, and the direction and q-median trainers, with ``train_direction`` and ``train_q_median`` as their
    side effects."""
    with mock.patch.object(train.features, "build_matrix", side_effect=lambda df, branch, names=None: (df, names)), \
         mock.patch.object(train.M, "train_direction", side_effect=train_direction), \
         mock.patch.object(train, "_predict_p_ok_and_raw_in_chunks",
                           side_effect=lambda dmodel, df, idx, branch: (
                               np.zeros(idx.size), np.full((idx.size, 3), 1.0 / 3.0))), \
         mock.patch.object(train.M, "train_q_median", side_effect=train_q_median):
        yield


def _run_main(argv, fit_genotyping_regime, training_provenance=_empty_provenance):
    """Runs train.main() with the command-line arguments ``argv`` after ``--out``, fitting with
    ``fit_genotyping_regime``, stubbed serialization and ``training_provenance``, and returns the model it wrote."""
    with tempfile.TemporaryDirectory() as d:
        out_path = os.path.join(d, "model.json.gz")
        with mock.patch("sys.argv", ["train.py", "--out", out_path] + argv), \
             mock.patch.object(train.dataset, "assert_parquets_up_to_date"), \
             mock.patch.object(train, "fit_genotyping_regime", side_effect=fit_genotyping_regime), \
             mock.patch.object(train.M, "serialize_genotyping_regime",
                               return_value={"q_median": {"trees": []}, "direction": {"trees": []}}), \
             mock.patch.object(train.M, "verify_genotyping_regime"), \
             mock.patch.object(train, "training_provenance", side_effect=training_provenance), \
             mock.patch("builtins.print"):
            train.main()
        return train.M.load(out_path)


class CalibMaskTest(unittest.TestCase):
    def setUp(self):
        people = ["HG002", "CHM1_CHM13"] + ["S%02d" % i for i in range(20)]
        chroms = [str(c) for c in range(1, 23)] + ["X"]
        self.individual = np.array([p for p in people for _ in chroms], dtype=object)
        self.chrom = np.array([c for _ in people for c in chroms], dtype=object)
        self.always = np.isin(self.individual, train.ALWAYS_TRAIN_INDIVIDUALS)

    def test_other_people_are_held_out_whole(self):
        calib = train._calib_mask(self.individual, self.chrom, 7)
        people = set(self.individual[calib & ~self.always])
        self.assertEqual(len(people), train.N_CALIB_INDIVIDUALS)
        for p in people:  # a held-out person is held out entirely
            self.assertTrue(calib[self.individual == p].all())

    def test_always_train_people_lose_only_one_autosome(self):
        calib = train._calib_mask(self.individual, self.chrom, 7)
        held = calib & self.always
        self.assertEqual(len(set(self.chrom[held])), 1)          # one chromosome ...
        self.assertTrue(str(self.chrom[held][0]).isdigit())      # ... an autosome ...
        self.assertEqual(set(self.individual[held]), set(train.ALWAYS_TRAIN_INDIVIDUALS))  # of both

    def test_deterministic(self):
        np.testing.assert_array_equal(train._calib_mask(self.individual, self.chrom, 7),
                                      train._calib_mask(self.individual, self.chrom, 7))

    def test_spiked_samples_are_never_held_out_and_do_not_change_who_is(self):
        spiked = ["S%02d_spiked_%d" % (i, k) for i in range(5) for k in range(3)]
        individual = np.concatenate([self.individual, np.repeat(spiked, 23)]).astype(object)
        chrom = np.concatenate([self.chrom, np.tile(self.chrom[:23], len(spiked))]).astype(object)
        self.assertEqual(train._calibration_people(individual, chrom, 7),
                         train._calibration_people(self.individual, self.chrom, 7))
        self.assertFalse(train._calib_mask(individual, chrom, 7)[len(self.individual):].any())

    def test_a_held_out_person_with_spiked_samples_is_refused(self):
        held, _ = train._calibration_people(self.individual, self.chrom, 7)
        individual = np.concatenate([self.individual, ["%s_spiked_0" % held[0]] * 23]).astype(object)
        chrom = np.concatenate([self.chrom, self.chrom[:23]]).astype(object)
        with self.assertRaisesRegex(RuntimeError, held[0]):
            train._calibration_people(individual, chrom, 7)

    def test_spiked_samples_of_the_always_trained_people_are_held_out_on_their_calibration_autosome(self):
        _, autosome = train._calibration_people(self.individual, self.chrom, 7)
        individual = np.array(["HG002_spiked_0", "HG002_spiked_0", "CHM1_CHM13_spiked_2"], dtype=object)
        chrom = np.array([autosome, "22" if autosome != "22" else "21", autosome], dtype=object)
        people = train._calibration_people(self.individual, self.chrom, 7)
        self.assertEqual(train._calib_mask(individual, chrom, 7, people).tolist(), [True, False, True])

    def test_a_spiked_sample_joins_its_persons_out_of_fold_group(self):
        groups = train._fold_groups(np.array(["S01", "S01_spiked_3", "HG002_spiked_0", "S02"], dtype=object),
                                    np.array(["1", "2", "7", "1"], dtype=object))
        self.assertEqual(groups.tolist(), ["S01", "S01", "HG002|7", "S02"])

    def test_another_table_of_the_same_people_holds_out_the_same_people(self):
        people = train._calibration_people(self.individual, self.chrom, 7)
        np.testing.assert_array_equal(train._calib_mask(self.individual, self.chrom, 7, people),
                                      train._calib_mask(self.individual, self.chrom, 7))
        # Another table with an extra person, where a fresh draw would hold out other people: with ``people`` it
        # holds out the same people and autosome.
        individual = np.concatenate([self.individual, ["S99"] * 23]).astype(object)
        chrom = np.concatenate([self.chrom, self.chrom[:23]]).astype(object)
        self.assertNotEqual(train._calibration_people(individual, chrom, 7), people)
        held, autosome = people
        always = np.isin(individual, train.ALWAYS_TRAIN_INDIVIDUALS)
        np.testing.assert_array_equal(train._calib_mask(individual, chrom, 7, people),
                                      np.isin(individual, held) | (always & (chrom == autosome)))


class CapTest(unittest.TestCase):
    def test_caps_to_requested_size(self):
        idx = np.arange(100)
        out = train._cap(idx, 10, seed=1)
        self.assertEqual(out.size, 10)
        self.assertTrue(set(out).issubset(set(idx)))
        self.assertTrue(np.array_equal(out, np.sort(out)))  # sorted

    def test_deterministic_given_seed(self):
        idx = np.arange(100)
        np.testing.assert_array_equal(train._cap(idx, 10, seed=7), train._cap(idx, 10, seed=7))

    def test_no_cap_or_cap_above_size_is_a_no_op(self):
        idx = np.arange(5)
        np.testing.assert_array_equal(train._cap(idx, None, seed=1), idx)
        np.testing.assert_array_equal(train._cap(idx, 0, seed=1), idx)
        np.testing.assert_array_equal(train._cap(idx, 100, seed=1), idx)


class OutOfFoldGateOnAnotherTableTest(unittest.TestCase):
    """_out_of_fold_gate_fires with ``scored``: heads fit on the direction table's halves judge the other table."""

    def test_each_scored_row_is_judged_by_the_head_fit_on_the_other_half(self):
        people = ["P%02d" % i for i in range(8)]
        fit_df = pd.DataFrame({"person": np.repeat(people, 5), "motif_size": 3.0, "eh": 10.0, "dir_code": 0})
        score_df = pd.DataFrame({"person": np.repeat(people, 3), "motif_size": 3.0, "eh": 10.0})
        fit_pool, score_pool = np.arange(len(fit_df)), np.arange(len(score_df))
        fit_groups, score_groups = fit_df["person"].to_numpy(object), score_df["person"].to_numpy(object)

        def fake_train_direction(X, *args, **kwargs):
            return set(X["person"])          # the head remembers whose rows it was fit on

        def fake_p_ok_and_raw(dmodel, df, idx, branch):
            # pOk < 0.5 (the gate fires) only when the head never saw the scored row's person; the raw
            # TOO_LONG probability records the scored row's position so its placement can be checked.
            seen = np.isin(df["person"].to_numpy(object)[idx], list(dmodel))
            return np.where(seen, 1.0, 0.0), np.column_stack([np.zeros(idx.size), idx, np.zeros(idx.size)])

        with mock.patch.object(train.features, "build_matrix", side_effect=lambda df, branch, names=None: (df, names)), \
             mock.patch.object(train.M, "train_direction", side_effect=fake_train_direction), \
             mock.patch.object(train, "_predict_p_ok_and_raw_in_chunks", side_effect=fake_p_ok_and_raw):
            fires, oof_raw = train._out_of_fold_gate_fires(fit_df, fit_pool, fit_groups, "quick", fit_pool[:0], None,
                                                           scored=(score_df, score_pool, score_groups),
                                                           direction_head_options={"train_cap": None})
        self.assertEqual(fires.size, len(score_df))
        self.assertTrue(fires.all())
        np.testing.assert_array_equal(oof_raw[:, 1], score_pool)   # each row's out-of-fold probabilities, in place


class TrainingPopulationOptionTest(unittest.TestCase):
    """--training-population: a non-default population goes into the default output name."""

    def test_non_default_choices_get_their_own_default_output_name(self):
        today = train._default_out()
        names = {train._default_out(population) for population in ("variant_loci", "all_loci")}
        self.assertEqual(len(names), 2)  # no two choices overwrite each other's model
        self.assertIn(today, names)
        date = os.path.basename(today).split(".")[1]
        for name in names:  # the date stays the last token before .json.gz, where compare_models reads it
            self.assertTrue(name.endswith(".%s.json.gz" % date), name)


def _training_table(table_marker, variant_locus_pattern, extra_people=()):
    """One synthetic quick training table: per person and chromosome, one row per entry of ``variant_locus_pattern``.

    The people are ``train.ALWAYS_TRAIN_INDIVIDUALS``, eight others and ``extra_people``, on chromosomes 1 and 2; every
    row's ``t`` is ``table_marker``.
    """
    people = ["HG002", "CHM1_CHM13"] + ["S%02d" % i for i in range(8)] + list(extra_people)
    rows = []
    for person in people:
        for chrom in ("1", "2"):
            for variant_locus in variant_locus_pattern:
                row = {c: 1.0 for c in features.FULL_FEATURES if c not in features.ENGINEERED_FEATURES}
                row.update({"ci_start": 1.0, "ci_end": 2.0, "t": table_marker, "dir_code": features.OK,
                            "chrom": chrom, "genotyping_regime": "quick", "individual": person,
                            "representative": True, "variant_locus": variant_locus})
                rows.append(row)
    return pd.DataFrame(rows)


def _fit_heads_arguments(tables_by_subdir, train_cap=None, **fit_genotyping_regime_kwargs):
    """Runs train.fit_genotyping_regime("quick", ...) at ``train_cap`` with ``fit_genotyping_regime_kwargs`` on a data
    dir holding each table of ``tables_by_subdir`` (``{parquet subdir: table}``) as ``<subdir>/quick.parquet``, and
    returns the arguments it calls fit_heads with: ``df``, ``train_pool``, ``calib_rows``, ``fold_groups`` and the
    keyword arguments."""
    captured = {}

    def fake_fit_heads(df, train_pool, calib_rows, fold_groups, *args, **kwargs):
        captured.update(df=df, train_pool=train_pool, calib_rows=calib_rows, fold_groups=fold_groups, **kwargs)
        raise StopIteration

    with tempfile.TemporaryDirectory() as d:
        for subdir, table in tables_by_subdir.items():
            os.makedirs(os.path.join(d, subdir))
            table.to_parquet(os.path.join(d, subdir, "quick.parquet"))
        with mock.patch.object(train, "fit_heads", side_effect=fake_fit_heads), contextlib.suppress(StopIteration):
            train.fit_genotyping_regime("quick", d, train_cap, **fit_genotyping_regime_kwargs)
    return captured


class ColumnsToReadTest(unittest.TestCase):
    def test_reads_the_feature_inputs_and_the_extra_columns_the_table_has_in_its_order(self):
        table = _training_table(0.0, (True,))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "quick.parquet")
            table.assign(unused=0.0).to_parquet(path)
            columns = train._columns_to_read(path, ("t", "chrom", "not_in_the_table"))
        self.assertEqual(columns, [c for c in table.columns if c not in (
            "dir_code", "genotyping_regime", "individual", "representative", "variant_locus")])


class LengthHeadTableOptionTest(unittest.TestCase):
    """fit_genotyping_regime with length_head_parquet_subdir: the q-median head's rows come from the other table."""

    @staticmethod
    def _rows(table_marker, rows_per_person, extra_people=()):
        """A training table without the variant_locus column."""
        return _training_table(table_marker, (True,) * rows_per_person, extra_people).drop(columns="variant_locus")

    def test_q_median_rows_come_from_the_other_table_without_the_calibration_people(self):
        # The length table has extra people, so a fresh draw on it would hold out other people.
        captured = _fit_heads_arguments({"parquet_all_loci": self._rows(0.0, 3),
                                         "parquet": self._rows(9.0, 2, ("S98", "S99"))},
                                        parquet_subdir="parquet_all_loci", length_head_parquet_subdir="parquet")
        length_df, length_pool, length_groups = captured["length_head_table"]
        self.assertEqual(set(length_df["t"]), {9.0})                  # the variant-locus table's rows
        direction_df, direction_pool = captured["df"], captured["train_pool"]
        others = set(direction_df["individual"]) - set(train.ALWAYS_TRAIN_INDIVIDUALS)
        held = others - set(direction_df["individual"].to_numpy()[direction_pool])
        self.assertEqual(len(held), train.N_CALIB_INDIVIDUALS)
        self.assertNotEqual(set(train._calibration_people(length_df["individual"].to_numpy(object),
                                                          length_df["chrom"].to_numpy(object), train.SEED)[0]), held)
        length_trained = set(length_df["individual"].to_numpy()[length_pool])
        self.assertFalse(held & length_trained)                       # the same people are held out ...
        self.assertTrue({"S98", "S99"} <= length_trained)             # ... and the extra people are trained on
        self.assertEqual(len(length_groups), len(length_df))

    def test_the_same_table_for_both_heads_passes_no_length_table(self):
        captured = _fit_heads_arguments({"parquet": self._rows(0.0, 1)}, parquet_subdir="parquet",
                                        length_head_parquet_subdir="parquet")
        self.assertIsNone(captured["length_head_table"])

    def test_a_different_length_head_population_gets_its_own_default_output_name(self):
        name = train._default_out("all_loci", "variant_loci")
        self.assertIn("_all_loci_length_head_variant_loci.", name)
        self.assertEqual(train._default_out("all_loci", "all_loci"), train._default_out("all_loci"))


class HomRefLocusDirectionTrainingRowsTest(unittest.TestCase):
    """--hom-ref-locus-direction-training-rows: the variant-locus recipe's direction rows plus hom-ref-locus rows."""

    def test_the_frame_holds_the_variant_table_then_hom_ref_rows_and_calibration_stays_on_all_loci(self):
        all_loci, variant_loci = _training_table(0.0, (True, False, False)), _training_table(9.0, (True,))
        captured = _fit_heads_arguments({"parquet_all_loci": all_loci, "parquet": variant_loci},
                                        parquet_subdir="parquet_all_loci", length_head_parquet_subdir="parquet",
                                        hom_ref_locus_direction_training_rows=7)
        df, train_pool, calib_rows = captured["df"], captured["train_pool"], captured["calib_rows"]
        self.assertEqual(captured["hom_ref_locus_direction_training_rows"], 7)
        people = train._calibration_people(all_loci["individual"].to_numpy(object), all_loci["chrom"].to_numpy(object),
                                           train.SEED)
        held = people[0]
        # The variant table's pool keeps its own positions, so its quota sample is the variant-locus recipe's.
        variant_pool = np.where(~train._calib_mask(variant_loci["individual"].to_numpy(object),
                                                   variant_loci["chrom"].to_numpy(object), train.SEED, people))[0]
        np.testing.assert_array_equal(train_pool[:variant_pool.size], variant_pool)
        self.assertEqual(set(df["t"].iloc[:len(variant_loci)]), {9.0})
        hom_ref = df.iloc[train_pool[variant_pool.size:]]
        self.assertEqual(set(hom_ref["t"]), {0.0})
        self.assertFalse(hom_ref["variant_locus"].any())               # never the all-loci table's variant rows
        self.assertEqual(len(hom_ref), (8 - len(held)) * 2 * 2 + 2 * 2)  # both hom-ref rows of every trained chromosome
        self.assertFalse(set(df.iloc[train_pool]["individual"]) & set(held))
        calibration = df.iloc[calib_rows]
        self.assertEqual(set(calibration["t"]), {0.0})                  # calibration rows still come from all loci
        self.assertTrue(set(calibration["individual"]) <= set(held) | set(train.ALWAYS_TRAIN_INDIVIDUALS))
        self.assertEqual(len(calibration), 3 * (2 * len(held) + 2))      # their 3 rows per chromosome, all of them
        self.assertFalse(set(calib_rows) & set(train_pool))
        length_df, length_pool, length_groups = captured["length_head_table"]
        self.assertIs(length_df, df)                                    # q-median rows: the variant table's pool only
        np.testing.assert_array_equal(length_pool, variant_pool)
        self.assertIs(length_groups, captured["fold_groups"])

    def test_with_a_full_train_cap_fit_heads_gets_the_full_size_settings_and_the_full_train_cap(self):
        captured = _fit_heads_arguments({"parquet_all_loci": _training_table(0.0, (True, False, False)),
                                         "parquet": _training_table(9.0, (True,))}, train_cap=1000,
                                        parquet_subdir="parquet_all_loci", length_head_parquet_subdir="parquet",
                                        hom_ref_locus_direction_training_rows=8, spiked_sample_weight=20,
                                        full_train_cap=4000)
        # Each direction head scales them to its own pool (DirectionSettingsAtTrainCapTest).
        self.assertEqual((captured["hom_ref_locus_direction_training_rows"], captured["spiked_sample_weight"],
                          captured["full_train_cap"]), (8, 20, 4000))

    def test_variant_locus_rows_keep_their_own_cap_and_hom_ref_rows_get_theirs_in_every_direction_head(self):
        people = ["P%02d" % i for i in range(8)]
        df = pd.DataFrame({"person": np.repeat(people, 4), "motif_size": 3.0, "eh": 10.0, "dir_code": features.OK,
                           "t": 0.0, "variant_locus": np.tile([True, False, False, False], len(people))})
        pool = np.arange(len(df))
        variant_locus_rows = pool[df["variant_locus"].to_numpy(bool)]
        np.testing.assert_array_equal(
            np.intersect1d(train.direction_training_rows(df, pool, 5, 3), variant_locus_rows),
            train.dataset.quota_sample(df["motif_size"].to_numpy(float), df["eh"].to_numpy(float), variant_locus_rows,
                                       5, train.SEED))
        direction_rows, q_median_rows = [], []

        def fake_train_direction(X, *args, **kwargs):
            direction_rows.append((len(X), int(X["variant_locus"].sum())))   # (rows, variant-locus rows)
            return None

        def fake_train_q_median(X, *args, **kwargs):
            q_median_rows.append(len(X))
            return None

        for hom_ref_locus_rows in (3, None):
            direction_rows.clear()
            q_median_rows.clear()
            with _stubbed_fit_heads_collaborators(fake_train_direction, fake_train_q_median):
                train.fit_heads(df, pool, pool[:4], df["person"].to_numpy(object), "quick", 5, (5, 5), "test",
                                hom_ref_locus_direction_training_rows=hom_ref_locus_rows)
            if hom_ref_locus_rows is None:
                self.assertEqual([n for n, _ in direction_rows], [5, 5, 5])   # one quota sample of 5 rows each
            else:
                # Exported head: 5 of the 8 variant-locus rows + 3 hom-ref rows; each gating head (4 people): its 4
                # variant-locus rows + 3 hom-ref rows.
                self.assertEqual(direction_rows, [(8, 5), (7, 4), (7, 4)])
            self.assertEqual(q_median_rows, [5])                                # the cap still limits the q-median head

    def test_the_option_gets_its_own_default_output_name(self):
        name = train._default_out("all_loci", "variant_loci", 500000)
        self.assertIn("_length_head_variant_loci_variant_locus_direction_rows_plus_500000_hom_ref_locus_rows.", name)

    def test_the_option_is_refused_without_both_tables_or_with_no_rows(self):
        for argv in (["train.py", "--hom-ref-locus-direction-training-rows", "500000"],
                     ["train.py", "--training-population", "all_loci", "--hom-ref-locus-direction-training-rows", "5"],
                     ["train.py", "--training-population", "all_loci", "--length-head-training-population",
                      "variant_loci", "--hom-ref-locus-direction-training-rows", "0"],
                     ["train.py", "--hom-ref-importance-weight", "ratio"]):
            with mock.patch("sys.argv", argv), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                train.main()

    def test_hom_ref_importance_weights_restore_target_ratio_and_normalize_mean_to_one(self):
        var_mask = np.array([True] * 60 + [False] * 10)  # 6:1 var:hom in training
        w_ratio = train.hom_ref_importance_weights(var_mask, target_hom_to_var_ratio=4.0, mode="ratio")
        self.assertAlmostEqual(float(w_ratio.mean()), 1.0, places=9)
        # Total hom weight / total var weight must equal target ratio 4.0
        self.assertAlmostEqual(float(w_ratio[~var_mask].sum() / w_ratio[var_mask].sum()), 4.0, places=9)

        w_sqrt = train.hom_ref_importance_weights(var_mask, target_hom_to_var_ratio=4.0, mode="sqrt_ratio")
        self.assertAlmostEqual(float(w_sqrt.mean()), 1.0, places=9)
        # Each hom row gets sqrt(4.0 * 60 / 10) = sqrt(24) times each var row's weight
        self.assertAlmostEqual(float(w_sqrt[~var_mask][0] / w_sqrt[var_mask][0]), np.sqrt(24.0), places=9)

        self.assertIsNone(train.hom_ref_importance_weights(var_mask, target_hom_to_var_ratio=4.0, mode="none"))
        self.assertIn("_hom_ref_weight_ratio.", train._default_out(hom_ref_importance_weight="ratio"))


class QuotaByMotifSizeCategoryTest(unittest.TestCase):
    """--quota-by-motif-size-category: every head's quota sample uses the motif-size categories."""

    def test_every_head_samples_by_category_only_when_asked(self):
        people = ["P%02d" % i for i in range(8)]
        df = pd.DataFrame({"person": np.repeat(people, 4), "motif_size": 3.0, "eh": 10.0, "dir_code": features.OK,
                           "t": 0.0})
        pool = np.arange(len(df))
        real_quota_sample = train.dataset.quota_sample
        for by_category in (True, False):
            flags = []

            def recording_quota_sample(motif, eh, idx, cap, seed, by_motif_size_category=False):
                flags.append(by_motif_size_category)
                return real_quota_sample(motif, eh, idx, cap, seed, by_motif_size_category)

            with mock.patch.object(train.dataset, "quota_sample", side_effect=recording_quota_sample), \
                 _stubbed_fit_heads_collaborators():
                train.fit_heads(df, pool, pool[:4], df["person"].to_numpy(object), "quick", 5, (5, 5), "test",
                                quota_by_motif_size_category=by_category)
            # The exported direction head, the two gating heads and the q-median head.
            self.assertEqual(flags, [by_category] * 4)

    def test_the_option_gets_its_own_default_output_name(self):
        self.assertIn("_quota_by_motif_size_category.", train._default_out(quota_by_motif_size_category=True))
        self.assertEqual(train._default_out(quota_by_motif_size_category=False), train._default_out())


class FullNonspanningTooLongTooShortBalancingTest(unittest.TestCase):
    """--full-nonspanning-balance-too-long-and-too-short-by-called-size: the full_nonspanning regime's direction heads
    and their TOO_LONG / TOO_SHORT calibrators give too-long and too-short rows equal weight per called-size bin."""

    def test_each_bin_gets_equal_too_long_and_too_short_weight(self):
        OK, LONG, SHORT = features.OK, features.TOO_LONG, features.TOO_SHORT
        called_bp = np.array([100, 100, 160, 160, 160, 170, 199, 260, 260, 900, 900, 900, 900, 1200, np.nan, np.nan])
        dir_code = np.array([LONG, SHORT, LONG, LONG, LONG, SHORT, OK, LONG, OK, LONG, LONG, LONG, SHORT, SHORT,
                             LONG, SHORT])
        weights = train.too_long_too_short_balancing_weights(called_bp, dir_code)
        # 150-200 bp: 3 too long, 1 too short -> each class carries 2; 250-300 bp has no too-short row; 450+ bp:
        # 3 too long, 2 too short -> each carries 2.5; below 150 bp, OK and no called size: 1.
        np.testing.assert_allclose(weights, [1, 1, 2 / 3, 2 / 3, 2 / 3, 2, 1, 1, 1, 2.5 / 3, 2.5 / 3, 2.5 / 3, 1.25,
                                             1.25, 1, 1])
        balanced = called_bp >= 450
        self.assertAlmostEqual(weights[balanced & (dir_code == LONG)].sum(), weights[balanced & (dir_code == SHORT)].sum())
        self.assertAlmostEqual(weights[balanced].sum(), balanced.sum())

    def _fit_heads_weights(self, balance):
        """Runs fit_heads on 8 people whose calls are 300 bp (3 too long, 1 too short each) and returns the training
        and calibration weights each direction head got: the exported head first, then the two gating heads."""
        people = ["P%02d" % i for i in range(8)]
        df = pd.DataFrame({"person": np.repeat(people, 4), "motif_size": 3.0, "eh": 100.0, "t": 0.0,
                           "dir_code": np.tile([features.TOO_LONG] * 3 + [features.TOO_SHORT], len(people))})
        pool = np.arange(len(df))
        weights_by_head = []

        def fake_train_direction(X, y, *args, **kwargs):
            weights_by_head.append((kwargs["sample_weight"], kwargs["too_long_too_short_calibration_weight"]))
            return None

        with _stubbed_fit_heads_collaborators(fake_train_direction), mock.patch("builtins.print"):
            train.fit_heads(df, pool, pool[:8], df["person"].to_numpy(object), "full", None, (5, 5), "test",
                            balance_too_long_and_too_short_by_called_size=balance)
        return weights_by_head

    def test_the_exported_and_the_gating_heads_and_their_calibrators_are_weighted(self):
        weights_by_head = self._fit_heads_weights(True)
        self.assertEqual(len(weights_by_head), 3)
        expected_calibration = np.tile([2 / 3] * 3 + [2.0], 2)
        for training_weights, calibration_weights in weights_by_head:
            np.testing.assert_allclose(training_weights, np.tile([2 / 3] * 3 + [2.0], training_weights.size // 4))
            np.testing.assert_allclose(calibration_weights, expected_calibration)
        self.assertEqual(self._fit_heads_weights(False), [(None, None)] * 3)

    def test_only_the_full_nonspanning_regime_is_balanced(self):
        balance_by_regime = {}

        def fake_fit_genotyping_regime(genotyping_regime, *args, **kwargs):
            balance_by_regime[genotyping_regime] = kwargs["balance_too_long_and_too_short_by_called_size"]
            return None, None, features.GENOTYPING_REGIME_BRANCH[genotyping_regime], ["motif_size"], None

        _run_main(["--full-nonspanning-balance-too-long-and-too-short-by-called-size"], fake_fit_genotyping_regime)
        self.assertEqual(balance_by_regime, {features.GENOTYPING_REGIME_QUICK: False,
                                             features.GENOTYPING_REGIME_FULL_SPANNING: False,
                                             features.GENOTYPING_REGIME_FULL_NONSPANNING: True})

    def test_the_option_gets_its_own_default_output_name(self):
        self.assertIn("_full_nonspanning_too_long_too_short_balanced_by_called_size.",
                      train._default_out(full_nonspanning_balance_too_long_and_too_short_by_called_size=True))
        self.assertEqual(train._default_out(full_nonspanning_balance_too_long_and_too_short_by_called_size=False),
                         train._default_out())


class SpikedSampleDirectionWeightTest(unittest.TestCase):

    def test_multiplies_the_weight_of_spiked_samples_rows_only(self):
        df = pd.DataFrame({"individual": ["HG002", "HG002_spiked_7", "HG00438", "HG00438_spiked_12"],
                           "dir_code": [0, 1, 0, 2]})
        weights = train.direction_head_sample_weights(df, np.array([0, 1, 3]), spiked_sample_weight=50)
        np.testing.assert_array_equal(weights, [1.0, 50.0, 50.0])

    def test_leaves_the_head_unweighted_without_it(self):
        df = pd.DataFrame({"individual": ["HG002_spiked_7"], "dir_code": [0]})
        self.assertIsNone(train.direction_head_sample_weights(df, np.array([0])))


class DirectionSettingsAtTrainCapTest(unittest.TestCase):
    # 1000 real variant-locus rows called 30 bp, 20 spiked rows called 300 bp (another quota cell), 600 hom-ref-locus
    # rows. At 2000 + 600 rows every row trains; at 220 the quota sample keeps the 20 spiked rows and 200 others, plus
    # 129 hom-ref-locus rows: the full-size fit's 600 per 1020 variant-locus rows.
    DF = pd.DataFrame({"individual": ["HG002"] * 1000 + ["HG002_spiked_7"] * 20 + ["HG002"] * 600,
                       "motif_size": 3.0, "eh": [10.0] * 1000 + [100.0] * 20 + [10.0] * 600,
                       "dir_code": features.OK, "variant_locus": [True] * 1020 + [False] * 600})

    def _settings(self, df, hom_ref_locus_rows, spiked_sample_weight):
        return train.direction_settings_at_train_cap(df, np.arange(len(df)), train.SEED, 220, 2000, hom_ref_locus_rows,
                                                     spiked_sample_weight)

    def test_spiked_rows_keep_their_share_of_the_training_weight_and_hom_ref_rows_their_ratio_to_variant_rows(self):
        hom_ref_locus_rows, weight = self._settings(self.DF, 600, 20)
        self.assertEqual(hom_ref_locus_rows, round(600 * 220 / 1020))
        self.assertAlmostEqual(20 * 20 / (20 * 20 + 1600), weight * 20 / (weight * 20 + 200 + 129))

    def test_without_hom_ref_locus_rows_the_whole_pool_is_one_quota_sample(self):
        hom_ref_locus_rows, weight = self._settings(self.DF[:1020].drop(columns="variant_locus"), None, 20)
        self.assertIsNone(hom_ref_locus_rows)
        self.assertAlmostEqual(weight, 20 * (20 / 1000) / (20 / 200))

    def test_an_unset_weight_is_scaled_as_a_weight_of_1_and_any_weight_is_kept_without_spiked_rows(self):
        _, weight = self._settings(self.DF, 600, None)
        self.assertAlmostEqual(20 / (20 + 1600), weight * 20 / (weight * 20 + 200 + 129))
        no_spiked = self.DF.assign(individual="HG002")
        self.assertEqual(self._settings(no_spiked, 600, 20), (129, 20))
        self.assertEqual(self._settings(no_spiked, 600, None), (129, None))

    def test_every_direction_head_keeps_the_proportions_of_a_full_size_fit_of_its_own_pool(self):
        # 8 people, each with 30 real variant-locus rows called 30 bp, 15 hom-ref-locus rows and a spiked sample with
        # 2 * i variant-locus rows called 300 bp, so the gating heads' halves have other spiked shares than the whole
        # pool. At the full train cap every row of a pool trains; at 120 the quota sample keeps the spiked rows whole.
        people = ["P%02d" % i for i in range(8)]
        df = pd.DataFrame({
            "individual": [p for p in people for _ in range(45)] + [p + "_spiked_0" for i, p in enumerate(people)
                                                                   for _ in range(2 * i)],
            "motif_size": 3.0, "eh": [10.0] * 360 + [100.0] * 56, "dir_code": features.OK, "t": 0.0,
            "variant_locus": ([True] * 30 + [False] * 15) * 8 + [True] * 56})
        pool, groups = np.arange(len(df)), train._persons_of_samples(df["individual"].to_numpy(object))
        variant, spiked = df["variant_locus"].to_numpy(bool), df["individual"].str.contains("_spiked_").to_numpy()
        for spiked_sample_weight, full_size_weight in ((20, 20), (None, 1)):
            heads = []

            def fake_train_direction(X, y, *args, **kwargs):
                heads.append((X.index.to_numpy(), kwargs["sample_weight"]))

            with _stubbed_fit_heads_collaborators(fake_train_direction), mock.patch("builtins.print"):
                train.fit_heads(df, pool, pool[:4], groups, "quick", 120, (5, 5), "test",
                                hom_ref_locus_direction_training_rows=10_000, spiked_sample_weight=spiked_sample_weight,
                                full_train_cap=10_000)
            full_size_spiked_shares = []
            for rows, weights in heads:   # the exported head, then the two gating heads
                head_pool = np.isin(groups, list(set(groups[rows])))
                self.assertEqual((~variant[rows]).sum(), round((head_pool & ~variant).sum() * variant[rows].sum()
                                                               / (head_pool & variant).sum()))
                n_spiked = (head_pool & spiked).sum()
                full_size_spiked_shares.append(full_size_weight * n_spiked / (
                    full_size_weight * n_spiked + (head_pool & ~spiked).sum()))
                self.assertAlmostEqual(weights[spiked[rows]].sum() / weights.sum(), full_size_spiked_shares[-1])
            self.assertEqual(len(set(np.round(full_size_spiked_shares, 9))), 3)


class RecipeTest(unittest.TestCase):
    DEFAULTS = {"training_population": "variant_loci", "length_head_training_population": None,
                "hom_ref_locus_direction_training_rows": None, "quota_by_motif_size_category": False,
                "full_nonspanning_balance_too_long_and_too_short_by_called_size": False,
                "hom_ref_importance_weight": "none", "direction_calibration": None,
                "spiked_sample_direction_weight": None}

    def test_each_regime_gets_the_defaults_updated_with_its_own_settings_in_canonical_order(self):
        recipe = {"full_nonspanning": {"direction_calibration": "full_logit"},
                  "quick": {"training_population": "all_loci", "length_head_training_population": "variant_loci",
                            "hom_ref_locus_direction_training_rows": 500000, "hom_ref_importance_weight": "sqrt_ratio"}}
        settings = train.regime_settings_from_recipe(recipe)
        self.assertEqual(list(settings), ["quick", "full_nonspanning"])
        self.assertEqual(settings["full_nonspanning"], dict(self.DEFAULTS, direction_calibration="full_logit"))
        self.assertEqual(settings["quick"]["hom_ref_importance_weight"], "sqrt_ratio")
        self.assertIsNone(settings["quick"]["direction_calibration"])

    def test_refuses_unknown_regimes_settings_and_settings_that_dont_go_together(self):
        with self.assertRaisesRegex(ValueError, "unknown genotyping regimes"):
            train.regime_settings_from_recipe({"fast": {}})
        with self.assertRaisesRegex(ValueError, "unknown settings"):
            train.regime_settings_from_recipe({"quick": {"train_cap": 5}})
        with self.assertRaisesRegex(ValueError, "requires hom_ref_locus_direction_training_rows"):
            train.regime_settings_from_recipe({"quick": {"hom_ref_importance_weight": "ratio"}})

    def test_refuses_balancing_with_a_logit_calibration_which_would_ignore_the_calibration_weights(self):
        balanced = {"full_nonspanning_balance_too_long_and_too_short_by_called_size": True}
        for calibration in ("logit", "full_logit"):
            with self.assertRaisesRegex(ValueError, "weights only the isotonic calibration"):
                train.regime_settings_from_recipe(
                    {"full_nonspanning": dict(balanced, direction_calibration=calibration)})
            with mock.patch("sys.argv", ["train.py", "--full-nonspanning-balance-too-long-and-too-short-by-called-size",
                                         "--direction-calibration", calibration]), \
                 mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                train.main()
        for calibration in ("isotonic", None):
            settings = train.regime_settings_from_recipe(
                {"full_nonspanning": dict(balanced, direction_calibration=calibration)})["full_nonspanning"]
            self.assertEqual(settings["direction_calibration"], calibration)

    def test_fit_genotyping_regime_gets_each_setting_and_balances_only_full_nonspanning(self):
        settings = dict(self.DEFAULTS, training_population="all_loci", length_head_training_population="variant_loci",
                        hom_ref_locus_direction_training_rows=500, quota_by_motif_size_category=True,
                        full_nonspanning_balance_too_long_and_too_short_by_called_size=True,
                        hom_ref_importance_weight="sqrt_ratio", direction_calibration="isotonic",
                        spiked_sample_direction_weight=20.0)
        population = train.dataset.BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION
        for regime in features.GENOTYPING_REGIMES:
            with mock.patch.object(train, "fit_genotyping_regime") as fit:
                train.fit_genotyping_regime_from_settings(regime, "data", 1000, settings, exclude_chroms={"1"},
                                                          full_train_cap=3000)
            fit.assert_called_once_with(
                regime, "data", 1000, parquet_subdir=population["all_loci"],
                length_head_parquet_subdir=population["variant_loci"], hom_ref_locus_direction_training_rows=500,
                quota_by_motif_size_category=True,
                balance_too_long_and_too_short_by_called_size=regime == features.GENOTYPING_REGIME_FULL_NONSPANNING,
                hom_ref_importance_weight="sqrt_ratio", direction_calibration="isotonic", spiked_sample_weight=20.0,
                exclude_chroms={"1"}, full_train_cap=3000)


class TrainingProvenanceTest(unittest.TestCase):

    def test_records_the_command_each_regimes_tables_and_the_code_version(self):
        # Each regime reads only its own branch's tables; parquet_all_loci/full.parquet is read by neither regime, so
        # it is not written and would fail the hashing if it were read.
        tables = ("parquet/quick.parquet", "parquet/full.parquet", "parquet_all_loci/quick.parquet")
        with tempfile.TemporaryDirectory() as data_dir:
            for table in tables:
                os.makedirs(os.path.join(data_dir, os.path.dirname(table)), exist_ok=True)
                with open(os.path.join(data_dir, table), "w") as f:
                    f.write(table)
            provenance = train.training_provenance(
                data_dir, {"quick": dict(train.RECIPE_DEFAULTS, training_population="all_loci",
                                         length_head_training_population="variant_loci"),
                           "full_nonspanning": train.RECIPE_DEFAULTS}, ["--recipe", "recipe.json"])
        sha256 = {table: hashlib.sha256(table.encode()).hexdigest() for table in tables}
        self.assertEqual(provenance["quick"]["training_table_sha256"],
                         {table: sha256[table]
                          for table in ("parquet/quick.parquet", "parquet_all_loci/quick.parquet")})
        self.assertEqual(provenance["full_nonspanning"]["training_table_sha256"],
                         {"parquet/full.parquet": sha256["parquet/full.parquet"]})
        for record in provenance.values():
            self.assertEqual(record["command"], "train.py --recipe recipe.json")
            self.assertEqual(record["data_dir"], os.path.basename(os.path.abspath(data_dir)))
            self.assertNotIn(os.path.expanduser("~"), json.dumps(record))
            self.assertRegex(record["model_repo_commit"], "^[0-9a-f]{40}$")
            self.assertIn("model_repo_uncommitted_diff_sha256", record)

    def test_main_takes_it_before_fitting_any_regime_and_adds_each_regimes_settings(self):
        calls = []

        def fake_training_provenance(data_dir, settings_by_regime, training_args):
            calls.append("provenance")
            return _empty_provenance(data_dir, settings_by_regime, training_args)

        def fake_fit_genotyping_regime(genotyping_regime, *args, **kwargs):
            calls.append(genotyping_regime)
            branch = features.GENOTYPING_REGIME_BRANCH[genotyping_regime]
            return None, None, branch, features.feature_names(branch), None

        written = _run_main([], fake_fit_genotyping_regime, fake_training_provenance)
        self.assertEqual(calls, ["provenance"] + list(features.GENOTYPING_REGIMES))
        self.assertEqual(written["training_provenance"][features.GENOTYPING_REGIME_QUICK],
                         {"settings": train.RECIPE_DEFAULTS, "train_cap": 1_000_000, "recipe": None})


class IterationsByRegimeTest(unittest.TestCase):
    def test_every_regime_has_positive_direction_and_q_median_sizes(self):
        self.assertEqual(set(train.ITERATIONS_BY_REGIME), set(features.GENOTYPING_REGIMES))
        for direction, q_median in train.ITERATIONS_BY_REGIME.values():
            self.assertGreater(direction, 0)
            self.assertGreater(q_median, 0)


class RegimesOptionTest(unittest.TestCase):
    def test_regimes_trains_only_requested_regimes_in_canonical_order(self):
        trained = []

        def fake_fit_genotyping_regime(genotyping_regime, *args, **kwargs):
            trained.append(genotyping_regime)
            branch = features.GENOTYPING_REGIME_BRANCH[genotyping_regime]
            return None, None, branch, features.feature_names(branch), None

        written = _run_main(["--regimes", "full_nonspanning", "full_spanning", "full_nonspanning"],
                            fake_fit_genotyping_regime)
        self.assertEqual(trained, [features.GENOTYPING_REGIME_FULL_SPANNING,
                                   features.GENOTYPING_REGIME_FULL_NONSPANNING])
        self.assertEqual(list(written["genotyping_regimes"]),
                         [features.GENOTYPING_REGIME_FULL_SPANNING,
                          features.GENOTYPING_REGIME_FULL_NONSPANNING])
        self.assertEqual(written["feature_names"]["quick"], features.QUICK_FEATURES)
        self.assertEqual(written["feature_names"]["full"], features.FULL_FEATURES)

    def test_direction_calibration_and_spiked_sample_weight_get_their_own_default_output_name(self):
        self.assertIn("_direction_calibration_full_logit.", train._default_out(direction_calibration="full_logit"))
        self.assertIn("_spiked_sample_direction_weight_20.",
                      train._default_out(spiked_sample_direction_weight=20.0))
        self.assertEqual(train._default_out(direction_calibration=None, spiked_sample_direction_weight=None),
                         train._default_out())

    def test_a_subset_of_regimes_gets_its_own_default_output_name(self):
        self.assertEqual(train._default_out(regimes=list(features.GENOTYPING_REGIMES)), train._default_out())
        name = train._default_out(regimes=[features.GENOTYPING_REGIME_QUICK])
        self.assertIn("_only_quick.", name)
        self.assertIn("_only_full_spanning_full_nonspanning.",
                      train._default_out(regimes=[features.GENOTYPING_REGIME_FULL_SPANNING,
                                                  features.GENOTYPING_REGIME_FULL_NONSPANNING]))


if __name__ == "__main__":
    unittest.main()
