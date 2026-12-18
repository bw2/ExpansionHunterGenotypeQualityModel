"""Tests for model_size_curves' size rule, validation split and curve computation."""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

import features
import model as M
import model_size_curves as C
import train


def _result(nonhomo, homo):
    ks = [100, 500, 1000, 4000]
    return {"gated_mae": {"val_known": {"nonhomo": [[k, v] for k, v in zip(ks, nonhomo)],
                                        "homo": [[k, v] for k, v in zip(ks, homo)]}}}


class SmallestWithinTest(unittest.TestCase):
    def test_both_strata_must_be_within_the_tolerance(self):
        r = _result([10.5, 10.1, 10.0, 10.0], [2.0, 1.04, 1.02, 1.0])
        self.assertEqual(C.smallest_within(r, 0.02), 1000)  # 500 is close on nonhomo but not homo
        self.assertEqual(C.smallest_within(r, 0.05), 500)
        self.assertEqual(C.smallest_within(r, 0.0), 4000)  # homopolymer error still falls after 1,000


class SplitTest(unittest.TestCase):
    def test_validation_people_are_never_calibration_and_unseen_is_by_chromosome(self):
        people = ["HG002", "CHM1_CHM13"] + ["S%02d" % i for i in range(25)]
        chroms = [str(c) for c in range(1, 23)]
        df = pd.DataFrame({"individual": [p for p in people for _ in chroms],
                           "chrom": [c for _ in people for c in chroms]})
        held_out, validation, unseen, calib = C.split(df)
        np.testing.assert_array_equal(held_out, validation)  # no spiked samples
        self.assertFalse((validation & calib).any())
        self.assertEqual(len(set(df["individual"][validation])), C.N_VALIDATION_PEOPLE)
        self.assertFalse(np.isin(df["individual"][validation], train.ALWAYS_TRAIN_INDIVIDUALS).any())
        self.assertEqual(set(df["chrom"][unseen]), set(C.UNSEEN_CHROMS))

    def test_works_when_every_person_outside_calibration_has_spiked_samples_and_holds_them_out(self):
        # The shipped tables' composition: every person but the calibration people has spiked samples.
        people = ["HG002", "CHM1_CHM13"] + ["S%02d" % i for i in range(25)]
        chroms = [str(c) for c in range(1, 23)]
        held, _ = train._calibration_people(np.array([p for p in people for _ in chroms], dtype=object),
                                            np.array([c for _ in people for c in chroms], dtype=object), C.SEED)
        spiked_people = [p for p in people if p not in held]
        samples = people + ["%s_spiked_%d" % (p, i) for p in spiked_people for i in range(2)]
        df = pd.DataFrame({"individual": [s for s in samples for _ in chroms],
                           "chrom": [c for _ in samples for c in chroms]})
        held_out, validation, _, calib = C.split(df)
        validated = set(df["individual"][validation])
        self.assertEqual(len(validated), C.N_VALIDATION_PEOPLE)
        self.assertTrue(validated <= set(spiked_people) - set(train.ALWAYS_TRAIN_INDIVIDUALS))
        # Every sample of a validation person, spiked or not, is held out of fitting; only the real ones are scored.
        self.assertEqual(set(df["individual"][held_out]),
                         validated | {"%s_spiked_%d" % (p, i) for p in validated for i in range(2)})
        self.assertFalse((held_out & calib).any())


class CurvesForRegimeTest(unittest.TestCase):
    """curves_for_regime end to end on a small synthetic pool, with train.fit_heads' stacked q-median head."""

    FEATURES = ["f0", "f1", "f2", "f3"]

    def _pool(self):
        rng = np.random.default_rng(0)
        people = ["HG002", "CHM1_CHM13"] + ["S%02d" % i for i in range(25)]
        chroms = ["1", "2", "3", "4", "5", "6", "7", "12"]
        n_per_cell = 12
        individual = np.repeat(people, len(chroms) * n_per_cell)
        n = individual.size
        df = pd.DataFrame(rng.normal(size=(n, len(self.FEATURES))), columns=self.FEATURES)
        true = rng.integers(5, 30, size=n).astype(float)
        t = 0.3 * df["f0"].to_numpy() + rng.normal(scale=0.1, size=n)
        s = df["f0"].to_numpy() + 0.5 * rng.normal(size=n)
        df = df.assign(individual=individual, chrom=np.tile(np.repeat(chroms, n_per_cell), len(people)),
                       true=true, eh=np.round(true * np.exp(t)), t=t, motif_size=rng.choice([1.0, 3.0], size=n),
                       dir_code=np.where(s > 0.3, features.TOO_LONG, np.where(s < -0.3, features.TOO_SHORT,
                                                                              features.OK)),
                       representative=True, genotyping_regime=features.GENOTYPING_REGIME_FULL_SPANNING)
        return df

    def test_runs_with_the_stacked_q_median_head_and_scores_every_cell(self):
        df = self._pool()
        with mock.patch.object(C, "load_regime", return_value=df), \
             mock.patch.object(C.features, "build_matrix",
                               side_effect=lambda d, branch, names=None: (d[self.FEATURES], self.FEATURES)), \
             mock.patch.object(train, "GATING_DIRECTION_ITERATIONS", 20), mock.patch("builtins.print"):
            result = C.curves_for_regime("unused", features.GENOTYPING_REGIME_FULL_SPANNING, 100, 200)
        self.assertEqual(set(result["gated_mae"]), {"train", "val_known", "val_new"})
        for cell in result["gated_mae"]:
            for s, _ in C.STRATA:
                self.assertEqual([k for k, _ in result["gated_mae"][cell][s]], [100])
                self.assertTrue(np.isfinite(result["gated_mae"][cell][s][0][1]))
            self.assertTrue(np.isfinite(result["log_loss"][cell][0][1]))
        self.assertGreater(result["gz_bytes_per_tree"], 0)

    def test_a_truncated_head_predicts_like_a_head_fit_to_that_length(self):
        df = self._pool()
        X, y = df[self.FEATURES].to_numpy(), df["dir_code"].to_numpy(int)
        long_head = M.train_direction(X, y, X, y, n_iter=30)["clf"]
        short_head = M.train_direction(X, y, X, y, n_iter=10)["clf"]
        np.testing.assert_allclose(C._truncated(long_head, 10).predict_proba(X), short_head.predict_proba(X))
        self.assertEqual(long_head.n_iter_, 30)  # the original is left whole


if __name__ == "__main__":
    unittest.main()
