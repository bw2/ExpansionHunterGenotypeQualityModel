import unittest

import pandas as pd

import features
import tune_regime_settings as tune


def _rows(**columns):
    n = len(next(iter(columns.values())))
    base = {"is_spiked": [False] * n, "representative": [True] * n, "variant_locus": [True] * n,
            "motif_size": [3] * n, "dir_code": [features.OK] * n, "true": [10.0] * n,
            "truth_reference_repeats": [10.0] * n, "p_ok": [0.9] * n, "p_too_long": [0.05] * n, "gated": [10.0] * n}
    base.update(columns)
    return pd.DataFrame(base)


class PooledMetricsTest(unittest.TestCase):
    def test_each_metric_counts_its_own_rows(self):
        rows = _rows(
            is_spiked=[True, True, False, False, False],
            variant_locus=[True, True, True, True, False],
            motif_size=[3, 3, 3, 1, 3],
            true=[20.0, 20.0, 12.0, 12.0, 10.0],
            truth_reference_repeats=[10.0, 10.0, 10.0, 10.0, 10.0],
            p_too_long=[0.7, 0.1, 0.0, 0.0, 0.0],
            p_ok=[0.2, 0.9, 0.9, 0.9, 0.3],
            gated=[20.0, 20.0, 11.0, 15.0, 10.0])
        m = tune.pooled_metrics(rows)
        self.assertEqual((m["E"], m["n_E"]), (0.5, 2))       # one of the two correct expanded spiked calls doubted
        self.assertEqual((m["M_nh"], m["M_h"]), (1.0, 3.0))  # real variant rows only
        self.assertEqual(m["F"], 1.0)                        # the real hom-ref correct call is flagged


class ChooseTest(unittest.TestCase):
    CANDIDATES = {"plain": {}, "weighted": {"spiked_sample_direction_weight": 20},
                  "heavier": {"spiked_sample_direction_weight": 100, "direction_calibration": "full_logit"}}

    def test_lowest_doubt_rate_among_candidates_within_one_percent_of_the_best_mae(self):
        metrics = {"plain": {"M_nh": 6.00, "M_h": 0.60, "E": 0.10, "F": 0.02},
                   "weighted": {"M_nh": 6.05, "M_h": 0.605, "E": 0.03, "F": 0.02},
                   "heavier": {"M_nh": 6.20, "M_h": 0.60, "E": 0.00, "F": 0.02}}  # 3.3% worse M_nh: out
        self.assertEqual(tune.choose(metrics, self.CANDIDATES), "weighted")

    def test_ties_in_doubt_rate_go_to_lower_flag_rate_then_fewer_settings(self):
        metrics = {"plain": {"M_nh": 6.0, "M_h": 0.6, "E": 0.030, "F": 0.02},
                   "weighted": {"M_nh": 6.0, "M_h": 0.6, "E": 0.028, "F": 0.02}}
        self.assertEqual(tune.choose(metrics, self.CANDIDATES), "plain")
        metrics["weighted"]["F"] = 0.01
        self.assertEqual(tune.choose(metrics, self.CANDIDATES), "weighted")


if __name__ == "__main__":
    unittest.main()
