import unittest

import numpy as np

from temporal_weighting import (
    exponential_half_life_weights,
    fit_recency_weighted_ridge,
    fit_weighted_ridge,
)


class TemporalWeightingTests(unittest.TestCase):
    def test_weights_use_training_window_half_span(self):
        weights = exponential_half_life_weights([0, 5, 10])
        np.testing.assert_allclose(weights, [0.25, 0.5, 1.0])

    def test_weighted_fit_emphasizes_recent_observations(self):
        times = np.arange(100, dtype=np.float64)
        design = np.ones((100, 1))
        target = np.where(times < 50, -1.0, 1.0)
        weights = exponential_half_life_weights(times)

        recent_beta = fit_weighted_ridge(
            design, target, weights, alpha=1.0
        )
        uniform_beta = fit_weighted_ridge(
            design, target, np.ones(100), alpha=1.0
        )

        self.assertGreater(recent_beta[0], 0.0)
        self.assertAlmostEqual(uniform_beta[0], 0.0, places=10)

    def test_recency_fit_ignores_held_out_rows(self):
        times = np.arange(120, dtype=np.float64)
        design = np.column_stack((np.ones(120), times / 120.0))
        target = 0.3 * design[:, 1]
        training = times < 80
        baseline = fit_recency_weighted_ridge(
            design, target, times, training, alpha=1.0
        )

        design[~training] = 1e6
        target[~training] = -1e6
        times[~training] = 1e9
        changed_holdout = fit_recency_weighted_ridge(
            design, target, times, training, alpha=1.0
        )

        np.testing.assert_allclose(changed_holdout, baseline)

    def test_rejects_unordered_training_times(self):
        with self.assertRaises(ValueError):
            exponential_half_life_weights([0, 2, 1])


if __name__ == "__main__":
    unittest.main()
