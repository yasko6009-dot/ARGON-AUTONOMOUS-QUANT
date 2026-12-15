import unittest

import numpy as np

from independent_sampling import nonoverlapping_training_mask


class IndependentSamplingTests(unittest.TestCase):
    def test_selected_training_labels_do_not_overlap_per_symbol(self):
        times = np.array(
            [0, 0, 15_000, 15_000, 300_000, 300_000,
             315_000, 315_000, 630_000],
            dtype=np.int64,
        )
        symbols = ["A", "B", "A", "B", "A", "B", "A", "B", "A"]
        selected = nonoverlapping_training_mask(
            times, symbols, np.ones(times.size, dtype=bool), 301_000
        )

        for symbol in set(symbols):
            chosen = times[selected & (np.asarray(symbols) == symbol)]
            self.assertTrue(np.all(np.diff(chosen) >= 301_000))

    def test_only_eligible_chronological_training_rows_are_selected(self):
        times = np.array([0, 15_000, 30_000, 315_000, 330_000])
        symbols = ["A"] * times.size
        eligible = np.array([True, True, False, True, False])
        selected = nonoverlapping_training_mask(
            times, symbols, eligible, 301_000
        )
        np.testing.assert_array_equal(selected, [True, False, False, True, False])

    def test_rejects_nonchronological_input(self):
        with self.assertRaises(ValueError):
            nonoverlapping_training_mask(
                [0, 2, 1], ["A", "A", "A"], [True] * 3, 3
            )


if __name__ == "__main__":
    unittest.main()
