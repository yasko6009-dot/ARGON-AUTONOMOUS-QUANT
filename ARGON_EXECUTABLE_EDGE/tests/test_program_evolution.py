import unittest

import numpy as np

from program_evolution import (
    MAX_PROGRAM_DEPTH,
    MAX_PROGRAM_SIZE,
    crossover_program,
    evaluate_program,
    evolve_program_sets,
    mutate_program,
    program_depth,
    program_key,
    program_size,
    random_program,
    semantic_program_key,
    semantic_program_set_key,
)


class ProgramEvolutionTests(unittest.TestCase):
    def test_operator_evaluation_is_finite_bounded_and_pointwise(self):
        x = np.array([
            [2., 0.],
            [4., 2.],
            [-3., -1.],
        ])
        program = ["div", ["mul", ["x", 0], ["x", 1]], ["x", 1]]
        result = evaluate_program(program, x)
        np.testing.assert_allclose(result, [0., 4., -3.])
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((np.abs(result) <= 10.).all())

        changed_future = x.copy()
        changed_future[-1] = [1e9, -1e9]
        changed = evaluate_program(program, changed_future)
        np.testing.assert_array_equal(result[:2], changed[:2])

    def test_zero_denominator_is_regularized_and_bad_programs_fail(self):
        x = np.array([[1.], [0.], [np.nan]])
        result = evaluate_program(["div", ["x", 0], ["x", 0]], x)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result[1], 0.)
        self.assertEqual(result[2], 0.)
        with self.assertRaises(ValueError):
            evaluate_program(["arbitrary", ["x", 0]], x)
        with self.assertRaises(ValueError):
            evaluate_program(["x", 1], x)

    def test_commutative_syntax_and_training_semantics_are_deduplicated(self):
        x = np.linspace(-1., 1., 101)
        features = np.column_stack((x, np.ones_like(x)))
        first = ["x", 0]
        shifted = ["add", ["x", 0], ["x", 1]]
        reversed_add = ["add", ["x", 1], ["x", 0]]

        self.assertEqual(
            program_key(shifted), program_key(reversed_add)
        )
        self.assertEqual(
            semantic_program_key(first, features),
            semantic_program_key(shifted, features),
        )
        self.assertEqual(
            semantic_program_set_key([first, shifted], features),
            semantic_program_set_key([shifted, first], features),
        )

    def test_mutation_and_crossover_respect_complexity_budget(self):
        rng = np.random.default_rng(21)
        parent_a = random_program(rng, 8)
        parent_b = random_program(rng, 8)
        for _ in range(50):
            child = mutate_program(parent_a, rng, 8)
            mixed = crossover_program(parent_a, parent_b, rng, 8)
            for candidate in (child, mixed):
                self.assertLessEqual(program_depth(candidate), MAX_PROGRAM_DEPTH)
                self.assertLessEqual(program_size(candidate), MAX_PROGRAM_SIZE)
                self.assertTrue(np.isfinite(
                    evaluate_program(candidate, np.ones((12, 8)))
                ).all())

    def test_population_is_seeded_reproducible_and_evolves_parents(self):
        seed = 919
        initial = random_program(np.random.default_rng(seed), 6)
        parents = [{"programs": [initial]}]
        first = evolve_program_sets(
            parents,
            np.random.default_rng(seed + 1),
            6,
            population=5,
            stagnation=4,
        )
        second = evolve_program_sets(
            parents,
            np.random.default_rng(seed + 1),
            6,
            population=5,
            stagnation=4,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        self.assertTrue(all(len(item) <= 4 for item in first))


if __name__ == "__main__":
    unittest.main()
