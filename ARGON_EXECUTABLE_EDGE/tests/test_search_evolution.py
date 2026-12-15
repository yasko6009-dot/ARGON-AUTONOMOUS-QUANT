import ast
import json
import math
import unittest
from pathlib import Path

import numpy as np

from program_evolution import (
    LEARNING_RULES,
    evaluate_program,
    evolve_program_sets,
    program_key,
    semantic_program_set_key,
)
from independent_sampling import (
    MIN_LABEL_GAP_MS,
    nonoverlapping_training_mask,
)


ROOT = Path(__file__).resolve().parents[1]
tree = ast.parse((ROOT / "engine.py").read_text())
definitions = {
    node.name: node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {
        "fit",
        "predict",
        "search",
        "development_pass",
        "learning_rule_probabilities",
    }
}
namespace = {
    "np": np,
    "math": math,
    "json": json,
    "TAIL": 301_000,
    "MIN_LABEL_GAP_MS": MIN_LABEL_GAP_MS,
    "LEARNING_RULES": LEARNING_RULES,
    "evaluate_program": evaluate_program,
    "evolve_program_sets": evolve_program_sets,
    "program_key": program_key,
    "semantic_program_set_key": semantic_program_set_key,
    "nonoverlapping_training_mask": nonoverlapping_training_mask,
}
exec(
    compile(
        ast.Module(
            body=[
                definitions[name]
                for name in (
                    "fit",
                    "predict",
                    "development_pass",
                    "learning_rule_probabilities",
                    "search",
                )
            ],
            type_ignores=[],
        ),
        str(ROOT / "engine.py"),
        "exec",
    ),
    namespace,
)


class SearchEvolutionTests(unittest.TestCase):
    def test_search_runs_bounded_symbolic_and_learning_rule_population(self):
        rng = np.random.default_rng(515)
        x = rng.normal(size=(360, 55))
        target = np.column_stack((
            .4 * x[:, 0] - .2 * x[:, 3] + .1 * x[:, 4],
            -.3 * x[:, 1] + .2 * x[:, 6],
        ))
        panel = {
            "t": np.arange(360, dtype=np.int64) * 15_000,
            "records": [
                (int(i * 15_000), f"symbol-{i}")
                for i in range(360)
            ],
            "X": x,
            "states": np.ones((360, 2)),
            "target": target,
        }
        fits = []
        real_fit = namespace["fit"]

        def capture_fit(panel, train, columns, alpha, programs, rule):
            model = real_fit(
                panel, train, columns, alpha, programs, rule
            )
            fits.append(model)
            return model

        def replay(_panel, _scores, _mask, _threshold):
            return ({
                "trades": 0,
                "unverifiable": 0,
                "net_usd": 0.,
                "stress": {"40": 0., "60": 0., "80": 0.},
            }, [])

        namespace["fit"] = capture_fit
        namespace["replay"] = replay
        namespace["paper_penalty"] = lambda *_args: 0.
        namespace["completed_paper_history"] = lambda: []
        candidate, state = namespace["search"](panel, {})

        self.assertIsNone(candidate)
        self.assertEqual(state["generation"], 1)
        self.assertEqual(state["stagnation_generations"], 0)
        self.assertEqual(len(fits), 54)
        self.assertEqual(
            sum(bool(model["programs"]) for model in fits), 6
        )
        self.assertEqual(
            {model["learning_rule"] for model in fits
             if model["programs"]},
            set(LEARNING_RULES),
        )
        self.assertLessEqual(len(state["parents"]), 8)

    def test_paper_allocation_shrinks_losses_and_never_rewards_no_trades(self):
        allocate = namespace["learning_rule_probabilities"]
        rules = ("ridge", "recency_weighted_ridge", "correlation")
        probabilities = allocate([
            {
                "learning_rule": "ridge",
                "metrics": {
                    "trades": 1,
                    "attempted": 2,
                    "unverifiable": 0,
                    "stress": {"40": -8., "60": -10., "80": -12.},
                },
            },
            {
                "learning_rule": "recency_weighted_ridge",
                "metrics": {
                    "trades": 0,
                    "attempted": 0,
                    "unverifiable": 0,
                    "stress": {"40": 0., "60": 0., "80": 0.},
                },
            },
        ], rules)

        self.assertAlmostEqual(sum(probabilities.values()), 1.)
        self.assertLess(probabilities["ridge"],
                        probabilities["recency_weighted_ridge"])
        self.assertGreaterEqual(
            min(probabilities.values()), 1. / (2 * len(rules))
        )


if __name__ == "__main__":
    unittest.main()
