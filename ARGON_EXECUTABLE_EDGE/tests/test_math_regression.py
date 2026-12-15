import ast
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from program_evolution import (
    LEARNING_RULES,
    evaluate_program,
    program_key,
)


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine.py"
FUNCTION_NAMES = {
    "completed_paper_history",
    "development_pass",
    "fit",
    "learning_rule_probabilities",
    "paper_penalty",
    "predict",
    "replay_counterfactual_thresholds",
    "score_ledger",
    "update_parent_feedback",
}

# Execute pure definitions from the engine without importing live-data services.
tree = ast.parse(ENGINE.read_text())
definitions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in FUNCTION_NAMES
]

if {node.name for node in definitions} != FUNCTION_NAMES:
    raise AssertionError("Expected pure validation functions are missing")

namespace = {
    "FLOORS": (40, 60, 80),
    "NOTIONAL": 1000.,
    "math": math,
    "np": np,
    "evaluate_program": evaluate_program,
    "LEARNING_RULES": LEARNING_RULES,
    "program_key": program_key,
    "replay": None,
    "load": lambda path, default=None: json.loads(path.read_text()),
    "ROOT": ROOT,
}
exec(
    compile(
        ast.Module(body=definitions, type_ignores=[]),
        str(ENGINE),
        "exec"
    ),
    namespace
)


class MathematicalRegressionTests(unittest.TestCase):
    def test_cost_stress_uses_worst_execution_cost_floor(self):
        metrics = namespace["score_ledger"](
            [{
                "net_usd": 35.,
                "mid_gross_usd": 30.,
                "entry_usd": 1000.
            }],
            attempted=1,
            unknown=0
        )

        self.assertEqual(metrics["net_usd"], 35.)
        self.assertEqual(metrics["stress"], {
            "40": 26.,
            "60": 24.,
            "80": 22.
        })

    def test_fit_does_not_use_future_targets(self):
        rng = np.random.default_rng(721)
        x = rng.normal(size=(160, 3))
        target = np.column_stack((
            2. * x[:, 0] - x[:, 1],
            -x[:, 0] + .5 * x[:, 2]
        ))
        panel = {
            "X": x,
            "t": np.arange(160, dtype=np.int64) * 15_000,
            "records": [
                (int(i * 15_000), f"symbol-{i}")
                for i in range(160)
            ],
            "states": np.ones((160, 2)),
            "target": target
        }
        train = np.arange(160) < 130
        fit = namespace["fit"]
        model = fit(panel, train, [0, 1], 2.)

        changed = dict(panel)
        changed["target"] = target.copy()
        changed["target"][130:] = 1e6
        model_with_changed_future = fit(
            changed, train, [0, 1], 2.
        )

        self.assertEqual(model, model_with_changed_future)
        self.assertTrue(np.isfinite(
            namespace["predict"](panel, model)
        ).all())

    def test_synthesized_fit_and_adaptive_rule_use_training_rows_only(self):
        rng = np.random.default_rng(815)
        x = rng.normal(size=(180, 4))
        target = np.column_stack((
            x[:, 0] * x[:, 1] + .2 * x[:, 2],
            x[:, 2] - .5 * x[:, 3]
        ))
        panel = {
            "X": x,
            "t": np.arange(180, dtype=np.int64) * 15_000,
            "records": [
                (int(i * 15_000), f"symbol-{i}")
                for i in range(180)
            ],
            "states": np.ones((180, 2)),
            "target": target,
        }
        train = np.arange(180) < 140
        programs = [
            ["mul", ["x", 0], ["x", 1]],
            ["signed_log", ["x", 2]],
        ]
        changed = dict(panel)
        changed["X"] = x.copy()
        changed["X"][140:] = 1e6
        changed["target"] = target.copy()
        changed["target"][140:] = -1e6

        for rule in LEARNING_RULES:
            model = namespace["fit"](
                panel, train, [0, 2], 3., programs, rule
            )
            future_changed = namespace["fit"](
                changed, train, [0, 2], 3., programs, rule
            )
            self.assertEqual(model, future_changed)
            self.assertEqual(model["learning_rule"], rule)
            self.assertEqual(model["programs"], programs)
            self.assertTrue(np.isfinite(
                namespace["predict"](panel, model)
            ).all())

    def test_development_gate_keeps_minimum_sample_and_stress(self):
        gate = namespace["development_pass"]
        passing = {
            "trades": 6,
            "unverifiable": 0,
            "net_usd": 1.,
            "stress": {"40": .1}
        }

        self.assertTrue(gate(passing))
        self.assertFalse(gate({**passing, "trades": 5}))
        self.assertFalse(gate({
            **passing, "stress": {"40": 0.}
        }))

    def test_paper_feedback_is_sample_shrunk_and_similarity_weighted(self):
        model = {"columns": [1, 4], "alpha": 10.}
        failed_test = {
            "columns": [1, 4],
            "alpha": 10.,
            "threshold": 3.,
            "metrics": {
                "trades": 10,
                "unverifiable": 0,
                "stress": {
                    "40": -20.,
                    "60": -30.,
                    "80": -40.
                }
            }
        }
        penalty = namespace["paper_penalty"]

        self.assertAlmostEqual(penalty(model, 3., [{
            **failed_test,
            "metrics": {
                **failed_test["metrics"],
                "trades": 2
            }
        }]), 40. * 2 / 22)
        self.assertEqual(penalty(model, 3., [{
            **failed_test,
            "metrics": {
                **failed_test["metrics"],
                "trades": 0
            }
        }]), 0.)
        self.assertAlmostEqual(
            penalty(model, 3., [failed_test]),
            40. * 10 / 30
        )
        self.assertAlmostEqual(
            penalty(
                {"columns": [1, 4, 5], "alpha": 10.},
                3., [failed_test]
            ),
            40. * 10 / 30 * 2 / 3
        )
        self.assertEqual(
            penalty(
                {"columns": [2, 5, 7], "alpha": 10.},
                3., [failed_test]
            ),
            0.
        )
        self.assertEqual(penalty(model, 1., [failed_test]), 0.)

    def test_paper_feedback_tracks_expression_and_learning_rule_genomes(self):
        program = ["mul", ["x", 1], ["x", 4]]
        model = {
            "columns": [1, 4],
            "alpha": 10.,
            "programs": [program],
            "learning_rule": "correlation_adaptive_ridge",
        }
        failed_test = {
            "columns": [1, 4],
            "alpha": 10.,
            "programs": [program],
            "learning_rule": "correlation_adaptive_ridge",
            "threshold": 3.,
            "metrics": {
                "trades": 10,
                "unverifiable": 0,
                "stress": {"40": -20., "60": -30., "80": -40.},
            },
        }
        penalty = namespace["paper_penalty"]
        expected = 40. * 10 / 30
        self.assertAlmostEqual(penalty(model, 3., [failed_test]), expected)
        dissimilar = {
            **failed_test,
            "programs": [["add", ["x", 1], ["x", 4]]],
        }
        self.assertAlmostEqual(
            penalty(model, 3., [dissimilar]), expected / 2
        )

    def test_only_qualified_paper_model_is_promoted(self):
        update = namespace["update_parent_feedback"]
        manifest = {
            "candidate": {
                "model": {"columns": [1, 4], "alpha": 10.}
            }
        }
        state = {
            "parents": [
                {"columns": [1, 4], "alpha": 10.},
                {"columns": [2], "alpha": 100.}
            ]
        }

        update(
            state, manifest,
            {"status": "EXPLORATORY_COMPLETED"}
        )
        self.assertEqual(state["parents"], [
            {"columns": [2], "alpha": 100.}
        ])

        update(state, manifest, {"status": "QUALIFIED"})
        self.assertEqual(state["parents"][0], {
            "columns": [1, 4], "alpha": 10.
        })
        self.assertEqual(state["qualified_parents"][0], {
            "columns": [1, 4], "alpha": 10.
        })
        self.assertEqual(state["last_qualified_generation"], 0)

    def test_counterfactual_thresholds_are_diagnostics_only(self):
        calls = []

        def replay(_panel, _scores, mask, threshold):
            calls.append(threshold)
            self.assertTrue(mask.all())
            return ({"threshold": threshold}, [threshold])

        namespace["replay"] = replay
        results = namespace["replay_counterfactual_thresholds"](
            {}, np.zeros(2), 3.
        )

        self.assertEqual(set(results), {"0.0", "1.0", "5.0"})
        self.assertEqual(calls, [0., 1., 5.])

    def test_completed_paper_history_persists_counterfactual_feedback(self):
        metrics = {
            "trades": 0,
            "attempted": 0,
            "unverifiable": 0,
            "stress": {"40": 0., "60": 0., "80": 0.},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_dir = root / "reports" / "sample"
            report_dir.mkdir(parents=True)
            (report_dir / "frozen.json").write_text(json.dumps({
                "start": 10,
                "stop": 20,
                "candidate": {
                    "model": {
                        "columns": [1],
                        "alpha": 10.,
                        "programs": [],
                        "learning_rule": "ridge",
                    },
                    "threshold": 3.,
                },
            }))
            (report_dir / "paper.json").write_text(json.dumps({
                "status": "EXPLORATORY_COMPLETED",
                "metrics": metrics,
                "counterfactual_thresholds": {"1.0": metrics},
            }))
            original_root = namespace["ROOT"]
            namespace["ROOT"] = root
            try:
                history = namespace["completed_paper_history"]()
            finally:
                namespace["ROOT"] = original_root

        self.assertEqual(len(history), 2)
        self.assertFalse(history[0]["counterfactual"])
        self.assertTrue(history[1]["counterfactual"])
        self.assertEqual(history[1]["threshold"], 1.)


if __name__ == "__main__":
    unittest.main()
