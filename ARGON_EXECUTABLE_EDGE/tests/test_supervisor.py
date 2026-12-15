import unittest

from supervisor import build_memory, summarize_report


class SupervisorMemoryTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "start": 1000,
            "stop": 2000,
            "mode": "strict",
            "candidate": {
                "model": {
                    "columns": [1, 2],
                    "alpha": 10.
                },
                "threshold": 3.
            }
        }

    def test_summary_retains_costs_and_failure_diagnosis_only(self):
        report = {
            "status": "REJECTED",
            "metrics": {
                "trades": 2,
                "attempted": 2,
                "unverifiable": 0,
                "net_usd": -2.,
                "profit_factor": .5,
                "stress": {"40": -3., "60": -4., "80": -5.}
            },
            "ledger": [{
                "symbol": "PRIVATE-SYMBOL",
                "gross_usd": 1.,
                "mid_gross_usd": 2.,
                "spread_usd": .2,
                "slippage_usd": .1,
                "fees_usd": 2.,
                "funding_usd": .1
            }]
        }

        summary = summarize_report("test", self.manifest, report)
        self.assertEqual(summary["net_usd"], -2.)
        self.assertEqual(summary["cost_components_usd"]["fees_usd"], 2.)
        self.assertIn(
            "insufficient_sample_for_strict_validation",
            summary["diagnostics"]
        )
        self.assertNotIn("PRIVATE-SYMBOL", repr(summary))

    def test_success_requires_two_qualified_forward_tests(self):
        segment = {
            "status": "QUALIFIED",
            "trades": 30,
            "unverifiable": 0,
            "net_usd": 2.,
            "stress_usd": {"40": 1., "60": .5, "80": .1}
        }

        self.assertFalse(build_memory([segment])["reproducibly_profitable"])
        self.assertTrue(build_memory([
            {**segment, "id": "a"},
            {**segment, "id": "b"}
        ])["reproducibly_profitable"])
        self.assertFalse(build_memory([
            segment,
            {**segment, "status": "EXPLORATORY_COMPLETED", "id": "b"}
        ])["reproducibly_profitable"])


if __name__ == "__main__":
    unittest.main()
