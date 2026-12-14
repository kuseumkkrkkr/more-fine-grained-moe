"""Synthetic tests; run from repository root with python -m unittest discover -s tests."""
import unittest

from moe_reference import (
    Action, Budget, Decision, EXPERTS, FixedRouter, HeuristicRouter, PROJECTION,
    Runtime, compare, simulate,
)


class Scripted:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)

    def choose(self, view):
        return next(self.decisions)


class ReferenceTests(unittest.TestCase):
    def test_matched_budget_demo(self):
        result = compare()
        self.assertLess(result["adaptive"]["mean_fixture_nll"], result["fixed"]["mean_fixture_nll"])
        for arm in result.values():
            self.assertTrue(all(row["calls"] == 1 and row["transfer_bytes"] == 16
                                for row in arm["rows"]))

    def test_cache_lru_and_transfer_accounting(self):
        runtime = Runtime(EXPERTS, Budget(4, 48, 16))
        for name in ("a", "a", "b", "a"):
            runtime.run(name, (1.0, 0.25))
        self.assertEqual((runtime.transferred, runtime.hits, runtime.evictions, runtime.resident),
                         (48, 1, 2, 16))

    def test_replace_changes_selected_not_history(self):
        router = Scripted(Decision(Action.ADD, "a"), Decision(Action.REPLACE, "b", "a"),
                          Decision(Action.KEEP))
        result = simulate((0.25, 1.0), router, Runtime(EXPERTS, Budget(2, 32, 16)), PROJECTION)
        self.assertEqual(result["selected"], ("b",))
        self.assertEqual((result["calls"], result["token"]), (2, "right"))

    def test_stop_without_experts(self):
        result = simulate((1.0, 0.25), HeuristicRouter(),
                          Runtime(EXPERTS, Budget(0, 0, 0)), PROJECTION)
        self.assertEqual((result["selected"], result["calls"], result["token"]), ((), 0, "left"))

    def test_invalid_command_cannot_exceed_transfer_budget(self):
        with self.assertRaises(ValueError):
            simulate((1.0, 0.25), Scripted(Decision(Action.ADD, "a")),
                     Runtime(EXPERTS, Budget(1, 15, 16)), PROJECTION)

    def test_warm_cache_uses_no_transfer_budget(self):
        result = simulate((1.0, 0.25), FixedRouter("a"),
                          Runtime(EXPERTS, Budget(1, 0, 16), warm=("a",)), PROJECTION)
        self.assertEqual((result["calls"], result["transfer_bytes"], result["hits"]), (1, 0, 1))

    def test_swap_same_context_and_cost_changes_prediction(self):
        left, right = [
            simulate((0.5, 0.5), FixedRouter(name),
                     Runtime(EXPERTS, Budget(1, 16, 16)), PROJECTION)
            for name in ("a", "b")
        ]
        self.assertEqual(left["calls"], right["calls"])
        self.assertEqual(left["transfer_bytes"], right["transfer_bytes"])
        self.assertNotEqual(left["token"], right["token"])
