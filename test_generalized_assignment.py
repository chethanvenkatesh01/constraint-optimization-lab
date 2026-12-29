import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from generalized_assignment import (
    Instance, SCENARIOS, make_instance, exact_dp, exhaustive, greedy, highs,
    objective, minimum_total_consumption, fingerprint,
)


HAS_SOLVER = bool(importlib.util.find_spec("scipy") and importlib.util.find_spec("numpy"))


def counterexample():
    return Instance(((1, 4), (2, None)), ((2, 1), (2, None)), (2, 1))


class GeneralizedAssignmentTests(unittest.TestCase):
    def test_capacity_and_forbidden_edges(self):
        p = counterexample()
        self.assertEqual(objective(p, (1, 0)), (6, (2, 1)))
        for invalid in ((0, 0), (1, 1), (0,), (2, 0), (True, 0)):
            with self.assertRaises(ValueError):
                objective(p, invalid)

    def test_cheapest_dead_end_not_infeasible(self):
        p = counterexample()
        self.assertEqual(greedy(p).status, "DEAD_END")
        self.assertEqual(greedy(p, True).cost, 6)
        self.assertEqual(exact_dp(p), exhaustive(p))
        self.assertEqual(exact_dp(p).assignment, (1, 0))

    def test_nonuniform_weights(self):
        p = Instance(((1, 6), (2, 4)), ((3, 1), (1, 1)), (2, 2))
        self.assertEqual(exact_dp(p).assignment, (1, 0))
        self.assertEqual(exact_dp(p).cost, 8)

    def test_exact_ties(self):
        p = Instance(((1, 1), (1, 1)), ((1, 1), (1, 1)), (1, 1))
        self.assertEqual(exact_dp(p), exhaustive(p))
        self.assertEqual(exact_dp(p).assignment, (0, 1))

    def test_validation_errors(self):
        invalid = [
            Instance(((None,),), ((None,),), (0,)),
            Instance(((1,),), ((None,),), (1,)),
            Instance(((0,),), ((1,),), (1,)),
            Instance(((1,),), ((True,),), (1,)),
            Instance(((1,),), ((1,),), (-1,)),
        ]
        for p in invalid:
            with self.assertRaises(ValueError):
                exact_dp(p)

    def test_reference_agreement_and_generation(self):
        for scenario in SCENARIOS:
            for seed in range(12):
                p = make_instance(seed, 7, 3, scenario)
                self.assertEqual(p, make_instance(seed, 7, 3, scenario))
                self.assertEqual(fingerprint(p), fingerprint(make_instance(seed, 7, 3, scenario)))
                exact = exact_dp(p)
                self.assertEqual(exact, exhaustive(p))
                self.assertEqual(exact.status == "INFEASIBLE", scenario == "capacity_deficit")
                if scenario == "capacity_deficit":
                    self.assertGreater(minimum_total_consumption(p), sum(p.capacities))

    def test_deficit_is_not_only_form_of_infeasible(self):
        p = Instance(((1, None), (1, None)), ((1, None), (1, None)), (1, 2))
        self.assertLessEqual(minimum_total_consumption(p), sum(p.capacities))
        self.assertEqual(exact_dp(p).status, "INFEASIBLE")

    @unittest.skipUnless(HAS_SOLVER, "optional SciPy solver not installed")
    def test_highs_milp_and_lp(self):
        for scenario in SCENARIOS:
            p = make_instance(53, 8, 3, scenario)
            opt = exact_dp(p)
            actual, lp = highs(p), highs(p, relax=True)
            self.assertEqual(actual.status, opt.status)
            self.assertEqual(actual.cost, opt.cost)
            if opt.cost is not None:
                self.assertEqual(lp.status, "LOWER_BOUND")
                self.assertLessEqual(lp.lower_bound, opt.cost + 1e-5)
            else:
                self.assertEqual(lp.status, "INFEASIBLE")

    @unittest.skipUnless(HAS_SOLVER, "optional SciPy solver not installed")
    def test_limit_with_incumbent_is_not_optimal(self):
        import numpy as np
        sol = SimpleNamespace(status=1, x=np.array([0., 1., 1.]), fun=6.,
                              mip_dual_bound=5., mip_node_count=1)
        with patch("scipy.optimize.milp", return_value=sol):
            r = highs(counterexample())
        self.assertEqual((r.status, r.cost, r.lower_bound), ("FEASIBLE_LIMIT", 6, 5.0))

    @unittest.skipUnless(HAS_SOLVER, "optional SciPy solver not installed")
    def test_limit_without_incumbent_no_false_proof(self):
        sol = SimpleNamespace(status=1, x=None, mip_dual_bound=2.)
        with patch("scipy.optimize.milp", return_value=sol):
            self.assertEqual(highs(counterexample()).status, "LIMIT_NO_SOLUTION")

    @unittest.skipUnless(HAS_SOLVER, "optional SciPy solver not installed")
    def test_bad_solver_incumbent_rejected(self):
        import numpy as np
        # Assigning both tasks to resource 0 exceeds its capacity.
        sol = SimpleNamespace(status=0, x=np.array([1., 0., 1.]), fun=3.,
                              mip_dual_bound=3., mip_node_count=0)
        with patch("scipy.optimize.milp", return_value=sol):
            self.assertEqual(highs(counterexample()).status, "INVALID_RESULT")

    @unittest.skipUnless(HAS_SOLVER, "optional SciPy solver not installed")
    def test_status_zero_without_bound_not_called_optimal(self):
        import numpy as np
        sol = SimpleNamespace(status=0, x=np.array([0., 1., 1.]), fun=6.)
        with patch("scipy.optimize.milp", return_value=sol):
            self.assertEqual(highs(counterexample()).status, "FEASIBLE_UNCERTIFIED")


if __name__ == "__main__":
    unittest.main()
