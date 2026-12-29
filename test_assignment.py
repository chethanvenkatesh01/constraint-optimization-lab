import unittest
from assignment import exact, brute_force, greedy, objective, instance, run


class AssignmentTests(unittest.TestCase):
    def test_greedy_is_not_optimal(self):
        costs = [[1, 2], [2, 100]]
        self.assertEqual(exact(costs).cost, 4)
        self.assertEqual(greedy(costs).cost, 101)

    def test_heuristic_dead_end_not_infeasibility(self):
        costs = [[1, 3], [2, None]]
        self.assertEqual(greedy(costs).status, "DEAD_END")
        self.assertEqual(exact(costs).assignment, (1, 0))
        self.assertEqual(greedy(costs, True).cost, 5)

    def test_infeasible_hall_violation(self):
        costs = [[1, None], [2, None]]
        self.assertEqual(exact(costs).status, "INFEASIBLE")
        self.assertEqual(brute_force(costs), exact(costs))
        self.assertEqual(greedy(costs, True).status, "DEAD_END")

    def test_tie_and_zero_cost(self):
        self.assertEqual(exact([[0, 0], [0, 0]]).assignment, (0, 1))
        self.assertEqual(exact([[0, 0], [0, 0]]).cost, 0)

    def test_input_validation(self):
        for m in ([], [[1, 2]], [[-1]], [[True]]):
            with self.assertRaises(ValueError):
                exact(m)
        with self.assertRaises(ValueError):
            objective([[1, 2], [None, 3]], (1, 0))
        with self.assertRaises(ValueError):
            objective([[1, 2], [3, 4]], (0, 0))

    def test_reference_agreement(self):
        for n in (2, 3, 4, 5):
            for scenario in ("dense", "sparse", "hall_violation"):
                for seed in range(5):
                    costs = instance(seed, n, scenario)
                    self.assertEqual(exact(costs), brute_force(costs))

    def test_run_auditable_and_reproducible(self):
        r = run(2)
        self.assertEqual(r, run(2))
        self.assertEqual(r["distinct_instances"], 18)
        self.assertEqual(r["reference_checks"], 12)
        self.assertEqual(len(r["rows"]), 54)
        self.assertTrue(all(x["absolute_gap"] is None or x["absolute_gap"] >= 0
                            for x in r["rows"]))


if __name__ == "__main__":
    unittest.main()
