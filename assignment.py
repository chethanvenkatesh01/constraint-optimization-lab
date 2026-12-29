"""Exact and heuristic one-to-one assignment on synthetic cost matrices."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Sequence

Matrix = Sequence[Sequence[int | None]]


@dataclass(frozen=True)
class Solution:
    status: str
    assignment: tuple[int, ...] | None
    cost: int | None


def validate(costs: Matrix) -> int:
    n = len(costs)
    if not 1 <= n <= 15 or any(len(row) != n for row in costs):
        raise ValueError("expected a square matrix with 1..15 rows")
    if any(x is not None and (type(x) is not int or x < 0) for r in costs for x in r):
        raise ValueError("costs must be nonnegative integers or None")
    return n


def objective(costs: Matrix, assignment: Sequence[int]) -> int:
    n = validate(costs)
    if len(assignment) != n or any(type(j) is not int for j in assignment):
        raise ValueError("invalid assignment")
    if sorted(assignment) != list(range(n)):
        raise ValueError("assignment must use each column exactly once")
    edges = [costs[i][j] for i, j in enumerate(assignment)]
    if any(c is None for c in edges):
        raise ValueError("forbidden edge")
    return sum(c for c in edges if c is not None)


def exact(costs: Matrix) -> Solution:
    """Subset DP; a bit in mask indicates a column already assigned."""
    n = validate(costs)

    @lru_cache(None)
    def visit(mask: int) -> tuple[int, tuple[int, ...]] | None:
        i = mask.bit_count()
        if i == n:
            return (0, ())
        best = None
        for j, c in enumerate(costs[i]):
            if c is None or mask & (1 << j):
                continue
            sub = visit(mask | (1 << j))
            if sub is not None:
                candidate = (c + sub[0], (j,) + sub[1])
                if best is None or candidate < best:
                    best = candidate
        return best

    result = visit(0)
    return Solution("INFEASIBLE", None, None) if result is None else Solution(
        "OPTIMAL", result[1], result[0])


def brute_force(costs: Matrix) -> Solution:
    """Independent reference for small instances only."""
    n = validate(costs)
    if n > 8:
        raise ValueError("brute-force reference capped at n=8")
    best = None
    for p in itertools.permutations(range(n)):
        if any(costs[i][j] is None for i, j in enumerate(p)):
            continue
        candidate = (objective(costs, p), p)
        if best is None or candidate < best:
            best = candidate
    return Solution("INFEASIBLE", None, None) if best is None else Solution(
        "OPTIMAL", best[1], best[0])


def greedy(costs: Matrix, scarce_first: bool = False) -> Solution:
    """Never declares infeasibility: a dead end is only heuristic failure."""
    n = validate(costs)
    remaining_i, remaining_j = set(range(n)), set(range(n))
    answer = [-1] * n
    while remaining_i:
        options = {
            i: sorted((costs[i][j], j) for j in remaining_j if costs[i][j] is not None)
            for i in remaining_i
        }
        if any(not v for v in options.values()):
            return Solution("DEAD_END", None, None)
        if scarce_first:
            i = min(remaining_i, key=lambda i: (len(options[i]), options[i][0], i))
            _, j = options[i][0]
        else:
            _, i, j = min((c, i, j) for i in remaining_i for c, j in options[i])
        answer[i] = j
        remaining_i.remove(i)
        remaining_j.remove(j)
    assignment = tuple(answer)
    return Solution("FEASIBLE", assignment, objective(costs, assignment))


def instance(seed: int, n: int, scenario: str) -> list[list[int | None]]:
    """Dense, sparse but feasible, or provably infeasible synthetic instance."""
    if not 2 <= n <= 15 or scenario not in {"dense", "sparse", "hall_violation"}:
        raise ValueError("invalid scenario or size")
    rng = random.Random(seed)
    costs = [[rng.randint(1, 99) for _ in range(n)] for _ in range(n)]
    if scenario == "dense":
        return costs
    planted = list(range(n))
    rng.shuffle(planted)
    result = [
        [costs[i][j] if j == planted[i] or rng.random() < .30 else None
         for j in range(n)] for i in range(n)
    ]
    if scenario == "hall_violation":
        # The first two rows require the very same column.
        for i in (0, 1):
            result[i] = [costs[i][j] if j == 0 else None for j in range(n)]
    return result


def run(seeds: int = 30, first_seed: int = 8100) -> dict:
    if seeds < 1:
        raise ValueError("at least one seed required")
    rows = []
    reference_checks = 0
    for scenario in ("dense", "sparse", "hall_violation"):
        for n in (4, 6, 10):
            for seed in range(first_seed, first_seed + seeds):
                costs = instance(seed, n, scenario)
                optimal = exact(costs)
                if n <= 6:
                    if optimal != brute_force(costs):
                        raise AssertionError("reference mismatch")
                    reference_checks += 1
                if (optimal.status == "INFEASIBLE") != (scenario == "hall_violation"):
                    raise AssertionError("unexpected feasibility")
                for name, solution in (("exact", optimal),
                                       ("global_greedy", greedy(costs)),
                                       ("scarcity_greedy", greedy(costs, True))):
                    if solution.assignment is not None:
                        if objective(costs, solution.assignment) != solution.cost:
                            raise AssertionError("invalid objective")
                        if optimal.cost is None or solution.cost < optimal.cost:
                            raise AssertionError("optimal reference violation")
                    rows.append({"scenario": scenario, "n": n, "seed": seed,
                                 "method": name, "status": solution.status,
                                 "cost": solution.cost, "optimal_cost": optimal.cost,
                                 "absolute_gap": (None if solution.cost is None
                                                  else solution.cost - optimal.cost)})
    summary = []
    for scenario in ("dense", "sparse", "hall_violation"):
        for n in (4, 6, 10):
            for name in ("exact", "global_greedy", "scarcity_greedy"):
                group = [r for r in rows if (r["scenario"], r["n"], r["method"])
                         == (scenario, n, name)]
                gaps = [r["absolute_gap"] for r in group if r["absolute_gap"] is not None]
                summary.append({"scenario": scenario, "n": n, "method": name,
                                "instances": len(group), "complete": len(gaps),
                                "dead_ends": sum(r["status"] == "DEAD_END" for r in group),
                                "infeasible_proofs": sum(r["status"] == "INFEASIBLE" for r in group),
                                "optimal_solutions": sum(x == 0 for x in gaps),
                                "mean_gap_when_complete": statistics.mean(gaps) if gaps else None,
                                "worst_gap_when_complete": max(gaps) if gaps else None})
    return {"seeds": seeds, "first_seed": first_seed,
            "distinct_instances": seeds * 9, "reference_checks": reference_checks,
            "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--first-seed", type=int, default=8100)
    args = parser.parse_args()
    print(json.dumps(run(args.seeds, args.first_seed), indent=2, allow_nan=False))
