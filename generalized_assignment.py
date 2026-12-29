"""A controlled generalized-assignment benchmark with feasibility and bound checks."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import statistics
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Sequence


SCENARIOS = ("loose_dense", "tight_dense", "tight_sparse", "capacity_deficit")
SIZES = ((10, 3), (24, 5), (48, 8))
METHODS = ("cheapest", "scarcity_regret", "highs_milp", "highs_lp")
LIMIT = 5.0


@dataclass(frozen=True)
class Instance:
    costs: tuple[tuple[int | None, ...], ...]
    weights: tuple[tuple[int | None, ...], ...]
    capacities: tuple[int, ...]


@dataclass(frozen=True)
class Result:
    status: str
    assignment: tuple[int, ...] | None = None
    cost: int | None = None
    lower_bound: float | None = None
    nodes: int | None = None


def validate(problem: Instance) -> tuple[int, int]:
    n, m = len(problem.costs), len(problem.capacities)
    if n < 1 or m < 1 or len(problem.weights) != n:
        raise ValueError("invalid dimensions")
    if any(type(c) is not int or c < 0 for c in problem.capacities):
        raise ValueError("capacities must be nonnegative integers")
    for costs, weights in zip(problem.costs, problem.weights):
        if len(costs) != m or len(weights) != m:
            raise ValueError("invalid matrix shape")
        if not any(c is not None for c in costs):
            raise ValueError("each task must have at least one eligible resource")
        for c, w in zip(costs, weights):
            if (c is None) != (w is None):
                raise ValueError("cost and capacity matrices must have same eligibility")
            if c is not None and (type(c) is not int or type(w) is not int or c <= 0 or w <= 0):
                raise ValueError("allowed costs and weights must be positive integers")
    return n, m


def objective(problem: Instance, assignment: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    """Recompute integer cost and consumption outside the solver."""
    n, m = validate(problem)
    if len(assignment) != n or any(type(j) is not int or not 0 <= j < m for j in assignment):
        raise ValueError("assignment has wrong length or resource indices")
    used = [0] * m
    total = 0
    for i, j in enumerate(assignment):
        c, w = problem.costs[i][j], problem.weights[i][j]
        if c is None or w is None:
            raise ValueError("assignment uses prohibited edge")
        used[j] += w
        total += c
    if any(a > b for a, b in zip(used, problem.capacities)):
        raise ValueError("assignment exceeds capacity")
    return total, tuple(used)


def minimum_total_consumption(problem: Instance) -> int:
    validate(problem)
    return sum(min(w for w in row if w is not None) for row in problem.weights)


def make_instance(seed: int, n: int, m: int, scenario: str) -> Instance:
    if type(seed) is not int or not 1 <= m <= n or scenario not in SCENARIOS:
        raise ValueError("invalid generator parameters")
    rng = random.Random(seed)
    planted = [i % m for i in range(n)]
    rng.shuffle(planted)
    sparse = scenario in ("tight_sparse", "capacity_deficit")
    raw_cost = [[rng.randint(1, 99) for _ in range(m)] for _ in range(n)]
    raw_weight = [[rng.randint(1, 10) for _ in range(m)] for _ in range(n)]
    costs, weights = [], []
    for i in range(n):
        allowed = [not sparse or j == planted[i] or rng.random() < .30 for j in range(m)]
        costs.append(tuple(c if a else None for c, a in zip(raw_cost[i], allowed)))
        weights.append(tuple(w if a else None for w, a in zip(raw_weight[i], allowed)))
    used = [0] * m
    for i, j in enumerate(planted):
        used[j] += raw_weight[i][j]
    if scenario == "loose_dense":
        caps = [u + math.ceil(u / 2) for u in used]
    else:
        caps = [u + rng.randint(0, 1) for u in used]
    if scenario == "capacity_deficit":
        target = sum(min(w for w in row if w is not None) for row in weights) - 1
        # Allocate at most target units, deterministically in index order.
        caps = [min(c, max(0, target - sum(caps[:j]))) for j, c in enumerate(caps)]
    problem = Instance(tuple(costs), tuple(weights), tuple(caps))
    if scenario == "capacity_deficit":
        assert sum(problem.capacities) < minimum_total_consumption(problem)
    else:
        objective(problem, planted)
    return problem


def greedy(problem: Instance, regret: bool = False) -> Result:
    n, m = validate(problem)
    remaining = list(problem.capacities)
    pending = set(range(n))
    answer = [-1] * n
    while pending:
        options = {
            i: sorted((c, j) for j, c in enumerate(problem.costs[i])
                      if c is not None and problem.weights[i][j] <= remaining[j])
            for i in pending
        }
        if any(not choices for choices in options.values()):
            return Result("DEAD_END")
        if regret:
            # High second-best cost penalty breaks equal feasible-domain sizes.
            def rank(i):
                opts = options[i]
                penalty = opts[1][0] - opts[0][0] if len(opts) > 1 else 0
                return len(opts), -penalty, i
            i = min(pending, key=rank)
        else:
            i = min(pending)
        _, j = options[i][0]
        answer[i] = j
        remaining[j] -= problem.weights[i][j]
        pending.remove(i)
    return Result("FEASIBLE", tuple(answer), objective(problem, answer)[0])


def exact_dp(problem: Instance) -> Result:
    """Small-case independent integer-state recursion."""
    n, m = validate(problem)
    if n > 10 or m > 4:
        raise ValueError("DP reference capped at ten tasks and four resources")
    @lru_cache(None)
    def visit(i, remaining):
        if i == n:
            return 0, ()
        best = None
        for j, c in enumerate(problem.costs[i]):
            w = problem.weights[i][j]
            if c is None or w > remaining[j]:
                continue
            next_remaining = tuple(v - w if k == j else v for k, v in enumerate(remaining))
            tail = visit(i + 1, next_remaining)
            if tail is not None:
                current = c + tail[0], (j,) + tail[1]
                if best is None or current < best:
                    best = current
        return best
    best = visit(0, problem.capacities)
    if best is None:
        return Result("INFEASIBLE")
    assert objective(problem, best[1])[0] == best[0]
    return Result("OPTIMAL", best[1], best[0], float(best[0]))


def exhaustive(problem: Instance) -> Result:
    """Independent direct enumeration; no memoization or pruning by prior state."""
    n, m = validate(problem)
    if n > 10 or m > 3:
        raise ValueError("enumeration capped at ten tasks and three resources")
    domains = [tuple(j for j, c in enumerate(row) if c is not None) for row in problem.costs]
    best = None
    for candidate in itertools.product(*domains):
        used = [0] * m
        total = 0
        for i, j in enumerate(candidate):
            used[j] += problem.weights[i][j]
            total += problem.costs[i][j]
        if any(u > cap for u, cap in zip(used, problem.capacities)):
            continue
        pair = total, candidate
        if best is None or pair < best:
            best = pair
    if best is None:
        return Result("INFEASIBLE")
    assert objective(problem, best[1])[0] == best[0]
    return Result("OPTIMAL", best[1], best[0], float(best[0]))


def _finite(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


def highs(problem: Instance, relax: bool = False, limit: float = LIMIT) -> Result:
    """Independent validation of SciPy/HiGHS result and explicit unknown taxonomy."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_array

    n, m = validate(problem)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("invalid time limit")
    edges = [(i, j) for i, row in enumerate(problem.costs) for j, c in enumerate(row) if c is not None]
    k = len(edges)
    c = np.array([problem.costs[i][j] for i, j in edges], dtype=float)
    row = np.array([i for i, _ in edges] + [n + j for _, j in edges], dtype=np.int32)
    col = np.array(list(range(k)) * 2, dtype=np.int32)
    data = np.array([1.] * k + [problem.weights[i][j] for i, j in edges], dtype=float)
    matrix = coo_array((data, (row, col)), shape=(n + m, k)).tocsc()
    constraints = LinearConstraint(matrix, np.r_[np.ones(n), np.full(m, -np.inf)],
                                   np.r_[np.ones(n), problem.capacities])
    sol = milp(c, integrality=None if relax else np.ones(k, dtype=int),
               bounds=Bounds(np.zeros(k), np.ones(k)), constraints=constraints,
               options={"time_limit": limit, "mip_rel_gap": 0.0})
    status = int(sol.status)
    if status == 2:
        return Result("INFEASIBLE")
    bound = _finite(getattr(sol, "mip_dual_bound", None))
    nodes = getattr(sol, "mip_node_count", None)
    nodes = int(nodes) if nodes is not None else None
    if status not in (0, 1):
        return Result("SOLVER_ERROR", lower_bound=bound, nodes=nodes)
    if sol.x is None:
        return Result("LIMIT_NO_SOLUTION" if status == 1 else "INVALID_RESULT",
                      lower_bound=bound, nodes=nodes)
    x = np.asarray(sol.x, dtype=float)
    if x.shape != (k,) or not np.all(np.isfinite(x)) or np.any(x < -1e-6) or np.any(x > 1 + 1e-6):
        return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
    residual = matrix @ x
    if not np.allclose(residual[:n], 1, atol=1e-6, rtol=0) or np.any(residual[n:] > np.asarray(problem.capacities) + 1e-6):
        return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
    raw_cost = float(c @ x)
    if not math.isclose(raw_cost, float(sol.fun), rel_tol=0.0, abs_tol=1e-5):
        return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
    if relax:
        # A primal fractional objective is a lower bound only after optimal LP termination.
        return Result("LOWER_BOUND", lower_bound=raw_cost) if status == 0 else Result("LIMIT_NO_SOLUTION")
    integers = np.rint(x)
    if not np.allclose(x, integers, atol=1e-6, rtol=0):
        return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
    answer = [-1] * n
    for (i, j), selected in zip(edges, integers):
        if selected == 1:
            if answer[i] != -1:
                return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
            answer[i] = j
    try:
        cost, _ = objective(problem, answer)
    except ValueError:
        return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
    if not math.isclose(cost, raw_cost, rel_tol=0.0, abs_tol=1e-5):
        return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
    if bound is not None and bound > cost + 1e-5:
        return Result("INVALID_RESULT", lower_bound=bound, nodes=nodes)
    optimal = status == 0 and bound is not None and math.isclose(cost, bound, rel_tol=0.0, abs_tol=1e-5)
    return Result("OPTIMAL" if optimal else "FEASIBLE_LIMIT" if status == 1 else "FEASIBLE_UNCERTIFIED",
                  tuple(answer), cost, bound, nodes)


def fingerprint(problem: Instance) -> str:
    text = json.dumps(asdict(problem), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def run(seeds: int = 12, first_seed: int = 17200) -> dict:
    import numpy
    import scipy

    if seeds < 1:
        raise ValueError("at least one seed required")
    rows = []
    refs = 0
    certificates = 0
    for scenario in SCENARIOS:
        for n, m in SIZES:
            for seed in range(first_seed, first_seed + seeds):
                p = make_instance(seed, n, m, scenario)
                deficit = sum(p.capacities) < minimum_total_consumption(p)
                assert deficit == (scenario == "capacity_deficit")
                certificates += deficit
                exact = None
                ref_time = None
                enum_time = None
                if n <= 10:
                    exact, ref_time = _timed(lambda: exact_dp(p))
                    enum, enum_time = _timed(lambda: exhaustive(p))
                    assert exact == enum, "independent exact references disagree"
                    assert (exact.status == "INFEASIBLE") == deficit
                    refs += 1
                results = {}
                for method, fn in (
                    ("cheapest", lambda: greedy(p)),
                    ("scarcity_regret", lambda: greedy(p, True)),
                    ("highs_milp", lambda: highs(p)),
                    ("highs_lp", lambda: highs(p, True)),
                ):
                    result, seconds = _timed(fn)
                    if result.status in ("SOLVER_ERROR", "INVALID_RESULT"):
                        raise AssertionError(f"{method} invalid termination")
                    if result.assignment is not None:
                        assert objective(p, result.assignment)[0] == result.cost
                    if method.startswith("highs"):
                        if deficit and result.status != "INFEASIBLE":
                            raise AssertionError("solver did not confirm deficit")
                        if not deficit and result.status == "INFEASIBLE":
                            raise AssertionError("solver rejected planted feasible instance")
                    results[method] = (result, seconds)
                milp = results["highs_milp"][0]
                if exact is not None:
                    assert milp.status == exact.status and milp.cost == exact.cost, "MILP disagrees with small reference"
                optimum = exact.cost if exact else milp.cost if milp.status == "OPTIMAL" else None
                for method, (result, seconds) in results.items():
                    if optimum is not None:
                        if result.cost is not None:
                            assert result.cost >= optimum, "incumbent below certified optimum"
                        if result.lower_bound is not None:
                            assert result.lower_bound <= optimum + 1e-5, "bound exceeds certified optimum"
                    rows.append({
                        "scenario": scenario, "tasks": n, "resources": m, "seed": seed,
                        "instance_sha256": fingerprint(p), "capacities": p.capacities,
                        "minimum_total_consumption": minimum_total_consumption(p),
                        "arithmetic_infeasibility_certificate": deficit,
                        "reference_status": exact.status if exact else None,
                        "reference_cost": exact.cost if exact else None,
                        "dp_seconds": ref_time, "enumeration_seconds": enum_time,
                        "method": method, **asdict(result), "seconds": seconds,
                        "certified_optimum": optimum,
                        "relative_gap": (result.cost - optimum) / optimum if result.cost is not None and optimum is not None else None,
                        "lp_integrality_gap": (optimum - result.lower_bound) / optimum if method == "highs_lp" and result.status == "LOWER_BOUND" and optimum is not None else None,
                    })
    return {
        "configuration": {"first_seed": first_seed, "seeds": seeds, "sizes": SIZES, "scenarios": SCENARIOS,
                          "mip_time_limit_seconds": LIMIT, "mip_relative_gap_target": 0.0},
        "environment": {"python": platform.python_version(), "scipy": scipy.__version__,
                        "numpy": numpy.__version__, "system": platform.system(), "machine": platform.machine()},
        "distinct_instances": len(rows)//len(METHODS), "method_evaluations": len(rows),
        "independent_reference_checks": refs, "arithmetic_infeasibility_certificates": certificates,
        "summary": summarize(rows), "rows": rows,
    }


def summarize(rows):
    groups = []
    for scenario in sorted({r["scenario"] for r in rows}):
        for n in sorted({r["tasks"] for r in rows}):
            for method in METHODS:
                group = [r for r in rows if (r["scenario"], r["tasks"], r["method"]) == (scenario, n, method)]
                if not group:
                    continue
                gaps = [r["relative_gap"] for r in group if r["relative_gap"] is not None]
                lp = [r["lp_integrality_gap"] for r in group if r["lp_integrality_gap"] is not None]
                times = sorted(r["seconds"] for r in group)
                groups.append({
                    "scenario": scenario, "tasks": n, "resources": group[0]["resources"], "method": method,
                    "instances": len(group),
                    "statuses": {s: sum(r["status"] == s for r in group) for s in sorted(set(r["status"] for r in group))},
                    "valid_incumbents": sum(r["cost"] is not None for r in group),
                    "paired_with_optimum": len(gaps),
                    "matches_optimum": sum(g == 0 for g in gaps),
                    "mean_relative_gap_when_paired": statistics.mean(gaps) if gaps else None,
                    "worst_relative_gap_when_paired": max(gaps) if gaps else None,
                    "lp_paired": len(lp),
                    "mean_lp_integrality_gap": statistics.mean(lp) if lp else None,
                    "worst_lp_integrality_gap": max(lp) if lp else None,
                    "median_seconds": statistics.median(times),
                    "p95_seconds": times[math.ceil(.95*len(times))-1],
                })
    return groups


def replay_projection(report: dict) -> dict:
    """Fields suitable for deterministic comparisons, excluding timing/host and numeric LP precision."""
    return {
        "configuration": report["configuration"], "distinct_instances": report["distinct_instances"],
        "method_evaluations": report["method_evaluations"],
        "independent_reference_checks": report["independent_reference_checks"],
        "arithmetic_infeasibility_certificates": report["arithmetic_infeasibility_certificates"],
        "rows": [
            {k: r[k] for k in ("scenario", "tasks", "resources", "seed", "instance_sha256",
                                "reference_status", "reference_cost", "method", "status", "cost", "certified_optimum")}
            for r in report["rows"]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--first-seed", type=int, default=17200)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    report = run(args.seeds, args.first_seed)
    if args.summary_only:
        report.pop("rows")
    print(json.dumps(report, indent=2, allow_nan=False))
