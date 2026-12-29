# Constraint Optimization Lab

**Experiment 01 — Feasibility, optimality and the cost of greedy decisions**

A self-contained comparison of exact subset dynamic programming and two greedy algorithms for the classical one-to-one minimum-cost assignment problem. Forbidden edges are modeled explicitly, and a heuristic dead end is never misreported as a proof of infeasibility.

## Model

Choose one column for every row, using each column exactly once, to minimize the sum of selected costs. An entry `None` means the edge is prohibited. All allowed costs are nonnegative integers. The exact algorithm uses the state of already-assigned columns; for a mask with k bits set, it evaluates every eligible unassigned column for row k and recursively minimizes remaining cost. It explores at most 2^n states and O(n * 2^n) transitions; storing and comparing assignment tuples adds overhead. Lexicographic tie-breaking makes results deterministic. The exact method is deliberately capped at n=15.

Two heuristics provide useful contrasts:

- **Global greedy** takes the cheapest available edge without backtracking.
- **Scarcity-first greedy** prioritizes the row with the fewest remaining eligible columns, then the cheapest edge.

Every complete assignment is checked against the original matrix. The exhaustive permutation reference independently checks optimum and infeasibility for the small instances. A graph is guaranteed infeasible when two distinct rows have only the same eligible column, by the elementary pigeonhole principle (a Hall condition violation).

## Reproduce

Python 3.10+; no dependencies beyond the standard library.

```bash
python -m unittest -v
python assignment.py --seeds 30 --first-seed 8100
```

## Experiment design

30 seeds × three sizes (4, 6, 10) × three graph families (dense, sparse with a planted feasible matching, and provably infeasible): **270 distinct scenario-size-seed instances**, 810 method-instance evaluations. The same 30 seeds are reused across scenarios and sizes for controlled generation; group summaries are descriptive, not confidence intervals. Costs are randomly generated integers from 1 to 99; sparse graphs contain a planted matching and other edges present with probability 0.30. We compare exact DP with brute force on 180 instances of size 4 or 6, including infeasible instances. All agree.

### Observed heuristic results

The exact method completes all 180 dense/sparse instances optimally and proves all 90 infeasible instances. The table reports heuristic completion and **conditional** cost gaps in abstract units, never assigning a numerical gap to a failed run.

| Scenario | Size | Method | Complete | Optimal | Mean gap (complete) | Worst gap (complete) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| dense | 4 | global_greedy | 30/30 | 13 | 11.27 | 38 |
| dense | 4 | scarcity_greedy | 30/30 | 13 | 11.27 | 38 |
| dense | 6 | global_greedy | 30/30 | 7 | 17.90 | 69 |
| dense | 6 | scarcity_greedy | 30/30 | 7 | 17.90 | 69 |
| dense | 10 | global_greedy | 30/30 | 5 | 40.47 | 118 |
| dense | 10 | scarcity_greedy | 30/30 | 5 | 40.47 | 118 |
| sparse | 4 | global_greedy | 14/30 | 14 | 0.00 | 0 |
| sparse | 4 | scarcity_greedy | 30/30 | 28 | 1.13 | 21 |
| sparse | 6 | global_greedy | 10/30 | 8 | 4.80 | 31 |
| sparse | 6 | scarcity_greedy | 28/30 | 19 | 7.68 | 47 |
| sparse | 10 | global_greedy | 3/30 | 0 | 44.67 | 59 |
| sparse | 10 | scarcity_greedy | 24/30 | 3 | 42.88 | 127 |

On sparse instances of size ten, global greedy completes only 3 of 30, while scarcity-first completes 24 of 30. Among complete assignments, scarcity-first still has a mean gap of 42.88 cost units and a worst gap of 127. It is not an exact solver. A low conditional gap can conceal poor coverage; compare coverage and cost together.

Both heuristics end with `DEAD_END` on all 90 infeasible instances, and neither claims a proof of infeasibility. This distinction matters even when the end user cannot tell visually whether a solution was never found or cannot exist.

See [summary.json](summary.json) for exact aggregate results. Per-instance outputs can be regenerated using the command above.

## Limitations and next experiments

Subset DP is an exponential teaching/reference implementation, not a production solver. The results depend on small synthetic, independently generated cost matrices and the chosen scarcity patterns. This project does not model multi-capacity transport, time windows, uncertainty, or real operational workloads. No comparative performance claims about professional solvers are made. Larger problem families, polynomial assignment solvers and constraint-programming comparisons are planned but not included in this release.

Seven local regression tests passed, covering counterexamples, infeasibility, tie-breaking, invalid input, exact reference agreement and deterministic replay.

## Provenance

Original standalone implementations of classical methods; synthetic data only, generated from documented seeds. No imported private code or datasets, and no third-party runtime packages. Licensed MIT.
