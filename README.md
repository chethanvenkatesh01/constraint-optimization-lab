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

Subset DP is an exponential teaching/reference implementation, not a production solver. These Experiment 01 results depend on small synthetic, independently generated cost matrices and the chosen scarcity patterns. The original one-to-one model does not address heterogeneous capacity consumption; Experiment 02 below explicitly extends the model to that setting, but still does not model time windows, uncertainty, or real operational workloads.

Seven local regression tests passed, covering counterexamples, infeasibility, tie-breaking, invalid input, exact reference agreement and deterministic replay.

## Experiment 02 — Generalized assignment and constrained capacity

[Frozen protocol](GAP_PROTOCOL.md) · [Result summary](gap_results/summary.json) · [Full rows](gap_results/) · [Evidence verifier](verify_gap_results.py)

**Research question:** Can a local heuristic deliver feasible assignments reliably when multiple tasks compete for limited, heterogeneous resource capacity? In the classical generalized assignment problem, each task has a resource-specific consumption and integer cost, an eligibility mask, and exactly one selected resource; each resource has an integer capacity. This benchmark compares two deterministic heuristics with a professional open-source mixed-integer linear programming solver (SciPy/HiGHS) and its linear-programming relaxation.

### Reproduce

```bash
# Standard-library checks, including the published result witnesses:
python -m unittest -v
python verify_gap_results.py

# Optional actual solver (isolated virtual environment recommended):
python -m pip install -r requirements-milp.txt
python -m unittest -v
python verify_gap_results.py --rerun
python generalized_assignment.py --summary-only
```

The full runner without `--summary-only` emits all 576 method-instance rows as JSON. The evidence directory stores the same report split into a summary and one JSON array per scenario. The verifier regenerates each input by seed, validates every stored integer assignment independently, checks the arithmetic infeasibility certificate and recomputes the group summaries. Its optional solver replay compares input fingerprints, statuses, objective values, reference costs and LP bounds; elapsed timings and alternate optimal solver assignments are not required to match.

### Protocol and evidence

144 instances: 12 seeds × 4 scenarios × 3 sizes (10 tasks/3 resources, 24/5, 48/8). Every method receives the same instance within each seed/size/scenario. The three feasible scenario families have a planted feasible solution; the deficit family violates the necessary aggregate capacity condition by construction. Two independent exact reference implementations agree with each other and HiGHS on all 48 small instances. HiGHS solved all 108 planted-feasible cases to integer optimality and all 36 deficit cases to infeasibility with a 5-second per-invocation time limit and zero relative MIP gap target. All solver assignments have validated resource indices, eligibility, consumption, objective and a compatible lower bound. The LP relaxation is a lower bound only on optimal LP termination, not an integer assignment.

| Scenario (36 each) | Cheapest feasible | Scarcity/regret feasible | HiGHS integer optimal | Cheapest mean cost gap* | Scarcity/regret gap* | LP gap† |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loose dense | 36/36 | 36/36 | 36/36 | 6.07% | 0.47% | 0.71% |
| Tight dense | 21/36 | 29/36 | 36/36 | 22.21% | 8.08% | 4.56% |
| Tight sparse | 5/36 | 30/36 | 36/36 | 1.69% | 3.23% | 3.89% |
| Capacity deficit | 0/36 | 0/36 | 0/36‡ | — | — | — |

*Conditional mean gap over validated incumbents only, relative to the certified optimum. Denominators differ, so comparing these conditional gaps alone can be misleading. †Mean (integer optimum minus optimal LP bound) / integer optimum over feasible cases. ‡All 36 deficit instances were proven infeasible by both the integer and LP solvers and by the independent arithmetic certificate; the heuristics only report dead ends.

In the tight-sparse family, scarcity/regret found feasible solutions on 30 cases versus 5 for the cheapest baseline. The apparently smaller conditional gap for cheapest reflects its highly restricted coverage: only four instances supported both heuristics, and all four had equal costs. In tight-dense cases, both completed on 19 instances and scarcity/regret had lower cost on 18 and higher cost on one. This is why completion and quality are reported jointly.

### Timing and methodological limitations

The original run used Python 3.12.16, SciPy 1.17.0 and NumPy 2.3.5 in a Linux x86-64 execution environment with BLAS/OpenMP thread-count environment settings of one. Timings include solver model construction and are one-shot observations on that host, not a controlled performance comparison; SciPy's embedded HiGHS parallel settings were not explicitly controlled. Each summary cell includes median and 95th-percentile wall time (nearest rank). The largest tested size has 48 tasks and 8 resources; 108 successful integer solutions do not establish industrial scalability. Seeds are reused across scenarios and sizes, so the results are descriptive paired comparisons rather than independent statistical replicates. Only synthetic distributions have been evaluated; no claim of performance on external GAP datasets, constraint-programming solvers or live systems is made.

Nineteen local regression tests (seven original and twelve additional) passed with the pinned optional solver installed. The full 144-instance, 576-row optional solver replay passed on the same software environment. Platform-specific solver outcomes may differ at the time limit. Standard-library and optional solver CI checks are separate.

### Provenance and licenses

All experiment inputs are original deterministic synthetic instances and all project code is an independent implementation of classical assignment methods. No private datasets, code, confidential benchmark artifacts or internal results are used. Project license: MIT. The optional pinned SciPy and NumPy packages have BSD licenses; SciPy's public [MILP API](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.milp.html) calls the open-source [HiGHS optimizer](https://github.com/ERGO-Code/HiGHS) (MIT). No third-party source code or solver binary is copied into this repository. The actual package license notices are retained by their own distributions.


**Certification boundary:** For larger instances, optimality denotes HiGHS optimal termination plus a matching finite solver-reported dual bound and independently validated primal witness, not an externally checkable dual proof or cross-solver validation. In an LP time-limit case a fractional incumbent may be present without a certified bound; the current limit status omits it rather than presenting it as a lower bound. No such time-limit case occurred in this fixture.
