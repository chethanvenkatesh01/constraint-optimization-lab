# Experiment 02: Capacitated generalized assignment

## Frozen protocol

The question is whether inexpensive local decisions remain reliable when tasks have heterogeneous resource demands, multiple tasks may share one resource, and capacity and compatibility constraints interact. This is an independently constructed, controlled benchmark of the classical generalized assignment problem (GAP). It is not an enterprise workload or an external benchmark suite.

Each task must be assigned to exactly one eligible resource. An eligible pair has integer cost and integer capacity consumption, both positive. Ineligible pairs have no decision variable. Each resource has a separately enforced integer capacity. Minimize total cost with binary pair assignments. Unlike one-to-one assignment, even a complete assignment can be infeasible because of accumulated resource consumption.

### Fixed experimental design

- 12 deterministic seeds per scenario/size cell: 17200–17211.
- Sizes: 10 tasks/3 resources, 24/5, and 48/8.
- Four scenarios: dense loose capacity (planted feasible solution and 50% capacity slack), dense tight capacity (planted feasible, 0–1 extra capacity units), sparse tight capacity (planted feasible and a 30% chance of each remaining edge), and capacity-deficit (sparse compatibility, total capacity less than the sum of each task's minimum eligible consumption; provably infeasible).
- Costs 1–99; consumption 1–10. A shuffled round-robin assignment is planted to guarantee a witness in feasible scenarios.
- 144 distinct generated instances; every compared method sees identical inputs. SHA-256 of each canonical instance representation identifies that exact input.
- Heuristic baseline: task order cheapest feasible assignment; stronger baseline: scarcity-first and regret-based choice. Neither can declare infeasibility.
- Professional open-source solver: SciPy `milp` (HiGHS). Fixed node-independent 5-second solve limit per problem, exact relative MIP gap target 0. Accept a returned incumbent only after independent integer and capacity/objective validation. Status 0 alone is not enough: require a compatible finite lower bound for `OPTIMAL` and otherwise downgrade. Time/iteration-limit exits retain only validated incumbent solutions and lower bounds, if available; do not call them optimal. LP relaxation provides a lower bound using identical constraints, not a feasible integer solution.
- All 48 small instances also solved by independent enumeration and memoized exact DP. Agreement on feasibility and cost is mandatory. All 36 deliberate capacity-deficit instances require an arithmetic infeasibility certificate and solver agreement. Any mismatch is an error rather than a silently omitted result.
- Wall-clock solver timings are descriptive and measured once per method-instance invocation on the recorded host; timings include model construction. Report median/p95, but do not treat single-host timings as a production performance ranking. Record solver versions, platform, and timeout.

### Metrics and acceptance

For each scenario/size/method: status counts, number of validated feasible solutions, optimal matches among instances with certified integer optimum, paired cost gaps conditional on both a valid incumbent and certified optimum, median and p95 wall time. Report the LP integrality gap conditional on certified optimum and valid LP bound. No numerical gap is assigned to a heuristic dead end or unknown solver status. Include complete per-instance records (hashes, statuses, costs, assignment witnesses, capacities, bounds, node count and timings). Aggregate results cannot substitute for recomputable raw records.

Unit tests cover independent witness validation, forbidden pairs, capacity overload, counterexamples, ties, exact/reference agreement, deterministic generation, solver optimum and failure taxonomy when installed, and summary accounting. Default standard-library tests still run without SciPy; the separate solver CI pins dependencies and tests actual HiGHS runs. Deterministic objective/status checks separate from platform-dependent timings.

### Boundaries

This is synthetic evidence about explicitly selected families, not general algorithm superiority, claimed production scaling, or a real customer evaluation. No private or external data, proprietary code, or confidential benchmark is used. Seeded results are descriptive, correlated across scenarios, and not statistical confidence intervals. Solver timings may vary with CPU, threading, compiler, libraries and contention; a time limit may produce a different valid outcome on another host.
