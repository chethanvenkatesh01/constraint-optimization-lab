"""Validate the published GAP evidence; optionally replay all cases with SciPy/HiGHS."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from generalized_assignment import (
    METHODS, SCENARIOS, SIZES, fingerprint, make_instance, minimum_total_consumption,
    objective, run, summarize,
)

ROOT = Path(__file__).resolve().parent / "gap_results"


def check(root: Path = ROOT, rerun: bool = False):
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    report["rows"] = []
    for scenario in SCENARIOS:
        report["rows"].extend(json.loads((root / f"{scenario}.json").read_text(encoding="utf-8")))
    cfg = report["configuration"]
    assert cfg["sizes"] == [list(s) for s in SIZES]
    assert cfg["scenarios"] == list(SCENARIOS)
    expected_keys = [
        (scenario, n, m, seed, method)
        for scenario in SCENARIOS for n, m in SIZES
        for seed in range(cfg["first_seed"], cfg["first_seed"] + cfg["seeds"])
        for method in METHODS
    ]
    rows = report["rows"]
    assert [(r["scenario"], r["tasks"], r["resources"], r["seed"], r["method"]) for r in rows] == expected_keys
    assert len(rows) == report["method_evaluations"]
    assert len(rows) // len(METHODS) == report["distinct_instances"]
    assert len({r["instance_sha256"] for r in rows}) == report["distinct_instances"]
    assert sum(r["reference_status"] is not None for r in rows) // len(METHODS) == report["independent_reference_checks"]
    assert sum(r["arithmetic_infeasibility_certificate"] for r in rows) // len(METHODS) == report["arithmetic_infeasibility_certificates"]
    for r in rows:
        p = make_instance(r["seed"], r["tasks"], r["resources"], r["scenario"])
        assert fingerprint(p) == r["instance_sha256"]
        assert list(p.capacities) == r["capacities"]
        assert minimum_total_consumption(p) == r["minimum_total_consumption"]
        assert r["arithmetic_infeasibility_certificate"] == (sum(p.capacities) < minimum_total_consumption(p))
        if r["assignment"] is not None:
            assert objective(p, r["assignment"])[0] == r["cost"]
        else:
            assert r["cost"] is None
        assert r["seconds"] >= 0 and math.isfinite(r["seconds"])
        if r["method"] in ("cheapest", "scarcity_regret"):
            assert r["status"] in ("DEAD_END", "FEASIBLE")
        if r["status"] == "OPTIMAL":
            assert r["cost"] == r["certified_optimum"]
            assert math.isclose(r["cost"], r["lower_bound"], abs_tol=1e-5, rel_tol=0.0)
        if r["certified_optimum"] is not None:
            opt = r["certified_optimum"]
            if r["cost"] is not None:
                assert r["cost"] >= opt
                assert math.isclose(r["relative_gap"], (r["cost"] - opt) / opt, abs_tol=1e-12)
            if r["lower_bound"] is not None:
                assert r["lower_bound"] <= opt + 1e-5
            if r["status"] == "LOWER_BOUND":
                assert math.isclose(r["lp_integrality_gap"], (opt-r["lower_bound"])/opt, abs_tol=1e-12)
    assert summarize(rows) == report["summary"]
    if rerun:
        fresh = run(cfg["seeds"], cfg["first_seed"])
        assert len(fresh["rows"]) == len(rows)
        keys = ("instance_sha256", "method", "status", "cost", "certified_optimum", "reference_cost", "reference_status")
        for expected, observed in zip(rows, fresh["rows"]):
            assert all(expected[k] == observed[k] for k in keys), (expected["instance_sha256"], expected["method"])
            if expected["status"] == "LOWER_BOUND":
                assert math.isclose(expected["lower_bound"], observed["lower_bound"], rel_tol=0.0, abs_tol=1e-5)
            if expected["method"] in ("cheapest", "scarcity_regret"):
                # Alternate optimal MILP assignments are not a reproducibility failure.
                assert expected["assignment"] == list(observed["assignment"]) if observed["assignment"] is not None else expected["assignment"] is None
    return {"structurally_verified_instances": report["distinct_instances"],
            "verified_rows": report["method_evaluations"], "full_solver_replay": rerun}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(rerun=args.rerun), sort_keys=True))
