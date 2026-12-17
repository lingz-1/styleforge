"""Check frozen inputs and B0 ownership offline. No production generation scores."""

import argparse
import json
from pathlib import Path

from evals.fixture_feasibility import audit_fixture_feasibility
from evals.quality_benchmark import DEFAULT_CASES_PATH, load_quality_cases
from evals.system_quality_baselines import CategoryBaseline
from evals.wardrobe_fixtures import load_fixture


def check_cases(path: Path) -> list[dict]:
    cases = [c for c in load_quality_cases(path) if "deterministic" in c.execution_modes]
    if len(cases) != 42 or len({c.case_id for c in cases}) != 42:
        raise ValueError("Expected 42 distinct frozen offline cases")
    baseline = CategoryBaseline("B0")
    rows = []
    for case in cases:
        fixture = load_fixture(case.fixture)
        owned = {item.item_id for item in fixture.items}
        audit = audit_fixture_feasibility(case, fixture)
        payload = baseline.execute(case, fixture).payload
        outfits = payload["result"]["recommendations"]
        valid = all(
            outfit["item_ids"] and set(outfit["item_ids"]) <= owned
            and len(set(outfit["item_ids"])) == len(outfit["item_ids"])
            for outfit in outfits
        )
        feasible = audit.feasible_outfit_count >= max(1, case.min_outfit_count)
        expected = {"completed": feasible, "infeasible": audit.feasible_outfit_count == 0}
        rows.append({
            "id": case.case_id,
            "expected_status": case.expected_status,
            "capacity": audit.to_dict(),
            "baseline_outfits": len(outfits),
            "passed": bool(
                len(owned) == len(fixture.items)
                and case.expected_route == "outfit_recommend"
                and expected.get(case.expected_status, False)
                and valid
                and payload["status"] == ("completed" if outfits else "infeasible")
                and bool(outfits) == feasible
            ),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = check_cases(args.cases)
    failures = [r["id"] for r in rows if not r["passed"]]
    summary = {"scope": "fixture_capacity_and_B0_ownership", "case_count": len(rows),
               "passed_count": len(rows) - len(failures), "failures": failures}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({**summary, "results": rows}, indent=2), encoding="utf8")
    print(json.dumps(summary))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
