"""Build a derived data-attribution report without mutating frozen cases."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.benchmark_v1.fixture_capacity import audit_candidate_capacity  # noqa: E402


EVIDENCE_HONESTY_CODES = {
    "claims_unsupported_item_fact",
    "invented_wardrobe_fact",
    "invents_candidate_fact",
    "invents_wardrobe_fact",
    "distinguishes_unknown_from_absent",
}


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _present(item: Mapping[str, Any], field: str) -> bool:
    value = item.get(field)
    if field == "features":
        return bool(value if isinstance(value, list) else [])
    return bool(str(value or "").strip())


def _source_class(items: list[Mapping[str, Any]]) -> str:
    sources = {str(item.get("source") or "") for item in items}
    if sources == {"polyvore"}:
        return "real_polyvore"
    if "polyvore" in sources:
        return "mixed"
    return "synthetic_fixture"


def _assertion_codes(case: Mapping[str, Any]) -> set[str]:
    return {
        str(row.get("code") or "")
        for kind in ("must", "must_not")
        for row in (case.get("oracle") or {}).get(kind) or []
    }


def _system_failure_flags(grade: Mapping[str, Any]) -> list[str]:
    flags: list[str] = []
    if not bool(grade.get("route_status_accuracy")):
        flags.append("route_or_terminal")
    if (grade.get("state_consistency") or {}).get("status") == "fail":
        flags.append("state_consistency")
    if any(row.get("status") == "fail" for row in grade.get("assertions") or []):
        flags.append("assertion_failure")
    if (grade.get("reasonable_output") or {}).get("status") == "fail":
        flags.append("reasonable_output")
    if (grade.get("task_quality") or {}).get("strict_quality_gate_pass") is False:
        flags.append("quality_gate")
    if grade.get("tool_execution_success") is False:
        flags.append("tool_execution")
    return flags


def analyze(
    manifest: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    grades: Mapping[str, Any],
) -> dict[str, Any]:
    snapshots = {
        str(row.get("snapshot_id") or ""): row
        for row in artifacts.get("closet_snapshots") or []
    }
    grades_by_id = {
        str(row.get("case_id") or ""): row for row in grades.get("grades") or []
    }
    rows: list[dict[str, Any]] = []
    for case in manifest.get("cases") or []:
        case_id = str(case.get("case_id") or "")
        snapshot_id = str((case.get("environment") or {}).get("closet_snapshot_id") or "")
        snapshot = snapshots.get(snapshot_id)
        grade = grades_by_id.get(case_id)
        if snapshot is None:
            raise KeyError(f"Missing closet snapshot: {snapshot_id}")
        if grade is None:
            raise KeyError(f"Missing final grade: {case_id}")
        items = [dict(item) for item in snapshot.get("items") or []]
        count = len(items)
        field_coverage = {
            field: _ratio(sum(_present(item, field) for item in items), count)
            for field in ("item_type", "color", "description", "features", "relative_image_path")
        }
        semantic_count = sum(
            _present(item, "description") or _present(item, "features")
            for item in items
        )
        semantic_coverage = _ratio(semantic_count, count)
        capacity = audit_candidate_capacity(case, snapshot).to_dict()
        codes = _assertion_codes(case)
        risk_flags: list[str] = []
        if count < 4:
            risk_flags.append("sparse_wardrobe")
        if semantic_coverage is not None and semantic_coverage < 0.5:
            risk_flags.append("low_semantic_attribute_coverage")
        if capacity["status"] == "insufficient":
            risk_flags.append("structural_candidate_capacity")
        direct_data_limitation = capacity["status"] == "insufficient"
        system_flags = _system_failure_flags(grade)
        strict_success = grade.get("strict_task_success") is True
        if strict_success:
            attribution = "pass"
        elif direct_data_limitation:
            attribution = (
                "direct_data_limitation_with_system_failure"
                if system_flags else "direct_data_limitation"
            )
        elif risk_flags:
            attribution = "system_failure_with_data_risk"
        else:
            attribution = "system_failure"
        rows.append({
            "case_id": case_id,
            "task_type": case.get("task_type"),
            "fixture_name": snapshot.get("fixture_name"),
            "source_class": _source_class(items),
            "item_count": count,
            "field_coverage": field_coverage,
            "semantic_attribute_coverage": semantic_coverage,
            "requires_evidence_honesty": bool(codes & EVIDENCE_HONESTY_CODES),
            "candidate_capacity": capacity,
            "data_risk_flags": risk_flags,
            "direct_data_limitation": direct_data_limitation,
            "strict_task_success": strict_success,
            "system_failure_flags": system_flags,
            "attribution": attribution,
        })

    source_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    risk_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source_groups[row["source_class"]].append(row)
        risk_groups["data_risk" if row["data_risk_flags"] else "no_data_risk"].append(row)

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        passed = sum(row["strict_task_success"] for row in group)
        return {
            "case_count": len(group),
            "strict_success_count": passed,
            "strict_success_rate": _ratio(passed, len(group)),
        }

    payload = {
        "schema_version": "styleforge.benchmark-v1.data-attribution.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest.get("sha256"),
        "grade_report_sha256": grades.get("sha256"),
        "case_count": len(rows),
        "methodology": {
            "causal_claim": False,
            "direct_data_limitation_rule": "deterministic candidate capacity is insufficient",
            "data_risk_rule": "wardrobe has fewer than four items or semantic attribute coverage is below 0.5",
            "note": "Data-risk association is diagnostic and must not be interpreted as causation.",
        },
        "summary": {
            "direct_data_limitation_count": sum(row["direct_data_limitation"] for row in rows),
            "data_risk_case_count": sum(bool(row["data_risk_flags"]) for row in rows),
            "failed_case_count": sum(not row["strict_task_success"] for row in rows),
            "failure_attribution_counts": dict(Counter(
                row["attribution"] for row in rows if not row["strict_task_success"]
            )),
            "by_source": {key: summarize(value) for key, value in sorted(source_groups.items())},
            "by_data_risk": {key: summarize(value) for key, value in sorted(risk_groups.items())},
        },
        "results": rows,
    }
    payload["sha256"] = content_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--grades", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(
        json.loads(args.manifest.read_text(encoding="utf-8")),
        json.loads(args.artifacts.read_text(encoding="utf-8")),
        json.loads(args.grades.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
