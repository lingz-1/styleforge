"""Audit whether existing StyleForge data can support Benchmark v1.0."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT / "evals" / "cases"
QUALITY_FILES = (
    "wardrobe_quality.json",
    "wardrobe_quality_real.json",
    "system_quality_v2.json",
    "system_quality_v3.json",
    "system_quality_public_v4.json",
    "p_outfit_current_v2.json",
    "context_system_smoke_v1.json",
)
TARGET_COUNTS = {
    "outfit_recommend": 60,
    "outfit_modify": 50,
    "style_advice": 35,
    "item_advice": 35,
    "wardrobe_compatibility": 30,
    "wardrobe_gap": 30,
}
BENCHMARK_FIELDS = {
    "case_source",
    "risk_level",
    "conversation_mode",
    "expected_feasibility",
    "tool_policy",
    "initial_state",
    "expected_final_state",
    "state_invariants",
    "stability_runs",
    "human_calibration",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_request(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _route(case: dict[str, Any]) -> str:
    return str(
        case.get("expected_route")
        or case.get("task_type")
        or case.get("expected_task_type")
        or ""
    )


def _counter(values: Any) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def _public_wardrobe_audit() -> dict[str, Any]:
    manifest_path = ROOT / "evals" / "fixtures" / "public_wardrobe.json"
    candidates_path = ROOT / "evals" / "fixtures" / "public_wardrobe_candidates.json"
    reviews_path = ROOT / "evals" / "fixtures" / "public_wardrobe_image_reviews.json"
    vision_path = ROOT / "artifacts" / "evaluation" / "public" / "public_wardrobe_vision.json"
    manifest = _load(manifest_path)
    candidates = _load(candidates_path)
    reviews = _load(reviews_path)
    vision = _load(vision_path)
    image_root = Path(str(manifest.get("image_root") or ""))
    items = list(manifest.get("items") or [])
    ids = {str(item.get("dataset_item_id") or "") for item in items}
    available_paths = [
        image_root / str(item.get("relative_image_path") or "") for item in items
    ]
    vision_items = vision.get("items") or {}
    if isinstance(vision_items, list):
        vision_by_id = {
            str(item.get("dataset_item_id") or item.get("item_id") or ""): item
            for item in vision_items
        }
    else:
        vision_by_id = {str(key): value for key, value in vision_items.items()}
    completed = {
        item_id
        for item_id, item in vision_by_id.items()
        if isinstance(item, dict) and item.get("status") == "completed"
    }
    review_items = reviews.get("items") or {}
    return {
        "manifest_item_count": len(items),
        "candidate_item_count": len(candidates.get("items") or []),
        "image_root": str(image_root),
        "image_root_exists": image_root.is_dir(),
        "relative_image_path_count": sum(
            bool(item.get("relative_image_path")) for item in items
        ),
        "existing_image_count": sum(path.is_file() for path in available_paths),
        "vision_cache_item_count": len(vision_by_id),
        "vision_completed_count": len(completed),
        "selected_items_with_completed_vision": len(ids & completed),
        "manual_image_review_count": len(review_items),
        "raw_metadata_nonempty": {
            "color": sum(str(item.get("color") or "").lower() not in {"", "unknown"} for item in items),
            "description": sum(bool(str(item.get("description") or "").strip()) for item in items),
            "features": sum(bool(item.get("features")) for item in items),
        },
    }


def audit() -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    files: dict[str, Any] = {}
    for filename in QUALITY_FILES:
        path = CASE_DIR / filename
        payload = _load(path)
        cases = list(payload.get("cases") or [])
        files[filename] = {
            "schema_version": payload.get("schema_version"),
            "case_count": len(cases),
            "task_counts": _counter(_route(case) or "<none>" for case in cases),
            "split_counts": _counter(
                case.get("split") or case.get("suite") or "unspecified"
                for case in cases
            ),
            "fixture_counts": _counter(case.get("fixture") or "<none>" for case in cases),
            "contract_complete_case_count": sum(BENCHMARK_FIELDS <= set(case) for case in cases),
            "configured_case_count": sum(
                "configured" in (case.get("execution_modes") or []) for case in cases
            ),
            "multi_turn_case_count": sum(bool(case.get("pre_turns")) for case in cases),
            "difficulty_counts": _counter(
                case.get("difficulty") or "unspecified" for case in cases
            ),
        }
        for case in cases:
            route = _route(case)
            if route not in TARGET_COUNTS:
                continue
            request = str(case.get("request") or "").strip()
            records.append(
                {
                    "file": filename,
                    "id": str(case.get("id") or ""),
                    "route": route,
                    "request": request,
                    "normalized_request": _normalize_request(request),
                    "fixture": str(case.get("fixture") or ""),
                    "split": str(case.get("split") or case.get("suite") or "unspecified"),
                    "missing_benchmark_fields": sorted(BENCHMARK_FIELDS - set(case)),
                }
            )

    exact_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    normalized_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    stateful_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        exact_groups[(record["route"], record["request"])].append(record)
        normalized_groups[(record["route"], record["normalized_request"])].append(record)
        stateful_groups[
            (record["route"], record["normalized_request"], record["fixture"])
        ].append(record)

    unique_by_route = Counter(route for route, _request in normalized_groups)
    stateful_unique_by_route = Counter(route for route, _request, _fixture in stateful_groups)
    source_by_route: dict[str, Counter[str]] = defaultdict(Counter)
    fixture_by_route: dict[str, set[str]] = defaultdict(set)
    for group in normalized_groups.values():
        representative = group[0]
        source_by_route[representative["route"]].update({row["file"] for row in group})
        fixture_by_route[representative["route"]].update(row["fixture"] for row in group)

    v3 = _load(CASE_DIR / "system_quality_v3.json").get("cases") or []
    v4 = _load(CASE_DIR / "system_quality_public_v4.json").get("cases") or []
    v3_keys = {(_route(case), str(case.get("request") or "")) for case in v3}
    v4_keys = {(_route(case), str(case.get("request") or "")) for case in v4}
    v3_ids = {str(case.get("id") or "") for case in v3}
    v4_ids = {str(case.get("id") or "") for case in v4}
    shortfall = {
        route: max(0, target - int(unique_by_route.get(route, 0)))
        for route, target in TARGET_COUNTS.items()
    }
    stateful_shortfall = {
        route: max(0, target - int(stateful_unique_by_route.get(route, 0)))
        for route, target in TARGET_COUNTS.items()
    }
    contract_complete = sum(not record["missing_benchmark_fields"] for record in records)
    missing_benchmark_fields = Counter(
        field_name
        for record in records
        for field_name in record["missing_benchmark_fields"]
    )
    external_roots = {
        str(path): path.exists()
        for path in (
            Path(r"E:\image.tar\image\images"),
            Path(r"E:\style-dataset"),
            Path(r"E:\01-style-dataset\p-outfit"),
        )
    }
    report = {
        "schema_version": "styleforge.agent-benchmark-data-audit.v1",
        "quality_case_files": files,
        "aggregate": {
            "raw_six_task_case_count": len(records),
            "exact_unique_route_request_count": len(exact_groups),
            "normalized_unique_route_request_count": len(normalized_groups),
            "stateful_unique_route_request_fixture_count": len(stateful_groups),
            "duplicate_record_count_after_normalization": len(records) - len(normalized_groups),
            "normalized_unique_by_task": dict(sorted(unique_by_route.items())),
            "stateful_unique_by_task": dict(sorted(stateful_unique_by_route.items())),
            "target_by_task": TARGET_COUNTS,
            "naive_shortfall_by_task": shortfall,
            "stateful_shortfall_by_task": stateful_shortfall,
            "contract_complete_case_count": contract_complete,
            "missing_benchmark_field_counts": dict(sorted(missing_benchmark_fields.items())),
            "multi_turn_record_count": sum(
                files[filename]["multi_turn_case_count"] for filename in files
            ),
            "interruption_recovery_record_count": 0,
            "duplicate_groups": sum(len(group) > 1 for group in normalized_groups.values()),
            "system_quality_v3_v4_shared_requests": len(v3_keys & v4_keys),
            "system_quality_v3_v4_shared_case_ids": len(v3_ids & v4_ids),
            "system_quality_v3_request_count": len(v3_keys),
            "system_quality_v4_request_count": len(v4_keys),
        },
        "coverage_by_task": {
            route: {
                "unique_request_count": int(unique_by_route.get(route, 0)),
                "stateful_unique_count": int(stateful_unique_by_route.get(route, 0)),
                "target_count": target,
                "fixture_count": len(fixture_by_route.get(route, set())),
                "source_files": dict(sorted(source_by_route.get(route, {}).items())),
            }
            for route, target in TARGET_COUNTS.items()
        },
        "largest_duplicate_groups": [
            {
                "route": key[0],
                "request": group[0]["request"],
                "occurrences": len(group),
                "sources": sorted({row["file"] for row in group}),
                "ids": sorted(row["id"] for row in group),
            }
            for key, group in sorted(
                normalized_groups.items(), key=lambda item: len(item[1]), reverse=True
            )
            if len(group) > 1
        ][:20],
        "public_wardrobe": _public_wardrobe_audit(),
        "external_roots": external_roots,
        "assessment": {
            "supports_ci_regression": True,
            "supports_small_configured_pilot": True,
            "supports_frozen_240_holdout_manifest": False,
            "supports_release_evaluation_now": False,
            "supports_40x3_stability_now": False,
            "supports_72_case_human_calibration_now": False,
            "blocking_reasons": [
                "Benchmark v1.0 currently contains frozen P0 specifications, not the formal 240-case dataset.",
                "P1 scenario construction, fact binding, state fixtures, and validation are implemented but contain no formal cases.",
                "The 24-case P2 pilot is program-validated but still awaits human approval and real external-model execution.",
            ],
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "evaluation" / "agent_benchmark_data_audit.json",
    )
    args = parser.parse_args()
    report = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
