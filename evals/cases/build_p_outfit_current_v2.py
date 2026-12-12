"""Build the current-system compatibility protocol for frozen P-Outfit cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = Path(__file__).with_name("p_outfit.json")
DEFAULT_OUTPUT = Path(__file__).with_name("p_outfit_current_v2.json")
SCORE_DIMENSIONS = [
    "request_relevance",
    "request_specificity",
    "outfit_coordination",
    "wearability",
    "freshness",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_protocol(source_path: Path) -> dict[str, Any]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    cases = source.get("cases")
    if source.get("schema_version") != "styleforge.p-outfit-cases.v1":
        raise ValueError("Unsupported P-Outfit source schema")
    if not isinstance(cases, list) or len(cases) != 100:
        raise ValueError("The frozen P-Outfit compatibility protocol requires 100 cases")

    converted: list[dict[str, Any]] = []
    for index, raw in enumerate(cases):
        case_id = str(raw.get("id") or "").strip()
        request = str(raw.get("user_request") or "").strip()
        threshold = float((raw.get("pass_criteria") or {}).get("min_judge_overall") or 60)
        if not case_id or not request or not raw.get("_reviewed"):
            raise ValueError(f"Invalid frozen P-Outfit case at index {index}")
        if set(raw.get("hard_assertions") or ()) != {
            "all_items_in_wardrobe",
            "has_required_slots",
        }:
            raise ValueError(f"Unexpected hard assertions for {case_id}")
        converted.append(
            {
                "id": case_id,
                "split": "validation" if index < 50 else "holdout",
                "evaluation_group": "core",
                "fixture": "p_outfit_all",
                "request": request,
                "expected_route": "outfit_recommend",
                "expected_status": "completed",
                "execution_modes": ["configured"],
                "requested_task_type": "outfit_recommend",
                "required_slot_alternatives": [
                    ["top", "bottom", "footwear"],
                    ["one_piece", "footwear"],
                ],
                "min_outfit_count": 1,
                "max_results": 3,
                "min_judge_overall": threshold,
                "max_duration_ms": 180000,
                "max_llm_calls": 10,
                "quality_track": "primary",
            }
        )

    return {
        "schema_version": "styleforge.wardrobe-quality-benchmark.v2",
        "protocol": "p-outfit-current-compatibility-v1",
        "description": (
            "Current B3 execution on the frozen 100-case P-Outfit requests, "
            "570-item union wardrobe, original 60-point judge threshold, and "
            "original complete-outfit hard constraint."
        ),
        "source": {
            "path": str(source_path.resolve().relative_to(ROOT)),
            "sha256": _sha256(source_path),
            "case_count": len(cases),
        },
        "score_dimensions": SCORE_DIMENSIONS,
        "cases": converted,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    protocol = build_protocol(args.source.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"p_outfit_current_protocol={args.output.resolve()} "
        f"cases={len(protocol['cases'])}"
    )


if __name__ == "__main__":
    main()
