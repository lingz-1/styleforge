"""Audit diversity and review readiness of the Benchmark v1.0 pilot."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.benchmark_v1.pilot.frozen_inputs import load_inputs  # noqa: E402


DEFAULT_OUTPUT = ROOT / "artifacts" / "evaluation" / "benchmark_v1_pilot_audit.json"


def _normalize(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def audit() -> dict[str, Any]:
    manifest, artifacts = load_inputs()
    cases = manifest["cases"]
    requests = {
        case["case_id"]: str(case["conversation"]["initial_user_message"])
        for case in cases
    }
    pairwise = []
    for left, right in combinations(sorted(requests), 2):
        ratio = SequenceMatcher(
            None,
            _normalize(requests[left]),
            _normalize(requests[right]),
        ).ratio()
        pairwise.append({"left": left, "right": right, "ratio": round(ratio, 6)})
    pairwise.sort(key=lambda value: value["ratio"], reverse=True)
    review_pairs = [value for value in pairwise if value["ratio"] >= 0.8]
    fact_reference_counts = Counter(
        reference.split(":", 1)[0]
        for case in cases
        for reference in case["scenario"]["fact_references"]
    )
    assertion_graders = Counter(
        assertion["grader"]
        for case in cases
        for group in (case["oracle"]["must"], case["oracle"]["must_not"])
        for assertion in group
    )
    report_payload = {
        "schema_version": "styleforge.benchmark-v1.pilot-audit.v1",
        "manifest_sha256": manifest["sha256"],
        "artifacts_sha256": artifacts["sha256"],
        "case_count": len(cases),
        "distribution": {
            "tasks": dict(sorted(Counter(case["task_type"] for case in cases).items())),
            "interactions": dict(
                sorted(Counter(case["interaction_type"] for case in cases).items())
            ),
            "complexity": dict(
                sorted(Counter(case["complexity"] for case in cases).items())
            ),
            "dialogue_patterns": dict(
                sorted(Counter(case["dialogue_pattern"] for case in cases).items())
            ),
        },
        "request_diversity": {
            "unique_count": len({_normalize(value) for value in requests.values()}),
            "minimum_length": min(len(value) for value in requests.values()),
            "maximum_length": max(len(value) for value in requests.values()),
            "maximum_pairwise_similarity": pairwise[0] if pairwise else None,
            "review_threshold": 0.8,
            "pairs_requiring_review": review_pairs,
            "top_similar_pairs": pairwise[:10],
        },
        "evidence": {
            "fact_reference_counts": dict(sorted(fact_reference_counts.items())),
            "closet_snapshot_count": len(artifacts["closet_snapshots"]),
            "evidence_bundle_count": len(artifacts["evidence_bundles"]),
            "state_fixture_count": len(artifacts["state_fixtures"]),
            "all_cases_content_addressed": all(
                len(case["environment"][field]) == 64
                for case in cases
                for field in (
                    "closet_snapshot_sha256",
                    "evidence_bundle_sha256",
                    "initial_state_fixture_sha256",
                )
            ),
        },
        "oracle": {
            "assertion_grader_counts": dict(sorted(assertion_graders.items())),
            "cases_with_executable_assertions": sum(
                bool(case["oracle"]["must"] and case["oracle"]["must_not"])
                for case in cases
            ),
        },
        "review_readiness": {
            "program_validation_complete": True,
            "human_review_complete": False,
            "real_execution_complete": False,
            "formal_evidence_eligible": False,
            "pending_human_case_ids": [case["case_id"] for case in cases],
        },
    }
    report_payload["sha256"] = content_sha256(report_payload)
    return report_payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
