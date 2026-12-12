"""Audit frozen Benchmark v1 cases for candidate-capacity mismatches."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.benchmark_v1.fixture_capacity import audit_candidate_capacity  # noqa: E402


DEFAULT_MANIFEST = ROOT / "evals" / "benchmark_v1" / "formal_natural_v2" / "natural_pilot_manifest.json"
DEFAULT_ARTIFACTS = ROOT / "evals" / "benchmark_v1" / "formal_natural_v2" / "natural_pilot_artifacts.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "evaluation" / "benchmark_v1_fixture_capacity_audit.json"


def audit(manifest: dict[str, Any], artifacts: dict[str, Any]) -> dict[str, Any]:
    snapshots = {
        str(row.get("snapshot_id") or ""): row
        for row in artifacts.get("closet_snapshots") or ()
    }
    rows = []
    for case in manifest.get("cases") or ():
        snapshot_id = str((case.get("environment") or {}).get("closet_snapshot_id") or "")
        snapshot = snapshots.get(snapshot_id)
        if snapshot is None:
            raise KeyError(f"Missing closet snapshot: {snapshot_id}")
        rows.append(audit_candidate_capacity(case, snapshot).to_dict())
    payload = {
        "schema_version": "styleforge.benchmark-v1.fixture-capacity-audit.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest.get("sha256"),
        "case_count": len(rows),
        "applicable_case_count": sum(row["status"] != "not_applicable" for row in rows),
        "insufficient_case_count": sum(row["status"] == "insufficient" for row in rows),
        "insufficient_case_ids": [
            row["case_id"] for row in rows if row["status"] == "insufficient"
        ],
        "results": rows,
    }
    payload["sha256"] = content_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fail-on-insufficient", action="store_true")
    args = parser.parse_args()
    report = audit(
        json.loads(args.manifest.read_text(encoding="utf-8")),
        json.loads(args.artifacts.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "case_count": report["case_count"],
        "applicable_case_count": report["applicable_case_count"],
        "insufficient_case_count": report["insufficient_case_count"],
        "insufficient_case_ids": report["insufficient_case_ids"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 1 if args.fail_on_insufficient and report["insufficient_case_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
