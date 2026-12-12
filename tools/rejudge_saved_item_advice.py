"""Blindly rejudge a saved item-advice answer without regenerating outfits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from evals.runners.evaluate_wardrobe_quality import (
    WORKSPACE_ROOT, _item_fact_text, _judge_fact_catalog, _project_fixed_judge_facts,
)
from evals.p_outfit_vision import load_visual_attribute_cache
from evals.wardrobe_fixtures import load_fixture
from styleforge.common.console import configure_utf8_console
from styleforge.common.files import write_json_atomic
from styleforge.core.config import Settings
from styleforge.llm.client import llm_client_from_settings
from styleforge.llm.system_judge import _INTERNAL_RESULT_FIELDS, judge_request_fingerprint, judge_system_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    source, target = args.source.resolve(), args.report.resolve()
    if not source.is_relative_to(WORKSPACE_ROOT) or not target.is_relative_to(WORKSPACE_ROOT) or source == target:
        raise SystemExit("Use distinct workspace source/output paths")
    source_bytes = source.read_bytes()
    report = json.loads(source_bytes)
    row = next(row for row in report["results"] if row["id"] == args.case)
    if row["actual_route"] != "item_advice":
        raise SystemExit("Only saved item-advice task answers are supported")
    public_protocol = report.get("public_wardrobe_protocol") or {}
    if public_protocol:
        manifest = Path(public_protocol["manifest_path"])
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != public_protocol["manifest_sha256"]:
            raise SystemExit("Frozen public wardrobe changed")
    vision_path = Path(report["judge_vision_attributes"]["path"])
    vision_hash = hashlib.sha256(vision_path.read_bytes()).hexdigest()
    if vision_hash != report["judge_vision_attributes"]["sha256"]:
        raise SystemExit("Frozen judge vision facts changed")
    fixture = load_fixture(row["fixture"])
    projected = _project_fixed_judge_facts(fixture.items, load_visual_attribute_cache(vision_path))
    by_id, wardrobe_texts = _judge_fact_catalog(projected, projected)
    selected_texts = [_item_fact_text(by_id[uid]) for uid in sorted(row["top_item_ids"]) if uid in by_id]
    kwargs = dict(task_type="item_advice", request=row["request"], result=row["actual_result"],
                  selected_item_texts=selected_texts, wardrobe_item_texts=wardrobe_texts)
    llm = llm_client_from_settings(Settings.from_env())
    if llm is None:
        raise SystemExit("Configured API is required")
    started = perf_counter()
    judged = judge_system_result(llm, **kwargs)
    supplement = {
        "schema_version": "styleforge.saved-answer-blind-rejudge.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "case": args.case, "purpose": "Remove new Critic metadata from the saved task answer; no generation rerun",
        "generation_calls": 0, "outfit_scores_rejudged": False,
        "superseded_task_judge": row["independent_judge"], "independent_judge": judged,
        "outfit_quality_unchanged": row["outfit_quality"],
        "stripped_internal_fields": sorted(_INTERNAL_RESULT_FIELDS),
        "judge_request_fingerprint": judge_request_fingerprint(**kwargs),
        "judge_duration_ms": round((perf_counter() - started) * 1000, 2),
        "vision_sha256": vision_hash,
    }
    write_json_atomic(target, supplement)
    configure_utf8_console()
    print(json.dumps(supplement, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
