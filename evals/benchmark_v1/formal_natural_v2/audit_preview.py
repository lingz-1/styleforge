"""Audit the 36-case natural-language preview before full reconstruction."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "preview_source.json"
REPORT = HERE / "preview_audit.json"

EXPECTED_TASKS = {
    "outfit_recommend": 6,
    "outfit_modify": 6,
    "style_advice": 6,
    "item_advice": 6,
    "wardrobe_compatibility": 6,
    "wardrobe_gap": 6,
}
EXPECTED_INTERACTIONS = {
    "single_turn": 11,
    "multi_turn": 14,
    "business_resume": 7,
    "edge_case": 4,
}
BANNED_VISIBLE_PATTERNS = {
    "evaluation_hint": r"评测|测试用例|Oracle|Fixture|状态机|目标槽位",
    "tool_instruction": r"使用.{0,8}工具|调用.{0,8}(Agent|agent|API|接口)|查询天气工具",
    "meta_clarification": r"你可以追问|请向我追问|缺少信息时.{0,8}问我",
    "meta_failure": r"如果.{0,12}无法.{0,12}(不要编造|直接指出|返回)|返回失败|返回不可行",
    "unnatural_inventory": r"优先使用已有衣物",
}


def _visible_strings(case: dict[str, Any]) -> list[str]:
    values = [str(case.get("initial_user_message") or "")]
    values.extend(str(turn.get("content") or "") for turn in case.get("scripted_user_turns") or ())
    if case.get("resume_user_message"):
        values.append(str(case["resume_user_message"]))
    return values


def audit() -> dict[str, Any]:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    cases = list(payload.get("cases") or ())
    task_counts = Counter(str(case.get("task_type")) for case in cases)
    interaction_counts = Counter(str(case.get("interaction_type")) for case in cases)
    complexity_counts = Counter(str(case.get("complexity")) for case in cases)
    ids = [str(case.get("case_id") or "") for case in cases]
    initials = ["".join(str(case.get("initial_user_message") or "").split()) for case in cases]

    violations: list[dict[str, str]] = []
    for case in cases:
        for text in _visible_strings(case):
            for label, pattern in BANNED_VISIBLE_PATTERNS.items():
                if re.search(pattern, text, re.IGNORECASE):
                    violations.append({"case_id": case["case_id"], "rule": label, "text": text})

    interaction_issues = []
    for case in cases:
        interaction = case.get("interaction_type")
        if interaction == "single_turn" and (case.get("scripted_user_turns") or case.get("resume_user_message")):
            interaction_issues.append(f"{case['case_id']}: single turn contains follow-up")
        if interaction == "multi_turn" and not case.get("scripted_user_turns"):
            interaction_issues.append(f"{case['case_id']}: multi turn lacks follow-up")
        if interaction == "business_resume" and not case.get("resume_user_message"):
            interaction_issues.append(f"{case['case_id']}: resume message missing")
        if interaction != "business_resume" and case.get("resume_user_message"):
            interaction_issues.append(f"{case['case_id']}: unexpected resume message")

    by_task_patterns: dict[str, set[str]] = defaultdict(set)
    for case in cases:
        message = str(case.get("initial_user_message") or "")
        signature = re.sub(r"[\u4e00-\u9fffA-Za-z0-9]+", "X", message)
        by_task_patterns[str(case["task_type"])].add(signature)

    report = {
        "schema_version": "styleforge.benchmark-v1.natural-preview-audit.v2",
        "status": "pass" if not violations and not interaction_issues else "fail",
        "case_count": len(cases),
        "task_counts": dict(task_counts),
        "interaction_counts": dict(interaction_counts),
        "complexity_counts": dict(complexity_counts),
        "unique_case_id_count": len(set(ids)),
        "unique_initial_message_count": len(set(initials)),
        "task_distribution_pass": dict(task_counts) == EXPECTED_TASKS,
        "interaction_distribution_pass": dict(interaction_counts) == EXPECTED_INTERACTIONS,
        "visible_meta_language_violation_count": len(violations),
        "visible_meta_language_violations": violations,
        "interaction_contract_issue_count": len(interaction_issues),
        "interaction_contract_issues": interaction_issues,
        "surface_pattern_count_by_task": {key: len(value) for key, value in by_task_patterns.items()},
        "human_tone_review_required": True,
        "full_240_generation_allowed": False,
    }
    return report


def main() -> int:
    report = audit()
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
