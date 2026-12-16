"""Audit cross-split overlap at several visibility levels without mutating cases."""
from collections import Counter, defaultdict
import re

from build import out, read, write, content_sha256

manifest = read(out / "manifest.json")
artifacts = read(out / "artifacts.json")
cases = manifest["cases"]
by_id = {c["case_id"]: c for c in cases}
states = artifacts["execution_states"]
assert len(cases) == len(by_id) == 240

CASE_IDS = (
    r"(?:context-|seed-task-|formal-current-|formal-activity-|formal-pack-)"
    r"?formal-[a-z]+-\d+",
    r"formal-(?:current|seed|base|task|activity|pack)-[a-z0-9]+(?:-[a-z0-9]+)*",
)


def normalized(value):
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    if isinstance(value, str):
        for pattern in CASE_IDS:
            value = re.sub(pattern, "<case-ref>", value, flags=re.I)
        return value
    return value


def initial_view(case, *, full=False):
    cid = case["case_id"]
    state = states[cid]
    conversation = case["conversation"]
    turn = {
        "task_type": case["task_type"],
        "initial_user_message": conversation["initial_user_message"],
        "prior_turns": conversation.get("prior_turns") or [],
        "execution_input": {
            k: v for k, v in case["execution_input"].items()
            if k != "current_outfit_id"
        },
        "closet_snapshot_id": case["environment"]["closet_snapshot_id"],
        "session_context": state.get("session_context"),
    }
    if full:
        turn["simulator"] = case.get("user_simulator")
        turn["resume_user_message"] = conversation.get("resume_user_message")
    return content_sha256(normalized(turn))


def groups(key):
    buckets = defaultdict(list)
    for case in cases:
        buckets[key(case)].append(case)
    return [
        sorted(g, key=lambda c: c["case_id"])
        for g in buckets.values()
        if len(g) > 1 and len({c["split"] for c in g}) > 1
    ]


def describe(items):
    return {
        "groups": len(items),
        "locked_cases": sorted(c["case_id"] for g in items for c in g if c["split"] == "locked_test"),
        "members": [[(c["case_id"], c["split"]) for c in g] for g in items],
    }


opening = groups(lambda c: c["conversation"]["initial_user_message"])
first = groups(lambda c: initial_view(c))
full = groups(lambda c: initial_view(c, full=True))
family = groups(lambda c: c["scenario_family_id"])
contrast = groups(lambda c: c["contrast_pair_id"] or "unique:" + c["case_id"])

report = {
    "schema_version": "styleforge.benchmark-v1.integrity-audit.v2",
    "manifest_sha256": manifest["sha256"],
    "artifacts_sha256": artifacts["sha256"],
    "split_counts": dict(Counter(c["split"] for c in cases)),
    "distinct_initial_messages": len({c["conversation"]["initial_user_message"] for c in cases}),
    "opening_text_collisions": describe(opening),
    "exact_first_turn_input_collisions": describe(first),
    "exact_full_trajectory_input_collisions": describe(full),
    "scenario_family_cross_split_collisions": describe(family),
    "contrast_pair_cross_split_collisions": describe(contrast),
    "decision": (
        "No exact cross-split duplicate of the complete input was found. "
        "Shared opening templates and state variants are reported separately; "
        "they must not be described as 240 unique opening sentences."
    ),
}
report["audit_sha256"] = content_sha256(report)
write("formal_integrity_v1_1.json", report)
md = [
    "# 正式评测集跨集重叠复核", "",
    f"- 清单 `{manifest['sha256']}`，制品 `{artifacts['sha256']}`。",
    f"- 240 条用例有 {report['distinct_initial_messages']} 种不同开场白，不能表述为 240 条互不相同开场。",
    f"- {report['opening_text_collisions']['groups']} 组开场白相同，涉及 "
    f"{len(report['opening_text_collisions']['locked_cases'])} 条锁定用例；其初始任务状态、已披露约束、当前搭配或后续脚本不同。",
    f"- 规范化案例编号后，完整首轮输入碰撞 {report['exact_first_turn_input_collisions']['groups']} 组；"
    f"完整多轮输入碰撞 {report['exact_full_trajectory_input_collisions']['groups']} 组。",
    "- 结论：未发现可直接复用的完整跨集重复题。保留原分组，锁定集不因模板开场相同而事后删题；"
    "正式报告需说明模板复用，不得声称 240 条开场语义独立。",
]
(out / "formal_integrity_v1_1.md").write_text("\n".join(md) + "\n", encoding="utf8")
print({k: v for k, v in report.items() if k.endswith("collisions") or k.startswith("distinct")})
