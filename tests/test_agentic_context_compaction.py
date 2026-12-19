"""Unit tests for deterministic, section-aware runtime-context compaction."""

from __future__ import annotations

import json

from styleforge.agentic.context.compaction import CompactNode, _trim_section
from styleforge.agentic.context.guard import (
    CONTEXT_OVER_BUDGET,
    ContextGuard,
)
from styleforge.agentic.context.prompt_assembler import PromptBundle


def _runtime(plan: str, evidence: str, grounding: str) -> str:
    return "\n\n".join(
        (
            f"【任务计划】\n{plan}",
            f"【研究原始证据】\n{evidence}",
            f"【环境定位】\n{grounding}",
        )
    )


def test_compaction_is_a_noop_within_budget() -> None:
    text = _runtime("目标：看剧\n下一步：检索天气", "证据" * 20, "活动：看剧")
    result = CompactNode().compact(text, len(text) + 100)

    assert result.text == text
    assert result.reclaimed_chars == 0
    assert result.dropped_sections == ()
    assert result.trimmed_sections == ()
    assert not result.changed


def test_compaction_keeps_plan_and_late_grounding_before_trimming_evidence() -> None:
    plan = "目标：看剧\n下一步：检索天气"
    grounding = "活动：看剧\n决策：上下文已足够，可直接推荐"
    text = _runtime(plan, "原始证据内容。" * 400, grounding)
    assert len(text) > 2_000

    result = CompactNode().compact(text, 420)

    assert len(result.text) <= 420
    assert result.reclaimed_chars == len(text) - len(result.text)
    # The output preserves source order even though the allocator budgeted
    # the late grounding block ahead of the huge earlier evidence block.
    assert result.text.index("【任务计划】") < result.text.index("【研究原始证据】")
    assert result.text.index("【研究原始证据】") < result.text.index("【环境定位】")
    assert "【任务计划】" in result.text
    assert "目标：看剧" in result.text
    assert "【环境定位】" in result.text
    assert "决策：上下文已足够，可直接推荐" in result.text
    assert "研究原始证据" in result.trimmed_sections
    assert "研究原始证据" not in result.dropped_sections
    assert "…[本段已压缩，省略中间部分]…" in result.text
    assert "【上下文压缩说明】" in result.text


def test_compaction_omits_lowest_priority_blocks_when_core_uses_budget() -> None:
    plan = "目标：看剧\n" + "计划步骤" * 30
    grounding = "环境事实" * 30
    text = _runtime(plan, "证据" * 1_000, grounding)

    result = CompactNode().compact(text, 260)

    assert len(result.text) <= 260
    assert "【研究原始证据】" not in result.text
    assert "研究原始证据" in result.dropped_sections
    assert "【任务计划】" in result.text
    assert "目标：看剧" in result.text
    assert "【上下文压缩说明】" in result.text


def test_compaction_respects_very_small_budgets() -> None:
    text = _runtime("目标：看剧", "证据" * 60, "决策：可直接推荐")
    node = CompactNode()
    for budget in (1, 3, 10, 20, 40, 80, 140, 260):
        result = node.compact(text, budget)
        assert len(result.text) <= budget


def test_json_trimming_keeps_whole_members_and_an_explicit_omission_envelope() -> None:
    obj = {
        "hard_constraint": "必须保留的原始约束。" * 80,
        "status": "confirmed",
        "other": "另一段完整内容。" * 80,
        "budget": 600,
    }
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    trimmed = _trim_section(text, 360)
    parsed = json.loads(trimmed)

    assert len(trimmed) <= 360
    assert parsed["_compacted"] is True
    assert parsed["omitted_fields"] == len(obj) - len(parsed["kept_fields"])
    assert parsed["omitted_fields"] > 0
    for key, value in parsed["kept_fields"].items():
        assert obj[key] == value
    assert parsed["note"]


def test_json_array_trimming_never_cuts_an_item() -> None:
    values = [f"完整条目 {index}。" + "细节" * 70 for index in range(8)]
    trimmed = _trim_section(json.dumps(values, ensure_ascii=False), 420)
    parsed = json.loads(trimmed)

    assert len(trimmed) <= 420
    assert parsed["_compacted"] is True
    assert parsed["omitted_items"] == len(values) - len(parsed["kept_items"])
    assert parsed["kept_items"] == values[: len(parsed["kept_items"])]
    assert parsed["omitted_items"] > 0


def test_heading_with_json_payload_keeps_heading_and_valid_partial_json() -> None:
    payload = [
        {"scenario": f"场景 {index}", "requirement": "完整约束。" * 30} for index in range(8)
    ]
    text = "【多场景核对】\n" + json.dumps(payload, ensure_ascii=False, indent=2)
    trimmed = _trim_section(text, 500)
    heading, body = trimmed.split("\n", 1)
    parsed = json.loads(body)

    assert heading == "【多场景核对】"
    assert len(trimmed) <= 500
    assert parsed["_compacted"] is True
    assert parsed["omitted_items"] > 0
    assert parsed["kept_items"]
    for item in parsed["kept_items"]:
        assert item in payload


def test_plain_text_trimming_never_slices_inside_a_sentence_or_word() -> None:
    unsplit = "A" * 1_000
    assert _trim_section(unsplit, 300) == ""

    text = "第一句保留。" + "中间句被省略。" * 80 + "末句保留。"
    trimmed = _trim_section(text, 380)

    assert len(trimmed) <= 380
    assert trimmed.startswith("第一句保留。")
    assert trimmed.endswith("末句保留。")
    assert "…[本段已压缩，省略中间部分]…" in trimmed
    body = trimmed.replace("…[本段已压缩，省略中间部分]…", "")
    assert body.startswith("第一句保留。")
    assert body.endswith("末句保留。")
    assert "中间句被省略。" in body


def test_direct_draft_blocks_are_core_priority() -> None:
    text = "\n\n".join(
        (
            "当前搭配：\n上装：黑色针织衫\n下装：米色长裙",
            "【研究原始证据】\n" + "证据" * 600,
            "【环境定位】\n活动：通勤\n决策：可直接推荐",
        )
    )

    result = CompactNode().compact(text, 130)

    assert len(result.text) <= 130
    assert "当前搭配：" in result.text
    assert "上装：黑色针织衫" in result.text
    assert "研究原始证据" in result.dropped_sections
    assert "【研究原始证据】" not in result.text


def test_guard_compacts_only_runtime_context_and_respects_budget() -> None:
    runtime = _runtime(
        "目标：看剧\n下一步：检索天气",
        "原始证据" * 500,
        "活动：看剧\n决策：上下文已足够",
    )
    bundle = PromptBundle(
        stable_system="S" * 50,
        capability_context="C" * 30,
        runtime_context=runtime,
        user_message="U" * 20,
    )
    budget = len(bundle.system_text) + len(bundle.user_message) + 900
    assert len(bundle.system_text) + len(bundle.model_user_message) > budget

    guard = ContextGuard(char_budget=budget)
    result = guard.check(bundle)

    assert result.status == CONTEXT_OVER_BUDGET
    assert result.passes
    assert result.bundle is not None
    assert result.reclaimed_chars > 0
    assert any("section-by-section" in warning for warning in result.warnings)

    new_bundle = result.bundle
    assert new_bundle.stable_system == bundle.stable_system
    assert new_bundle.capability_context == bundle.capability_context
    assert new_bundle.user_message == bundle.user_message
    assert new_bundle.runtime_context != runtime
    assert len(new_bundle.runtime_context) < len(runtime)
    assert "【任务计划】" in new_bundle.runtime_context
    assert "目标：看剧" in new_bundle.runtime_context
    assert "【环境定位】" in new_bundle.runtime_context
    assert "决策：上下文已足够" in new_bundle.runtime_context

    total = len(new_bundle.system_text) + len(new_bundle.model_user_message)
    assert total <= budget
    assert new_bundle.context_stats.total_chars == total
    assert new_bundle.context_stats.stable_chars == len(new_bundle.system_text)
    assert new_bundle.context_stats.dynamic_chars == len(new_bundle.model_user_message)
