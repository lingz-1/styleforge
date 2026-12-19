"""Unit tests for LLM-backed rolling context compaction.

The fallback CompactNode tests live in test_agentic_context_compaction.py;
these tests pin the primary model-based path: compact only when over budget,
keep authoritative blocks verbatim, summarize older material, preserve a
recent verbatim window, roll the summary forward, isolate roles, and fall back
to the deterministic guard when the model or its output is unusable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from styleforge.agentic.context.guard import ContextGuard
from styleforge.agentic.context.prompt_assembler import PromptBundle
from styleforge.agentic.context.rolling_compaction import (
    CONTEXT_COMPACTOR_AGENT,
    SUMMARY_HEADING,
    RollingContextCompactor,
    _parse_summary_payload,
)
from styleforge.agentic.context.compaction import _Section, _TIER_FACTS
from styleforge.agentic.runtime.agent_runtime import AgentRuntime
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry

from tests.llm.fake_llm import FakeLlm


_INSTRUCTIONS = Path(__file__).resolve().parent.parent / "apps/api/styleforge/agentic/instructions"
_BUDGET = 3_600


def _runtime_context() -> str:
    return "\n\n".join(
        (
            "【不可变任务契约】\n" + "必须保留契约" * 20,
            "【任务计划】\n" + "计划步骤" * 20,
            "【研究原始证据】\n" + "旧证据甲" * 600,
            "【对话上下文】\n" + "旧对话乙" * 600,
            "【环境定位】\n" + "最新环境事实" * 40,
        )
    )


def _bundle(runtime: str | None = None) -> PromptBundle:
    return PromptBundle(
        stable_system="S" * 60,
        runtime_context=runtime if runtime is not None else _runtime_context(),
        user_message="U" * 20,
        stable_prefix_fingerprint="fp-test",
    )


def _state(run_id: str = "run-1", batch: str = "batch-a") -> dict[str, Any]:
    return {"run_id": run_id, "batch_instruction": batch}


def _payload(summary: str, *, fact: str = "活动是看剧") -> dict[str, Any]:
    return {
        "summary": summary,
        "facts": [fact, "已完成第一阶段检索"],
        "ids_and_values": ["run-1", "预算 600 元"],
        "open_issues": ["天气待核实"],
    }


def test_rolling_compaction_is_a_noop_within_budget() -> None:
    compactor = RollingContextCompactor()
    llm = FakeLlm([])
    bundle = _bundle("【任务计划】\n短计划")

    outcome = compactor.compact_if_needed(
        bundle,
        agent="stylist",
        state=_state(),
        llm=llm,
        runtime_budget=10_000,
    )

    assert not outcome.attempted
    assert not outcome.used_llm
    assert outcome.bundle is bundle
    assert llm.calls == []
    assert outcome.before_chars == outcome.after_chars == len(bundle.runtime_context)


def test_llm_compaction_keeps_core_and_recent_verbatim_and_summarizes_old() -> None:
    compactor = RollingContextCompactor()
    llm = FakeLlm([_payload("PHASE1_SUMMARY", fact="活动是看剧")])
    bundle = _bundle()
    guard = ContextGuard(char_budget=_BUDGET)
    budget = guard.runtime_budget(bundle)
    assert len(bundle.runtime_context) > budget

    outcome = compactor.compact_if_needed(
        bundle,
        agent="stylist",
        state=_state(),
        llm=llm,
        runtime_budget=budget,
    )

    assert outcome.attempted and outcome.used_llm
    assert outcome.summary_calls == 1
    assert outcome.revision == 1
    assert outcome.fallback_reason == ""
    assert outcome.summarized_sections == ("研究原始证据", "对话上下文")
    assert outcome.kept_recent_sections == ("环境定位",)
    assert len(outcome.bundle.runtime_context) <= budget

    new_runtime = outcome.bundle.runtime_context
    # Authoritative blocks and the most recent block survive verbatim.
    assert "【不可变任务契约】\n" + "必须保留契约" * 20 in new_runtime
    assert "【任务计划】\n" + "计划步骤" * 20 in new_runtime
    assert "【环境定位】\n" + "最新环境事实" * 40 in new_runtime
    # Older blocks are represented by the model summary, not copied wholesale.
    assert SUMMARY_HEADING in new_runtime
    assert "PHASE1_SUMMARY" in new_runtime
    assert "活动是看剧" in new_runtime
    assert "预算 600 元" in new_runtime
    assert "天气待核实" in new_runtime
    assert "旧证据甲" * 600 not in new_runtime
    assert "旧对话乙" * 600 not in new_runtime
    assert "本段已压缩，省略中间部分" not in new_runtime

    # Only the dynamic C layer was rewritten; stable prefix / current user
    # message remain byte-identical and security wrapping was refreshed.
    assert outcome.bundle.stable_system == bundle.stable_system
    assert outcome.bundle.user_message == bundle.user_message
    assert outcome.bundle.model_user_message != bundle.model_user_message
    assert outcome.bundle.security_report is not None

    assert len(llm.calls) == 1
    sent = llm.calls[0]
    assert "上下文压缩器" in sent["system"]
    assert "<context_material>" in sent["user"]
    assert "旧证据甲" in sent["user"]
    assert "最新环境事实" not in sent["user"]
    assert sent["json_schema"]["required"] == [
        "summary",
        "facts",
        "ids_and_values",
        "open_issues",
    ]


def test_rolling_summary_is_reused_and_replaced_on_the_next_compaction() -> None:
    compactor = RollingContextCompactor()
    llm = FakeLlm(
        [
            _payload("FIRST_ROLLING_MARKER"),
            _payload("SECOND_ROLLING_MARKER"),
        ]
    )
    guard = ContextGuard(char_budget=_BUDGET)
    bundle = _bundle()
    state = _state()

    first = compactor.compact_if_needed(
        bundle,
        agent="stylist",
        state=state,
        llm=llm,
        runtime_budget=guard.runtime_budget(bundle),
    )
    assert first.used_llm and first.revision == 1
    assert "FIRST_ROLLING_MARKER" in first.bundle.runtime_context

    extended_runtime = (
        first.bundle.runtime_context + "\n\n【研究原始证据】\n" + "第二轮新证据" * 500
    )
    extended_bundle = first.bundle.model_copy(
        update={"runtime_context": extended_runtime, "secured_user_message": ""}
    )
    budget = guard.runtime_budget(extended_bundle)
    assert len(extended_runtime) > budget

    second = compactor.compact_if_needed(
        extended_bundle,
        agent="stylist",
        state=state,
        llm=llm,
        runtime_budget=budget,
    )

    assert second.used_llm and second.revision == 2
    assert second.summary_calls == 1
    assert len(second.bundle.runtime_context) <= budget
    assert "SECOND_ROLLING_MARKER" in second.bundle.runtime_context
    assert "第 2 版" in second.bundle.runtime_context
    # The old rolling summary is replaced, not appended as another block.
    assert "FIRST_ROLLING_MARKER" not in second.bundle.runtime_context

    # The prior summary is supplied exactly once as previous_summary material,
    # not duplicated as an old context block.
    assert len(llm.calls) == 2
    second_user = llm.calls[1]["user"]
    assert second_user.count("FIRST_ROLLING_MARKER") == 1
    assert "<previous_summary>" in second_user
    assert "第二轮新证据" in second_user or "第二轮新证据" in second.bundle.runtime_context


def test_rolling_summary_cache_is_isolated_by_agent() -> None:
    compactor = RollingContextCompactor()
    stylist_llm = FakeLlm([_payload("ONLY_STYLIST_SUMMARY")])
    research_llm = FakeLlm([_payload("ONLY_RESEARCH_SUMMARY")])
    guard = ContextGuard(char_budget=_BUDGET)
    state = _state()

    stylist_bundle = _bundle()
    stylist_outcome = compactor.compact_if_needed(
        stylist_bundle,
        agent="stylist",
        state=state,
        llm=stylist_llm,
        runtime_budget=guard.runtime_budget(stylist_bundle),
    )
    research_bundle = _bundle()
    research_outcome = compactor.compact_if_needed(
        research_bundle,
        agent="research",
        state=state,
        llm=research_llm,
        runtime_budget=guard.runtime_budget(research_bundle),
    )

    assert stylist_outcome.used_llm
    assert research_outcome.used_llm
    assert research_outcome.revision == 1
    assert "ONLY_STYLIST_SUMMARY" not in research_llm.calls[0]["user"]
    assert "ONLY_STYLIST_SUMMARY" not in research_outcome.bundle.runtime_context
    assert "ONLY_RESEARCH_SUMMARY" in research_outcome.bundle.runtime_context


def test_invalid_summary_falls_back_to_deterministic_guard() -> None:
    compactor = RollingContextCompactor()
    llm = FakeLlm([{"summary": "   "}])
    bundle = _bundle()
    guard = ContextGuard(char_budget=_BUDGET)

    outcome = compactor.compact_if_needed(
        bundle,
        agent="stylist",
        state=_state(),
        llm=llm,
        runtime_budget=guard.runtime_budget(bundle),
    )

    assert outcome.attempted and not outcome.used_llm
    assert outcome.fallback_reason == "invalid_summary_payload"
    assert outcome.summary_calls == 1
    assert outcome.bundle is bundle

    guarded = guard.check(bundle)
    assert guarded.bundle is not None
    assert guarded.passes
    assert "【上下文压缩说明】" in guarded.bundle.runtime_context
    assert "【不可变任务契约】" in guarded.bundle.runtime_context


def test_summary_payload_requires_the_full_structured_contract() -> None:
    assert _parse_summary_payload({"summary": "ok"}, revision=1, covered_sections=1) is None
    for key in ("summary", "facts", "ids_and_values", "open_issues"):
        payload = _payload("ok")
        if key == "summary":
            payload[key] = None
        else:
            payload[key] = "not-a-list"
        assert _parse_summary_payload(payload, revision=1, covered_sections=1) is None
    payload = _payload("ok")
    payload["facts"] = ["完整事实", 42]
    assert _parse_summary_payload(payload, revision=1, covered_sections=1) is None


def test_summary_and_fact_limits_keep_complete_sentences_only() -> None:
    payload = _payload(
        "有效摘要。" + "过长细节。" * 500,
        fact="有效事实。" + "重复细节。" * 100,
    )
    parsed = _parse_summary_payload(payload, revision=1, covered_sections=1)

    assert parsed is not None
    assert len(parsed.summary) <= 2_000
    assert parsed.summary.startswith("有效摘要。")
    assert parsed.summary.endswith("。")
    assert payload["summary"].startswith(parsed.summary)
    assert parsed.facts[0].startswith("有效事实。")
    assert parsed.facts[0].endswith("。")
    assert payload["facts"][0].startswith(parsed.facts[0])
    assert len(parsed.facts[0]) <= 160

    no_sentence_boundary = _payload("没有句末标点的长摘要" * 300)
    assert _parse_summary_payload(no_sentence_boundary, revision=1, covered_sections=1) is None


def test_recent_section_is_whole_or_summarized_never_partially_kept() -> None:
    compactor = RollingContextCompactor()
    older = _Section("较早完整证据。", "研究原始证据", _TIER_FACTS)
    newest = _Section("最" * 400, "对话上下文", _TIER_FACTS)
    recent, old = compactor._split_recent([older, newest], 120)

    assert recent == []
    assert old == [older, newest]


def test_summary_llm_error_falls_back_without_breaking_the_call() -> None:
    compactor = RollingContextCompactor()
    llm = FakeLlm([RuntimeError("provider exploded")])
    bundle = _bundle()
    guard = ContextGuard(char_budget=_BUDGET)

    outcome = compactor.compact_if_needed(
        bundle,
        agent="stylist",
        state=_state(),
        llm=llm,
        runtime_budget=guard.runtime_budget(bundle),
    )

    assert outcome.attempted and not outcome.used_llm
    assert outcome.fallback_reason == "summary_llm_error:RuntimeError"
    assert outcome.bundle is bundle
    assert outcome.summary_calls == 0


def test_no_model_call_permission_falls_back_without_calling_llm() -> None:
    compactor = RollingContextCompactor()
    llm = FakeLlm([])
    bundle = _bundle()
    guard = ContextGuard(char_budget=_BUDGET)

    outcome = compactor.compact_if_needed(
        bundle,
        agent="stylist",
        state=_state(),
        llm=llm,
        runtime_budget=guard.runtime_budget(bundle),
        allow_model_call=False,
    )

    assert outcome.attempted and not outcome.used_llm
    assert outcome.fallback_reason == "model_budget_unavailable"
    assert outcome.bundle is bundle
    assert llm.calls == []


def test_agent_runtime_attributes_summary_call_to_context_compactor() -> None:
    llm = FakeLlm([_payload("RUNTIME_SUMMARY_MARKER")])
    runtime = AgentRuntime(
        llm=llm,
        registry=CapabilityRegistry(),
        instructions_root=_INSTRUCTIONS,
    )
    bundle = _bundle()
    guard = ContextGuard(char_budget=_BUDGET)

    compacted = runtime._maybe_compact_context("stylist", _state(run_id="run-int"), bundle, guard)

    assert "RUNTIME_SUMMARY_MARKER" in compacted.runtime_context
    assert runtime.model_calls == 1
    assert runtime.compaction_usage == {
        "attempts": 1,
        "used_llm": 1,
        "fallbacks": 0,
        "summary_calls": 1,
    }
    usage = runtime.llm_usage
    assert usage["logical_calls"] == 1
    assert usage["by_agent"] == {CONTEXT_COMPACTOR_AGENT: 1}
    assert usage["by_method"] == {"chat_json": 1}
