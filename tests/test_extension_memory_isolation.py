"""Extension must never bypass scoped recall with stale deterministic facts."""

from types import SimpleNamespace

import pytest

from styleforge.agentic.agents.extension.graph import ExtensionState, make_extension_closing
from styleforge.agentic.agents.research.graph import ResearchState
from styleforge.agentic.agents.stylist.graph import StylistState
from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.memory_context import PreferenceRetriever
from styleforge.agentic.context.prompt_assembler import _format_extension_facts
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.task_router import TaskType
from styleforge.tools.extension_analysis import _analyze_style_or_item
from styleforge.tools.extension_validation import _sanitize_style_result


def _row(season: str, color: str) -> dict:
    return {
        "dimension": "garment", "attribute": "category", "value": "上衣",
        "polarity": "positive", "lifecycle": "long_term", "confidence": 0.9,
        "scope": {"type": "contextual", "seasons": [season], "conditions": {"color": color}},
    }


def test_style_facts_do_not_copy_the_profile_or_render_legacy_snapshots() -> None:
    task = TaskExecutionInput(user_id="user", request="秋天有哪些风格")
    profile = {"memory_profile": [_row("spring", "红色")]}
    result = _analyze_style_or_item(
        task, SimpleNamespace(task_type=TaskType.STYLE_ADVICE, extracted={}), [],
        SimpleNamespace(search=lambda *args, **kwargs: ([], [])),
        SimpleNamespace(user_context=SimpleNamespace(preferences=profile)),
    )
    assert "preference_facts" not in result.facts
    result.facts["preference_facts"] = [{"value": "旧快照"}]
    assert "旧快照" not in _format_extension_facts(result.model_dump(mode="json"))


def test_role_subgraphs_receive_the_frozen_source_without_stale_projections() -> None:
    for schema in (ResearchState, StylistState, ExtensionState):
        assert "raw_preferences" in schema.__annotations__
    harness = StyleForgeHarness.__new__(StyleForgeHarness)
    harness.environment = SimpleNamespace(skills_root=None)
    harness.runtime = SimpleNamespace(assembler=ContextAssembler(memory_retriever=PreferenceRetriever()))
    raw = [_row("spring", "红色")]
    prepared = harness._prepare_state({
        "raw_preferences": raw, "task_preferences": ["旧偏好"], "recalled_memories": ["旧偏好"],
    })
    assert "task_preferences" not in prepared and "recalled_memories" not in prepared
    raw.clear()
    assert prepared["raw_preferences"] == [_row("spring", "红色")]


@pytest.mark.parametrize(("request_text", "expected"), [("秋天怎么穿", 1), ("夏天怎么穿", 0)])
def test_closing_uses_extension_recall_once_without_legacy_facts(request_text, expected) -> None:
    class PromptCaptured(Exception):
        pass

    prompts = []

    def capture(bundle):
        prompts.append(bundle.model_user_message)
        raise PromptCaptured

    runtime = SimpleNamespace(
        assembler=ContextAssembler(memory_retriever=PreferenceRetriever()),
        guard=SimpleNamespace(check=capture),
    )
    facts = Agent1TaskOutput(
        task_type=TaskType.STYLE_ADVICE, intent_summary="风格建议",
        facts={"preference_facts": [{"value": "历史快照"}]},
    )
    state = {
        "extension_facts": facts.model_dump(mode="json"),
        "request": request_text, "task_preferences": [{"value": "过期偏好"}],
        "raw_preferences": [_row("autumn", "黄色"), _row("spring", "红色")],
    }
    with pytest.raises(PromptCaptured):
        make_extension_closing(runtime)(state)
    assert prompts[0].count("黄色") == expected
    assert prompts[0].count("同件商品") == expected
    assert all(word not in prompts[0] for word in ("红色", "历史快照", "过期偏好"))


def test_style_fallback_never_turns_scoped_or_short_lived_rows_into_daily_preferences() -> None:
    agent1 = Agent1TaskOutput(
        task_type=TaskType.STYLE_ADVICE, intent_summary="风格建议",
        facts={"preference_facts": [
            _row("autumn", "黄色"),
            {"value": "临时风格", "lifecycle": "short_term"},
            {"value": "简约", "lifecycle": "long_term", "scope": {"type": "global"}},
        ]},
    )
    result = _sanitize_style_result(agent1, {"status": "completed"})
    assert "简约" in result["summary"]
    assert "上衣" not in result["summary"] and "临时风格" not in result["summary"]
