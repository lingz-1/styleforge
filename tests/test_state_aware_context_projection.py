from copy import deepcopy
import json
from types import SimpleNamespace

from styleforge.agentic.context.assembler import ContextAssembler, PromptContext
from styleforge.agentic.context.state_projection import (
    GET_OBSERVATION_TOOL,
    GetObservationInput,
    InMemoryObservationArchive,
    StateContextProjector,
    project_state,
)
from styleforge.agentic.environment import Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.runtime.tool_runtime import STATUS_ERROR, ToolContext
from styleforge.core.config import Settings
from styleforge.models.agentic_contract import EnvironmentFacts
from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


def _state(**overrides):
    state = {
        "run_id": "run-srcc-1",
        "task_type": "outfit_recommend",
        "goal": "通勤搭配，保留黑色外套",
        "requirements": ["保留黑色外套", "鞋履必须舒适"],
        "current_outfit_id": "look-1",
        "current_item_ids": ["item-coat", "item-shoe"],
        "confirmed_anchor_id": "item-coat",
        "working_draft": {
            "outfit": {"outfit_id": "look-1", "item_ids": ["item-coat", "item-shoe"]}
        },
    }
    state.update(overrides)
    return state


def _observation(tool, text, **extra):
    return {"tool": tool, "observation": text, **extra}


def test_projection_masks_old_observations_deterministically_without_state_mutation():
    state = _state()
    original_state = deepcopy(state)
    observations = [
        _observation("search_wardrobe", "旧查询：item-coat 的完整候选列表 " + "甲" * 200),
        _observation("search_web", "旧外部结果 " + "乙" * 200),
        _observation("search_knowledge", "稍后的知识库结果 " + "丙" * 40),
        _observation("search_weather", "稍后的天气结果 " + "丁" * 40),
        _observation("search_knowledge", "最新知识库结果：通勤剪裁"),
    ]
    original_observations = deepcopy(observations)
    context = PromptContext(
        user_request="请给通勤搭配",
        tool_observations=deepcopy(observations),
    )

    projected = StateContextProjector().project("stylist", state, context)

    assert state == original_state
    assert observations == original_observations
    assert len(projected.tool_observations) == 5
    assert projected.state_aware_observations is True
    first = projected.tool_observations[0]
    assert first["observation_ref"].startswith("obs_")
    assert "完整候选列表" not in first["observation"]
    assert first["archived_chars"] > 200
    assert first["referenced_active_ids"] == ["item-coat"]
    assert "旧外部结果" not in projected.tool_observations[1]["observation"]
    assert projected.tool_observations[2]["observation"].startswith("稍后的知识库结果")
    assert projected.tool_observations[3]["observation"].startswith("稍后的天气结果")
    assert projected.tool_observations[4]["observation"].startswith("最新知识库结果")

    brief = projected.state_projection_summary
    assert "保留黑色外套" in brief
    assert "item-coat" in brief
    assert "look-1" in brief

    again = StateContextProjector().project(
        "stylist", state, PromptContext(tool_observations=deepcopy(observations))
    )
    assert [item["observation_ref"] for item in projected.tool_observations] == [
        item["observation_ref"] for item in again.tool_observations
    ]


def test_batched_tool_results_keep_a_usable_recent_window():
    """A model may execute parallel tools before seeing their results.

    Keeping only the last result hid the other retrievals from that same batch
    and made the model repeat them in the real-model SRCC experiment.
    """
    state = _state(working_draft=None, current_item_ids=[], current_outfit_id="")
    observations = [
        _observation("search_web", f"结果{i}") for i in range(6)
    ]
    projector = StateContextProjector()
    projected = projector.project(
        "research", state, PromptContext(tool_observations=deepcopy(observations))
    )
    rows = projected.tool_observations
    assert [row["observation"] for row in rows[-3:]] == ["结果3", "结果4", "结果5"]
    assert all("已归档" in row["observation"] for row in rows[:3])
    assert projector.usage()["kept_raw_latest"] == 3
    assert projector.usage()["masked_observations"] == 3


def test_active_unmaterialized_dependency_and_unresolved_failure_remain_raw():
    state = _state(
        working_draft=None,
        current_item_ids=[],
        current_outfit_id="",
        confirmed_anchor_id="anchor-9",
        pending_field="anchor_description_conflict",
        pending_question="请确认是否保留 anchor-9",
    )
    anchor_text = "锚点 anchor-9：黑色羊毛外套，适合正式通勤"
    failed_text = "搜索失败：search_web 暂时不可用，不能当作已证实事实"
    observations = [
        _observation("search_wardrobe", anchor_text),
        _observation(
            "search_web",
            failed_text,
            error_code="TOOL_UNAVAILABLE",
            retryable=True,
        ),
        _observation("search_knowledge", "最新结果"),
    ]
    context = PromptContext(tool_observations=deepcopy(observations))

    projected = StateContextProjector().project("stylist", state, context)
    rows = projected.tool_observations

    assert rows[0]["observation"] == anchor_text
    assert rows[1]["observation"] == failed_text
    assert rows[2]["observation"] == "最新结果"
    assert "anchor-9" in projected.state_projection_summary
    assert "pending_question" in projected.state_projection_summary
    assert "anchor-9" in project_state(state)["active_entity_ids"]


def test_old_failure_masked_after_later_same_tool_success():
    state = _state(working_draft=None, current_item_ids=[], current_outfit_id="")
    observations = [
        _observation("search_web", "旧的失败详情", error_code="TOOL_UNAVAILABLE"),
        _observation("search_web", "后来已成功获得的活动日期和地点"),
        _observation("search_knowledge", "后续的知识库结果"),
        _observation("search_wardrobe", "后续的衣橱结果"),
    ]
    context = PromptContext(tool_observations=deepcopy(observations))
    projected = StateContextProjector().project("research", state, context)
    assert projected.tool_observations[0]["status"] == "error"
    assert "旧的失败详情" not in projected.tool_observations[0]["observation"]
    assert projected.tool_observations[1]["observation"] == "后来已成功获得的活动日期和地点"
    assert projected.tool_observations[2]["observation"] == "后续的知识库结果"
    assert projected.tool_observations[3]["observation"] == "后续的衣橱结果"


def test_recovery_is_exact_field_selective_paginated_and_owner_scoped():
    state = _state()
    payload = {"forecast": "晴，适合轻薄外套", "secret_note": "不应在字段选择中返回"}
    raw_json = json.dumps(payload, ensure_ascii=False)
    context = PromptContext(
        tool_observations=[_observation("get_weather", raw_json)]
    )
    projector = StateContextProjector()
    projected = projector.project("stylist", state, context)
    ref = projected.tool_observations[0]["observation_ref"]

    exact, found = projector.read_observation(
        ref, run_id="run-srcc-1", agent="stylist"
    )
    assert found and exact == raw_json
    selected, found = projector.read_observation(
        ref, run_id="run-srcc-1", agent="stylist", fields=["forecast"]
    )
    assert found and json.loads(selected) == {"forecast": payload["forecast"]}
    assert not projector.read_observation(ref, run_id="other-run", agent="stylist")[1]
    assert not projector.read_observation(ref, run_id="run-srcc-1", agent="research")[1]
    assert not projector.read_observation("not-an-id", run_id="run-srcc-1", agent="stylist")[1]

    result = projector.recover_tool(
        GetObservationInput(observation_id=ref, fields=["forecast"]),
        ToolContext(state, agent="stylist"),
    )
    assert result.status == "ok"
    assert json.loads(result.observation) == {"forecast": payload["forecast"]}
    assert projector.usage()["recovered_calls"] == 1
    assert projector.usage()["recovered_refs"] == {ref: 1}

    denied = projector.recover_tool(
        GetObservationInput(observation_id=ref),
        ToolContext(state, agent="research"),
    )
    assert denied.status == STATUS_ERROR
    assert "不属于当前会话/Agent" in denied.observation

    # Plain text has no top-level fields. Use offset/limit to page the original.
    plain = "0123456789" * 100
    plain_ctx = PromptContext(
        tool_observations=[_observation("search_web", plain)]
    )
    plain_ref = projector.project("research", state, plain_ctx).tool_observations[0][
        "observation_ref"
    ]
    first, found = projector.read_observation(
        plain_ref, run_id="run-srcc-1", agent="research", limit=25
    )
    assert found and "next_offset=25" in first and plain[:25] in first
    second, found = projector.read_observation(
        plain_ref, run_id="run-srcc-1", agent="research", offset=25, limit=25
    )
    assert found and plain[25:50] in second
    bad_fields, found = projector.read_observation(
        plain_ref, run_id="run-srcc-1", agent="research", fields=["forecast"]
    )
    assert not found and "仅支持 JSON 对象" in bad_fields


def test_evicted_archive_record_is_reported_unavailable():
    archive = InMemoryObservationArchive(max_records=1)
    projector = StateContextProjector(archive=archive)
    state = _state()
    first_ctx = PromptContext(tool_observations=[_observation("search_web", "第一份观察")])
    first_ref = projector.project("research", state, first_ctx).tool_observations[0][
        "observation_ref"
    ]
    second_ctx = PromptContext(tool_observations=[_observation("search_web", "第二份观察")])
    second_ref = projector.project("research", state, second_ctx).tool_observations[0][
        "observation_ref"
    ]
    assert not projector.read_observation(
        first_ref, run_id="run-srcc-1", agent="research"
    )[1]
    assert projector.read_observation(
        second_ref, run_id="run-srcc-1", agent="research"
    )[1]


def test_large_authoritative_state_still_produces_bounded_valid_json():
    state = _state(
        task_type="x" * 500,
        goal="目标" * 500,
        requirements=["要求" * 500 for _ in range(80)],
        semantic_item_constraints=[
            {"item_id": f"item-{index}", "note": "说明" * 1000}
            for index in range(60)
        ],
        current_item_ids=[f"item-{index}-" + "i" * 300 for index in range(80)],
        candidates=[
            {"outfit_id": f"look-{index}", "item_ids": ["i" * 300]}
            for index in range(80)
        ],
    )
    ctx = PromptContext(tool_observations=[_observation("search_web", "最新结果")])
    projected = StateContextProjector().project("stylist", state, ctx)
    summary = json.loads(projected.state_projection_summary)
    assert len(projected.state_projection_summary) <= 6000
    assert "task_type" in summary and "goal" in summary


def _environment():
    return Environment(
        None,
        [
            make_item("coat", "outerwear", "黑色通勤外套", "black"),
            make_item("shoe", "shoes", "舒适白色鞋", "white"),
        ],
        EnvironmentFacts(),
    )


def test_harness_projection_is_opt_in_and_recovery_runs_without_a_model_call():
    default_harness = StyleForgeHarness(llm=FakeLlm([]), environment=_environment())
    assert not default_harness.registry.contains(GET_OBSERVATION_TOOL)
    assert default_harness.runtime.state_projection_usage == {"enabled": False}
    default_bundle = default_harness.runtime.assemble_bundle("stylist", _state(
        tool_observations=[_observation("search_web", f"旧结果{i}") for i in range(4)]
    ))
    assert "【最近工具观察】" in default_bundle.user_message
    assert "【工具观察（旧记录已归档" not in default_bundle.user_message
    assert "旧结果0" not in default_bundle.user_message

    llm = FakeLlm([])
    harness = StyleForgeHarness(
        llm=llm, environment=_environment(), state_aware_context=True
    )
    assert harness.registry.contains(GET_OBSERVATION_TOOL)
    names = {tool.name for tool in harness.registry.runtime_available("stylist", frozenset())}
    assert GET_OBSERVATION_TOOL in names
    assert GET_OBSERVATION_TOOL not in {
        tool.name for tool in harness.registry.runtime_available("critic", frozenset())
    }

    old = "旧衣橱结果 item-coat 原文 " + "丙" * 120
    state = _state(tool_observations=[
        _observation("search_wardrobe", old),
        _observation("search_knowledge", "中间的普通结果一"),
        _observation("search_knowledge", "中间的普通结果二"),
        _observation("search_web", "搜索失败不过最新观察仍原样保留", error_code="TOOL_UNAVAILABLE"),
    ])
    bundle = harness.runtime.assemble_bundle("stylist", state)
    message = bundle.model_user_message
    assert "【当前权威任务状态（系统确定性投影，不是模型摘要）】" in message
    assert "【工具观察（旧记录已归档，可按 observation_ref 取回）】" in message
    assert "旧衣橱结果 item-coat 原文" not in message
    assert "get_observation(observation_id=该 observation_ref)" in message
    assert "搜索失败不过最新观察仍原样保留" in message

    ctx = ContextAssembler().assemble("stylist", state)
    projected = harness.runtime.state_projector.project("stylist", state, ctx)
    ref = projected.tool_observations[0]["observation_ref"]
    result = harness.runtime.execute_tool(
        GET_OBSERVATION_TOOL, {"observation_id": ref}, state=state, agent="stylist"
    )
    assert result.status == "ok"
    assert result.observation == old
    assert harness.runtime.state_projection_usage["recovered_calls"] == 1
    assert llm.call_count == 0

    denied = harness.runtime.execute_tool(
        GET_OBSERVATION_TOOL, {"observation_id": ref}, state=state, agent="research"
    )
    assert denied.status == STATUS_ERROR
    assert "不属于当前会话/Agent" in denied.observation


def test_state_projection_bypasses_the_rolling_summary_model_even_when_over_budget():
    class _BombCompactor:
        max_summary_calls = 1

        def compact_if_needed(self, *args, **kwargs):
            raise AssertionError("state-aware projection must not invoke rolling summary")

    harness = StyleForgeHarness(
        llm=FakeLlm([]), environment=_environment(), state_aware_context=True
    )
    runtime = harness.runtime
    runtime.context_compactor = _BombCompactor()
    huge = "x" * 100_000
    bundle = SimpleNamespace(
        system_text="stable-prefix",
        user_message="current-user-request",
        runtime_context=huge,
        model_user_message="stable-prefix" + huge + "current-user-request",
    )
    result = runtime._maybe_compact_context(
        "stylist", _state(), bundle, runtime.guard
    )
    assert result is bundle
    assert runtime.context_compaction_attempts == 0
    assert runtime.context_compaction_summary_calls == 0
    assert runtime.context_compaction_used_llm == 0


def test_settings_expose_explicit_opt_in_flag(monkeypatch):
    monkeypatch.delenv("STYLEFORGE_STATE_AWARE_CONTEXT", raising=False)
    assert Settings.from_env().state_aware_context is False
    monkeypatch.setenv("STYLEFORGE_STATE_AWARE_CONTEXT", "true")
    assert Settings.from_env().state_aware_context is True
