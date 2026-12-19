from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib
import sys
from types import SimpleNamespace

from styleforge.agentic.context.assembler import PromptContext
from styleforge.agentic.context.guard import ContextGuard
from styleforge.agentic.context.prompt_assembler import PromptBundle
from styleforge.agentic.context.rolling_compaction import RollingContextCompactor
from styleforge.agentic.context.state_projection import (
    GET_OBSERVATION_TOOL,
    GET_OUTFIT_VERSION_TOOL,
    SEARCH_SESSION_HISTORY_TOOL,
    GetOutfitVersionInput,
    GetObservationInput,
    InMemoryObservationArchive,
    InMemoryOutfitHistory,
    ObservationRecord,
    OutfitVersionRecord,
    SearchSessionHistoryInput,
    StateContextProjector,
)
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.runtime.tool_runtime import STATUS_ERROR, ToolContext
from styleforge.agentic.environment import Environment
from styleforge.models.task import TaskExecutionInput
from styleforge.models.agentic_contract import EnvironmentFacts
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.chat_repository import create_chat_session
from styleforge.repositories.srcc_repository import PostgresSRCCStore
from styleforge.services.chat_service import delivered_outfits_from_payload
from tests.llm.fake_llm import FakeLlm


def _identity_state(*, run_id: str = "run-a", user_id: str = "u1", session_id: str = "s1"):
    return {
        "run_id": run_id,
        "user_id": user_id,
        "session_id": session_id,
        "task_type": "outfit_recommend",
        "goal": "通勤搭配",
    }


def _record(
    observation_id: str,
    *,
    run_id: str,
    agent: str = "stylist",
    text: str,
    user_id: str = "u1",
    session_id: str = "s1",
):
    return ObservationRecord(
        observation_id=observation_id,
        run_id=run_id,
        agent=agent,
        tool="search_wardrobe",
        observation=text,
        status="ok",
        user_id=user_id,
        session_id=session_id,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def _environment() -> Environment:
    return Environment(None, [], EnvironmentFacts())


def test_outfit_history_and_session_scoped_tools_work_without_model_calls():
    archive = InMemoryObservationArchive()
    history = InMemoryOutfitHistory()
    first = history.append(
        OutfitVersionRecord(
            user_id="u1",
            session_id="s1",
            outfit_id="look-1",
            version=0,
            snapshot={"items": ["coat"], "reason": "初版"},
            content_hash="h1",
            source_run_id="run-old",
            task_type="outfit_recommend",
            request="通勤",
        )
    )
    second = history.append(
        OutfitVersionRecord(
            user_id="u1",
            session_id="s1",
            outfit_id="look-1",
            version=0,
            snapshot={"items": ["coat", "flat"], "reason": "修改版"},
            content_hash="h2",
            source_run_id="run-new",
            task_type="outfit_modify",
            request="改舒适些",
        )
    )
    same = history.append(
        OutfitVersionRecord(
            user_id="u1",
            session_id="s1",
            outfit_id="look-1",
            version=0,
            snapshot={"items": ["coat", "flat"], "reason": "修改版"},
            content_hash="h2",
        )
    )
    assert (first.version, second.version, same.version) == (1, 2, 2)
    assert history.get_outfit_version(
        user_id="u1", session_id="s1", outfit_id="look-1", version=1
    ).snapshot["items"] == ["coat"]
    assert history.get_outfit_version(
        user_id="u2", session_id="s1", outfit_id="look-1"
    ) is None

    archive.put(_record("obs_0000000000000001", run_id="run-old", text="历史事实：大衣在玄关"))
    archive.put(_record("obs_0000000000000002", run_id="run-other", agent="research", text="别 Agent 的背景研究"))
    archive.put(
        _record(
            "obs_0000000000000003", run_id="run-other", agent="stylist",
            text="别的会话秘密", user_id="u2",
        )
    )
    # The same user/session is visible across runs, but only within the same agent.
    projector = StateContextProjector(archive=archive, outfit_history=history)
    context = ToolContext(_identity_state(run_id="run-new"), agent="stylist")

    version = projector.recover_outfit_version(GetOutfitVersionInput(outfit_id="look-1"), context)
    assert version.status == "ok"
    assert "修改版" in version.observation and "历史交付快照" in version.observation
    old = projector.recover_outfit_version(
        GetOutfitVersionInput(outfit_id="look-1", version=1), context
    )
    assert old.status == "ok" and '"version":1' in old.observation
    hidden = projector.recover_outfit_version(
        GetOutfitVersionInput(outfit_id="look-1"),
        ToolContext(_identity_state(run_id="run-new", user_id="u2"), agent="stylist"),
    )
    assert hidden.status == STATUS_ERROR

    found = projector.search_history(
        SearchSessionHistoryInput(query="玄关"), context
    )
    assert found.status == "ok"
    assert "obs_0000000000000001" in found.observation
    assert "别的会话秘密" not in found.observation
    assert "别 Agent 的背景研究" not in found.observation
    assert projector.search_history(
        SearchSessionHistoryInput(query="不存在xyz"), context
    ).observation.startswith("未找到")

    no_identity = ToolContext(_identity_state(run_id="run-new", user_id=""), agent="stylist")
    assert projector.search_history(
        SearchSessionHistoryInput(query="别的会话秘密"), no_identity
    ).observation.startswith("未找到")
    assert projector.usage()["outfit_version_reads"] == 2
    assert projector.usage()["history_searches"] == 3


def test_archive_ownership_does_not_trust_a_shared_run_id():
    archive = InMemoryObservationArchive()
    archive.put(_record("obs_00000000000000d1", run_id="same-run", text="u1 私密事实"))
    archive.put(
        _record(
            "obs_00000000000000d2",
            run_id="same-run",
            text="u2 私密事实",
            user_id="u2",
            session_id="s2",
        )
    )
    projector = StateContextProjector(archive=archive)
    # Identity-bound records require both identity fields even when run_id is
    # identical; anonymous request-local records still work in their own run.
    assert projector.read_observation(
        "obs_00000000000000d1", run_id="same-run", agent="stylist",
        user_id="u2", session_id="s2",
    )[1] is False
    assert projector.read_observation(
        "obs_00000000000000d2", run_id="same-run", agent="stylist",
        user_id="u1", session_id="s1",
    )[1] is False
    assert projector.read_observation(
        "obs_00000000000000d2", run_id="same-run", agent="stylist",
        user_id="u2", session_id="s2",
    )[1] is True
    archive.put(
        _record(
            "obs_00000000000000d3", run_id="local-run", text="匿名本轮事实",
            user_id="", session_id="",
        )
    )
    assert projector.read_observation(
        "obs_00000000000000d3", run_id="local-run", agent="stylist",
    )[1] is True
    assert projector.read_observation(
        "obs_00000000000000d3", run_id="other-run", agent="stylist",
    )[1] is False
    state = _identity_state(run_id="same-run")
    state.update({"user_id": "u2", "session_id": "s2"})
    found = projector.search_history(
        SearchSessionHistoryInput(query="私密事实"), ToolContext(state, agent="stylist")
    )
    assert found.status == "ok" and "u2 私密事实" in found.observation
    assert "u1 私密事实" not in found.observation
    ref = projector._ref("same-run", "u1", "s1", "stylist", "tool", "same text")
    assert ref != projector._ref("same-run", "u2", "s2", "stylist", "tool", "same text")


def test_harness_registers_all_three_history_tools_only_when_opted_in():
    default = StyleForgeHarness(llm=FakeLlm([]), environment=_environment())
    names = {tool.name for tool in default.registry.runtime_available("stylist", frozenset())}
    assert not {GET_OBSERVATION_TOOL, GET_OUTFIT_VERSION_TOOL, SEARCH_SESSION_HISTORY_TOOL} & names

    history = InMemoryOutfitHistory()
    history.append(
        OutfitVersionRecord(
            user_id="u1", session_id="s1", outfit_id="look-1", version=0,
            snapshot={"items": ["coat"]}, content_hash="h1",
        )
    )
    harness = StyleForgeHarness(
        llm=FakeLlm([]),
        environment=_environment(),
        state_aware_context=True,
        outfit_history=history,
    )
    names = {tool.name for tool in harness.registry.runtime_available("stylist", frozenset())}
    assert {GET_OBSERVATION_TOOL, GET_OUTFIT_VERSION_TOOL, SEARCH_SESSION_HISTORY_TOOL} <= names
    result = harness.runtime.execute_tool(
        GET_OUTFIT_VERSION_TOOL,
        {"outfit_id": "look-1"},
        state=_identity_state(),
        agent="stylist",
    )
    assert result.status == "ok" and '"items":["coat"]' in result.observation
    assert harness.runtime.state_projection_usage["outfit_version_reads"] == 1


def _bundle(old_repeat: int) -> PromptBundle:
    runtime = "\n\n".join(
        (
            "【不可变任务契约】\n必须保留用户约束",
            "【研究证据】\n" + "旧证据甲" * old_repeat,
            "【环境定位】\n最新环境事实",
        )
    )
    return PromptBundle(
        stable_system="S" * 60,
        runtime_context=runtime,
        user_message="U" * 20,
        stable_prefix_fingerprint="fp",
    )


def test_summary_benefit_is_positive_only_for_meaningful_net_savings():
    compactor = RollingContextCompactor()
    small = _bundle(300)
    worth, net, reason = compactor.assess_summary_benefit(
        small,
        agent="stylist",
        state={"run_id": "run-1"},
        runtime_budget=len(small.runtime_context) - 20,
    )
    assert not worth and net < 0 and reason == "low_estimated_net_benefit"

    large = _bundle(2000)
    worth, net, reason = compactor.assess_summary_benefit(
        large,
        agent="stylist",
        state={"run_id": "run-1"},
        runtime_budget=3500,
    )
    assert worth and net >= 512 and reason == "positive_estimated_net_benefit"
    assert compactor.assess_summary_benefit(
        large, agent="stylist", state={"run_id": "run-1"}, runtime_budget=100_000
    )[2] == "within_budget"
    assert compactor._summaries == {}


def test_runtime_calls_rolling_summary_only_after_positive_estimate():
    class _Compactor:
        max_summary_calls = 1

        def __init__(self, worth_it: bool):
            self.worth_it = worth_it
            self.assessed = 0
            self.compacted = 0

        def assess_summary_benefit(self, *args, **kwargs):
            self.assessed += 1
            return self.worth_it, 2000 if self.worth_it else -10, "estimate"

        def compact_if_needed(self, bundle, **kwargs):
            self.compacted += 1
            after = bundle.model_copy(update={"runtime_context": "【研究证据】\n短摘要"})
            return SimpleNamespace(
                bundle=after,
                used_llm=True,
                summary_calls=1,
                fallback_reason="",
                summarized_sections=("研究证据",),
                kept_recent_sections=(),
                revision=1,
                before_chars=len(bundle.runtime_context),
                after_chars=len(after.runtime_context),
            )

    harness = StyleForgeHarness(
        llm=FakeLlm([]), environment=_environment(), state_aware_context=True
    )
    runtime = harness.runtime
    runtime.guard = ContextGuard(char_budget=1800)
    bundle = _bundle(1000)

    skipped = _Compactor(False)
    runtime.context_compactor = skipped
    unchanged = runtime._maybe_compact_context("stylist", _identity_state(), bundle, runtime.guard)
    assert unchanged is bundle and skipped.assessed == 1 and skipped.compacted == 0

    accepted = _Compactor(True)
    runtime.context_compactor = accepted
    shortened = runtime._maybe_compact_context("stylist", _identity_state(), bundle, runtime.guard)
    assert accepted.assessed == 1 and accepted.compacted == 1
    assert shortened.runtime_context == "【研究证据】\n短摘要"
    assert runtime.context_compaction_summary_calls >= 1


def test_delivered_outfit_extraction_only_uses_actual_task_outputs():
    rec = {
        "task_type": "outfit_recommend",
        "result": {
            "structured_result": {
                "recommendations": [
                    {"outfit_id": "a", "item_ids": ["1"]},
                    {"outfit_id": "a", "item_ids": ["duplicate"]},
                    {"outfit_id": "", "item_ids": ["missing"]},
                ]
            },
            "recommendations": [{"outfit_id": "wrong-fallback"}],
        },
    }
    assert [row["outfit_id"] for row in delivered_outfits_from_payload(rec)] == ["a"]
    modify = {
        "task_type": "outfit_modify",
        "result": {"alternatives": [{"outfit_id": "m1"}], "sample_outfits": [{"outfit_id": "wrong"}]},
    }
    assert [row["outfit_id"] for row in delivered_outfits_from_payload(modify)] == ["m1"]
    advice = {"task_type": "item_advice", "result": {"sample_outfits": [{"outfit_id": "s1"}]}}
    assert [row["outfit_id"] for row in delivered_outfits_from_payload(advice)] == ["s1"]
    assert delivered_outfits_from_payload({"task_type": "outfit_recommend", "result": {}}) == []


def test_postgres_srcc_store_persists_scoped_archive_and_immutable_outfit_versions(db_dsn: str):
    initialize_database(db_dsn)
    store = PostgresSRCCStore(db_dsn)
    record = _record("obs_00000000000000aa", run_id="run-a", text='{"fact":"大衣在玄关"}')
    store.put(record)
    store.put(
        _record("obs_00000000000000aa", run_id="run-a", text="事故：同引用不可覆盖")
    )
    loaded = store.get(record.observation_id)
    assert loaded is not None
    assert loaded.observation == record.observation
    assert loaded.content_hash == record.content_hash
    store.put(_record("obs_00000000000000ab", run_id="run-b", text="同会话另一轮"))
    store.put(
        _record(
            "obs_00000000000000ac", run_id="run-b", text="其他用户",
            agent="stylist", user_id="u2",
        )
    )
    store.put(
        _record(
            "obs_00000000000000ad", run_id="run-a", text="同运行号但属于另一用户",
            agent="stylist", user_id="u2", session_id="s2",
        )
    )
    store.bind_run(
        run_id="run-a", user_id="u1", session_id="s1", task_type="outfit_recommend",
        observation_ids=[record.observation_id],
    )
    found = store.search_records(run_id="run-a", user_id="u1", session_id="s1", agent="stylist")
    assert record.observation_id in {row.observation_id for row in found}
    assert "obs_00000000000000ab" in {row.observation_id for row in found}
    assert "obs_00000000000000ac" not in {row.observation_id for row in found}
    assert "obs_00000000000000ad" not in {row.observation_id for row in found}
    other = store.search_records(
        run_id="run-a", user_id="u2", session_id="s2", agent="stylist",
        search_terms=["另一用户"],
    )
    assert [row.observation_id for row in other] == ["obs_00000000000000ad"]
    assert store.search_records(
        run_id="run-a", user_id="", session_id="", agent="stylist",
    ) == []

    base = dict(
        user_id="u1", session_id="s1", outfit_id="look-1",
        task_type="outfit_recommend", request="通勤", source_run_id="run-a",
    )
    v1 = store.record_outfit_version(snapshot={"items": ["coat"]}, **base)
    same = store.record_outfit_version(snapshot={"items": ["coat"]}, **base)
    v2 = store.record_outfit_version(
        snapshot={"items": ["coat", "flat"]},
        **{**base, "task_type": "outfit_modify", "request": "改舒适些", "source_run_id": "run-b"},
    )
    assert (v1.version, same.version, v2.version) == (1, 1, 2)
    got_v1 = store.get_outfit_version(
        user_id="u1", session_id="s1", outfit_id="look-1", version=1
    )
    latest = store.get_outfit_version(user_id="u1", session_id="s1", outfit_id="look-1")
    assert got_v1.snapshot == {"items": ["coat"]}
    assert latest.snapshot == {"items": ["coat", "flat"]}
    assert latest.request == "改舒适些" and latest.source_run_id == "run-b"
    assert store.get_outfit_version(
        user_id="u2", session_id="s1", outfit_id="look-1"
    ) is None
    assert store.get_outfit_version(
        user_id="u1", session_id="s1", outfit_id="look-1", version=3
    ) is None
    with database_session(db_dsn) as connection:
        assert connection.execute(
            "SELECT count(*) AS n FROM srcc_outfit_versions WHERE outfit_id = 'look-1'"
        ).fetchone()["n"] == 2


def test_api_records_only_final_delivered_outfits_as_immutable_versions(
    db_dsn: str, monkeypatch
):
    monkeypatch.setenv("STYLEFORGE_DATABASE_DSN", db_dsn)
    sys.modules.pop("styleforge.api", None)
    api = importlib.import_module("styleforge.api")
    initialize_database(db_dsn)
    monkeypatch.setattr(
        api,
        "settings",
        replace(api.settings, state_aware_context=True),
    )
    with database_session(db_dsn) as connection:
        session_id = create_chat_session(connection, user_id="u", title="")["session_id"]
    request = TaskExecutionInput(user_id="u", session_id=session_id, request="通勤三套")
    look_a = {"outfit_id": "look-a", "item_ids": ["coat"]}
    look_b = {"outfit_id": "look-b", "item_ids": ["top"]}
    payload = {
        "run_id": "run-version-a",
        "task_type": "outfit_recommend",
        "status": "completed",
        "route": {"extracted": {"task_spec": {
            "request": "通勤三套", "task_type": "outfit_recommend",
        }}},
        "result": {
            "structured_result": {"recommendations": [look_a, look_b]},
            # A rejected/withheld proposal is not a delivered outfit.
            "rejected_outfits": [{"outfit_id": "hidden", "item_ids": ["skirt"]}],
        },
    }
    with database_session(db_dsn):
        api._append_chat_success(request, payload)
    store = PostgresSRCCStore(db_dsn)
    assert store.get_outfit_version(
        user_id="u", session_id=session_id, outfit_id="look-a"
    ).snapshot == look_a
    assert store.get_outfit_version(
        user_id="u", session_id=session_id, outfit_id="look-b"
    ).snapshot == look_b
    assert store.get_outfit_version(
        user_id="u", session_id=session_id, outfit_id="hidden"
    ) is None

    # Repeating the same final delivery is idempotent; a changed snapshot with
    # the same stable outfit id gets a new version rather than overwriting it.
    with database_session(db_dsn):
        api._append_chat_success(request, payload)
    assert store.get_outfit_version(
        user_id="u", session_id=session_id, outfit_id="look-a"
    ).version == 1
    changed = {**payload, "run_id": "run-version-b"}
    changed["result"] = {"structured_result": {
        "recommendations": [{**look_a, "item_ids": ["coat", "shoes"]}, look_b],
    }}
    with database_session(db_dsn):
        api._append_chat_success(request, changed)
    latest = store.get_outfit_version(
        user_id="u", session_id=session_id, outfit_id="look-a"
    )
    assert latest.version == 2 and latest.snapshot["item_ids"] == ["coat", "shoes"]
    assert latest.source_run_id == "run-version-b"
    old = store.get_outfit_version(
        user_id="u", session_id=session_id, outfit_id="look-a", version=1
    )
    assert old.snapshot == look_a
