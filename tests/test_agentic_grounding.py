# -*- coding: utf-8 -*-
"""H3a-3: GroundingResolver (Context → Search → Materiality → Ask).

Covers the frozen search-before-ask contracts:

  - ``GroundingDecision``: READY / SEARCH_FIRST / NEED_USER, decided
    deterministically from *which* missing kinds a deployed capability can
    resolve (缺口 4) — a weather capability cannot resolve a missing event
    location, so "去看音乐剧" + weather-only → NEED_USER, never SEARCH_FIRST.
  - location_source / date_source / explicit_date / approximate_time from the
    legacy LocationResolver + resolve_temporal_expression.
  - cross-turn continuity (缺口 1): round-1 "下半年去看风声音乐剧怎么穿" →
    thread_grounding{activity, approximate_time}; a "哪个城市？" clarification
    sets pending_field=destination_city; round-2 bare "上海" (no 去X看
    structure) is that field's answer and the session stays sensitive.
  - the Main-Graph clarification_node writes pending_field into
    thread_context, and api.py's NEED_USER path persists it to the session
    cache so the next turn sees it.
"""

from __future__ import annotations

import importlib
import sys
from datetime import date
from pathlib import Path

from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.grounding import (
    GroundingDecision,
    GroundingResolver,
    pending_field_for_question,
    thread_grounding_to_prompt,
    unknown_latin_travel_target,
    update_thread_grounding,
)
from styleforge.agentic.context.prompt_assembler import PromptAssembler, _format_grounding
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.agentic.tools.local_tools import (
    AGENT_STYLIST,
    CAP_WEATHER,
    CAP_WEB_SEARCH,
    register_local_tools,
)
from styleforge.models.task import TaskExecutionInput
from styleforge.tools.weather.schemas import DeviceLocationContext

_INSTRUCTIONS = Path(__file__).resolve().parent.parent / "apps/api/styleforge/agentic/instructions"
_TODAY = date(2026, 8, 19)
_NOW = "2026-08-19T00:00:00+00:00"


def _resolver(**kwargs) -> GroundingResolver:
    return GroundingResolver(today_provider=lambda: _TODAY, **kwargs)


# ── decision determinism (missing_kinds → capability) ───────────────────────

def test_photography_outside_is_not_a_city() -> None:
    ctx = _resolver().resolve("仪式结束还要去外面拍照。", capabilities=frozenset())
    assert ctx.destination_city is None


def test_not_sensitive_is_ready_no_event_context() -> None:
    ctx = _resolver().resolve("帮我搭一套", capabilities=frozenset())
    assert ctx.decision == GroundingDecision.READY
    assert ctx.reason == "no_event_context"
    assert ctx.current_date == "2026-08-19"
    assert ctx.missing == []


def test_fully_grounded_is_ready() -> None:
    ctx = _resolver().resolve(
        "下周去北京看音乐剧",
        capabilities=frozenset({CAP_WEB_SEARCH}),
    )
    assert ctx.decision == GroundingDecision.READY
    assert ctx.reason == "fully_grounded"
    assert ctx.destination_city == "北京"
    assert ctx.date_expression == "下周"
    assert ctx.approximate_time == "下周"


def test_local_commute_is_not_treated_as_missing_event_grounding() -> None:
    ctx = _resolver(default_location="上海").resolve(
        "明天见客户，搭一套专业通勤穿搭",
        capabilities=frozenset({CAP_WEB_SEARCH, CAP_WEATHER}),
    )

    assert ctx.decision == GroundingDecision.READY
    assert ctx.missing == []
    assert ctx.reason == "no_event_context"


def test_generic_travel_style_request_does_not_force_external_research() -> None:
    ctx = _resolver(default_location="上海").resolve(
        "三天城市旅行，请给我适合步行的搭配",
        capabilities=frozenset({CAP_WEB_SEARCH, CAP_WEATHER}),
    )

    assert ctx.decision == GroundingDecision.READY
    assert ctx.missing == []
    assert ctx.reason == "no_event_context"


def test_activity_phrases_are_not_cities():
    for request in ("走十五分钟去坐地铁。", "穿去约会", "换个能直接去吃饭的。", "去通勤"):
        assert _resolver().resolve(request, capabilities=frozenset()).destination_city is None


def test_private_trip_date_is_not_a_public_event_date() -> None:
    caps = frozenset({CAP_WEB_SEARCH, CAP_WEATHER})
    for request in ("去北京国贸中心出差开会穿什么比较合适？", "去北京参加会议怎么穿"):
        ctx = _resolver().resolve(request, capabilities=caps)
        assert ctx.decision == GroundingDecision.READY
        assert not ctx.missing
    concert = _resolver().resolve("去北京看演唱会", capabilities=caps)
    assert concert.decision == GroundingDecision.SEARCH_FIRST


def test_dated_destination_trip_remains_grounding_sensitive() -> None:
    ctx = _resolver().resolve(
        "下周去北京旅行怎么穿",
        capabilities=frozenset({CAP_WEB_SEARCH, CAP_WEATHER}),
    )

    assert ctx.decision == GroundingDecision.READY
    assert ctx.reason == "fully_grounded"


def test_unknown_latin_travel_target_searches_before_guessing() -> None:
    searchable = _resolver(default_location="上海").resolve(
        "下半年去 piacon 怎么穿搭？",
        capabilities=frozenset({CAP_WEB_SEARCH}),
    )
    offline = _resolver(default_location="上海").resolve(
        "下半年去 piacon 怎么穿搭？",
        capabilities=frozenset(),
    )

    assert searchable.decision == GroundingDecision.SEARCH_FIRST
    assert "event_location" in searchable.missing
    assert offline.decision == GroundingDecision.NEED_USER
    assert unknown_latin_travel_target("下半年去 piacon 怎么穿搭") == "piacon"
    assert unknown_latin_travel_target("下周去北京看音乐剧") is None


def test_generic_seasonal_wedding_is_an_outfit_constraint_not_live_event() -> None:
    ctx = _resolver().resolve(
        "从我的衣柜推荐一套夏季婚礼宾客穿搭",
        capabilities=frozenset({CAP_WEB_SEARCH, CAP_WEATHER}),
    )

    assert ctx.decision == GroundingDecision.READY
    assert ctx.activity is None
    assert ctx.missing == []
    assert ctx.reason == "no_event_context"


def test_event_with_web_capability_is_search_first() -> None:
    # destination missing but search_web can resolve it → SEARCH_FIRST.
    ctx = _resolver().resolve(
        "下周去看音乐剧", capabilities=frozenset({CAP_WEB_SEARCH})
    )
    assert ctx.decision == GroundingDecision.SEARCH_FIRST
    assert "event_location" in ctx.missing
    assert "weather" in ctx.missing  # no location → weather gap tracked too
    assert ctx.reason == "resolvable_missing=['event_location']"
    # the resolvable date is present, so no event_date gap
    assert "event_date" not in ctx.missing
    assert ctx.destination_city is None


def test_event_without_tools_is_need_user() -> None:
    ctx = _resolver().resolve("下周去看音乐剧", capabilities=frozenset())
    assert ctx.decision == GroundingDecision.NEED_USER
    assert ctx.reason == "unresolvable_missing=['event_location', 'weather']"


def test_missing_location_with_weather_only_capability_is_need_user() -> None:
    # 冻结缺口 4: a weather capability cannot resolve a missing event location.
    ctx = _resolver().resolve("去看音乐剧", capabilities=frozenset({CAP_WEATHER}))
    assert ctx.decision == GroundingDecision.NEED_USER
    assert "event_location" in ctx.missing
    assert "weather" in ctx.missing
    assert ctx.reason == (
        "unresolvable_missing=['event_date', 'event_location', 'weather']"
    )


def test_event_noun_is_never_a_destination() -> None:
    # "去婚礼的" is an activity, not a place — no false has_destination.
    ctx = _resolver().resolve("帮我搭一套去婚礼的", capabilities=frozenset({CAP_WEATHER}))
    assert ctx.destination_city is None
    assert ctx.decision == GroundingDecision.READY
    assert ctx.missing == []


def test_generic_evening_wedding_does_not_require_unresolvable_event_search() -> None:
    ctx = _resolver().resolve(
        "参加傍晚婚礼，给我三套完整造型",
        capabilities=frozenset({CAP_WEB_SEARCH, CAP_WEATHER}),
    )

    assert ctx.activity == "参加婚礼"
    assert ctx.decision == GroundingDecision.READY
    assert ctx.reason == "no_event_context"


def test_current_turn_generic_conference_in_thread_does_not_trigger_research() -> None:
    thread = update_thread_grounding(
        {},
        "参加行业会议，要从早到晚活动，请给我三套商务穿搭",
        now=_NOW,
    )

    ctx = _resolver(default_location="上海").resolve(
        "参加行业会议，要从早到晚活动，请给我三套商务穿搭",
        thread_context={"thread_grounding": thread},
        capabilities=frozenset({CAP_WEB_SEARCH, CAP_WEATHER}),
    )

    assert thread["activity"] == "参加会议"
    assert ctx.decision == GroundingDecision.READY
    assert ctx.reason == "no_event_context"
    assert ctx.missing == []


def test_weather_missing_never_forces_search_first_without_location() -> None:
    # even with both capabilities, the weather gap (no location to query) never
    # enters required_searchable — only event_location is resolvable (web).
    ctx = _resolver().resolve(
        "下周去看音乐剧", capabilities=frozenset({CAP_WEB_SEARCH, CAP_WEATHER})
    )
    assert ctx.decision == GroundingDecision.SEARCH_FIRST
    assert "weather" in ctx.missing
    assert ctx.reason == "resolvable_missing=['event_location']"


# ── extraction / sources / explicit dates ───────────────────────────────────

def test_tomorrow_shanghai_business_trip_fully_grounded() -> None:
    ctx = _resolver().resolve("明天去上海出差", capabilities=frozenset())
    assert ctx.destination_city == "上海"
    assert ctx.location_source == "request"
    assert ctx.explicit_date == "2026-08-20"  # today+1, precision=day
    assert ctx.approximate_time == "明天"
    assert ctx.date_source == "request"
    assert ctx.decision == GroundingDecision.READY
    assert ctx.reason == "fully_grounded"


def test_half_year_is_approximate() -> None:
    ctx = _resolver().resolve("下半年", capabilities=frozenset())
    assert ctx.date_expression == "下半年"
    assert ctx.approximate_time == "下半年"
    assert ctx.explicit_date is None
    assert ctx.decision == GroundingDecision.READY


def test_profile_default_city() -> None:
    ctx = _resolver().resolve(
        "帮我搭一套", environment_profile={"default_city": "杭州"}, capabilities=frozenset()
    )
    assert ctx.current_city == "杭州"
    assert ctx.location_source == "profile"


def test_global_default_city() -> None:
    ctx = _resolver(default_location="北京").resolve("帮我搭一套", capabilities=frozenset())
    assert ctx.current_city == "北京"
    assert ctx.location_source == "global"


def test_device_coordinates_give_no_reverse_geocode() -> None:
    device = DeviceLocationContext(
        latitude=31.23,
        longitude=121.47,
        accuracy_m=50.0,
        captured_at="2026-08-19T00:00:00+00:00",
        consent_granted=True,
    )
    ctx = _resolver().resolve("帮我搭一套", location_context=device, capabilities=frozenset())
    # coordinates with no reverse geocoding → no city name, source=device
    assert ctx.current_city is None
    assert ctx.location_source == "device"


def test_today_provider_is_injectable() -> None:
    ctx = _resolver().resolve("帮我搭一套", capabilities=frozenset())
    assert ctx.current_date == "2026-08-19"


# ── cross-turn continuity (Question → Answer → Grounding) ───────────────────

def test_thread_grounding_continuity_via_pending_field() -> None:
    resolver = _resolver()
    # round 1
    round1 = update_thread_grounding({}, "下半年去看风声音乐剧怎么穿", now=_NOW)
    assert round1["activity"] == "观看《风声》"
    assert round1["approximate_time"] == "下半年"
    assert round1["pending_field"] is None
    # clarification question deterministically names the field
    assert pending_field_for_question("你准备在哪个城市看？") == "destination_city"
    assert pending_field_for_question("打算什么时候去？") == "date"
    # round 2: bare "上海" is that field's answer — no 去X看 structure
    round2 = update_thread_grounding(round1, "上海", now=_NOW)
    assert round2["destination_city"] == "上海"
    assert round2["pending_field"] is None
    assert round2["activity"] == "观看《风声》"  # thread activity survives
    # the resolver stays sensitive via the thread's activity, and reuses the
    # thread facts instead of re-deriving them from a bare reply.
    ctx = resolver.resolve(
        "上海",
        thread_context={"thread_grounding": round2},
        capabilities=frozenset({CAP_WEB_SEARCH}),
    )
    assert ctx.decision == GroundingDecision.READY
    assert ctx.destination_city == "上海"
    assert ctx.activity == "观看《风声》"
    assert ctx.date_expression == "下半年"
    assert ctx.approximate_time == "下半年"
    assert ctx.date_source == "thread"


def test_thread_grounding_prompt_render() -> None:
    view = update_thread_grounding({}, "下半年去看风声音乐剧怎么穿", now=_NOW)
    text = thread_grounding_to_prompt(view)
    assert "观演城市" not in text  # no destination yet
    assert "时间：下半年" in text
    assert "活动：观看《风声》" in text


# ── Main-Graph clarification_node writes pending_field ──────────────────────

def test_format_grounding_renders_decision() -> None:
    ctx = _resolver().resolve(
        "下周去看音乐剧", capabilities=frozenset({CAP_WEB_SEARCH})
    )
    text = _format_grounding(ctx.model_dump(mode="json"))
    assert "【环境定位】" in text
    assert "当前日期：2026-08-19" in text
    assert "决策：先查证再作答" in text
    assert "event_location" in text


def test_stylist_prompt_carries_grounding_after_thread_and_memories() -> None:
    grounding = _resolver().resolve(
        "下周去看音乐剧", capabilities=frozenset({CAP_WEB_SEARCH})
    ).model_dump(mode="json")
    context = ContextAssembler().assemble(
        AGENT_STYLIST,
        {
            "request": "下周去看音乐剧怎么穿",
            "thread_context": {
                "current_outfit_id": "",
                "current_item_ids": [],
                "thread_grounding": {"activity": "观看《风声》"},
            },
            "recalled_memories": ["喜欢深色系"],
            "grounding_context": grounding,
        },
    )
    registry = CapabilityRegistry()
    register_local_tools(registry, object())
    tools = registry.runtime_available(AGENT_STYLIST, frozenset({CAP_WEB_SEARCH}))
    bundle = PromptAssembler(instructions_root=_INSTRUCTIONS).build(AGENT_STYLIST, context, tools)
    assert "【环境定位】" not in bundle.system_text
    text = bundle.model_user_message
    assert "【环境定位】" in text
    assert "【对话上下文】" in text
    assert "【相关记忆】" in text
    # C-layer tail order: thread → memories → grounding (decision read last).
    assert text.index("【对话上下文】") < text.index("【相关记忆】")
    assert text.index("【相关记忆】") < text.index("【环境定位】")


# ── api NEED_USER persistence of pending_field ──────────────────────────────

def _import_api(db_dsn: str, monkeypatch) -> dict:
    monkeypatch.setenv("STYLEFORGE_DATABASE_DSN", db_dsn)
    sys.modules.pop("styleforge.api", None)
    api = importlib.import_module("styleforge.api")
    from styleforge.repositories.database import initialize_database

    initialize_database(db_dsn)
    return {"api": api, "database_path": db_dsn}


def test_persist_clarification_pending_field_writes_cache(db_dsn, monkeypatch) -> None:
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    with api.database_session(db_dsn) as conn:
        sid = api.create_chat_session(conn, user_id="u")["session_id"]
        api.set_chat_session_context(conn, "u", sid, {"thread_grounding": {"activity": "观看《风声》"}})
    written: dict = {}
    monkeypatch.setattr(
        api,
        "get_session_outfit_cache",
        lambda client, sid: {"thread_grounding": {"activity": "旧缓存"}},
    )
    monkeypatch.setattr(
        api, "set_session_outfit_cache", lambda client, sid, ctx, ttl: written.update(ctx)
    )
    payload = {
        "agentic_outcome": {
            "status": "needs_clarification",
            "thread_context": {
                "thread_grounding": {"pending_field": "destination_city"}
            },
        }
    }
    api._persist_clarification_pending_field(
        TaskExecutionInput(user_id="u", session_id=sid, request="下半年去看风声音乐剧怎么穿"),
        payload,
    )
    assert written["thread_grounding"]["pending_field"] == "destination_city"
    assert written["thread_grounding"]["activity"] == "观看《风声》"  # merged, not dropped


def test_persist_skips_completed_outcome(db_dsn, monkeypatch) -> None:
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    with api.database_session(db_dsn) as conn:
        sid = api.create_chat_session(conn, user_id="u")["session_id"]
        api.set_chat_session_context(conn, "u", sid, {"thread_grounding": {"activity": "观看《风声》"}})
    written: dict = {}
    monkeypatch.setattr(api, "get_session_outfit_cache", lambda client, sid: {})
    monkeypatch.setattr(
        api, "set_session_outfit_cache", lambda client, sid, ctx, ttl: written.update(ctx)
    )
    api._persist_clarification_pending_field(
        TaskExecutionInput(user_id="u", session_id=sid, request="帮我搭一套"),
        {"agentic_outcome": {"status": "completed"}},
    )
    assert written == {}


def test_persist_handles_list_outcome_modify_path(db_dsn, monkeypatch) -> None:
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    with api.database_session(db_dsn) as conn:
        sid = api.create_chat_session(conn, user_id="u")["session_id"]
        api.set_chat_session_context(conn, "u", sid, {"thread_grounding": {"activity": "观看《风声》"}})
    written: dict = {}
    monkeypatch.setattr(api, "get_session_outfit_cache", lambda client, sid: {})
    monkeypatch.setattr(
        api, "set_session_outfit_cache", lambda client, sid, ctx, ttl: written.update(ctx)
    )
    # modify batches outcomes in a list; only the first carries the envelope.
    payload = {
        "agentic_outcome": [
            {
                "status": "needs_clarification",
                "thread_context": {"thread_grounding": {"pending_field": "date"}},
            }
        ]
    }
    api._persist_clarification_pending_field(
        TaskExecutionInput(user_id="u", session_id=sid, request="什么时候去？"),
        payload,
    )
    assert written["thread_grounding"]["pending_field"] == "date"
