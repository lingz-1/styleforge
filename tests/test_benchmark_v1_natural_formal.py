from __future__ import annotations

from collections import Counter
from datetime import date

from evals.benchmark_v1.formal_natural_v3.build_natural_formal import (
    BANNED_AUTHORING_PHRASES,
    build,
)
from evals.benchmark_v1.pilot.api_runtime import (
    FrozenBenchmarkWeatherProvider,
    FrozenBenchmarkWebSearchProvider,
)


def test_natural_formal_v3_has_frozen_distribution_and_executable_states() -> None:
    manifest, artifacts, audit = build()
    cases = manifest["cases"]

    assert audit["passed"] is True
    assert len(cases) == 240
    assert Counter(case["conversation"]["dialogue_mode"] for case in cases) == {
        "single_turn": 72,
        "static_mid_session": 60,
        "dynamic_continuous": 60,
        "business_resume": 48,
    }
    assert len(artifacts["execution_states"]) == 240
    assert audit["max_identical_initial_reuse"] <= 8
    assert audit["short_initial_messages_at_most_30_chars"] >= 120


def test_static_and_dynamic_dialogues_have_distinct_runtime_contracts() -> None:
    manifest, artifacts, _ = build()
    cases = manifest["cases"]
    states = artifacts["execution_states"]
    static_cases = [
        case for case in cases
        if case["conversation"]["dialogue_mode"] == "static_mid_session"
    ]
    dynamic_cases = [
        case for case in cases
        if case["conversation"]["dialogue_mode"] == "dynamic_continuous"
    ]

    assert all(case["conversation"]["prior_turns"] for case in static_cases)
    assert all(not case["conversation"]["prior_turns"] for case in dynamic_cases)
    assert all(case["user_simulator"]["scripted_transitions"] for case in dynamic_cases)
    assert all(states[case["case_id"]]["prior_turns"] for case in static_cases)


def test_modify_execution_states_include_real_seed_result_and_adjustment_ledger() -> None:
    manifest, artifacts, _ = build()
    modify_cases = [case for case in manifest["cases"] if case["task_type"] == "outfit_modify"]
    states = artifacts["execution_states"]

    assert len(modify_cases) == 50
    for case in modify_cases:
        state = states[case["case_id"]]
        assert any(turn.get("result_json") for turn in state["prior_turns"])
        assert state["session_context"]["adjustment_ledger"]
        assert state["session_context"]["current_item_keys"]

    static_modify = [
        case for case in modify_cases
        if case["conversation"]["dialogue_mode"] == "static_mid_session"
    ]
    assert static_modify
    assert all(len(states[case["case_id"]]["prior_turns"]) >= 4 for case in static_modify)
    assert all(
        len(states[case["case_id"]]["session_context"]["adjustment_ledger"]) >= 2
        for case in static_modify
    )


def test_natural_user_text_contains_no_authoring_instructions() -> None:
    manifest, _, _ = build()
    texts: list[str] = []
    for case in manifest["cases"]:
        conversation = case["conversation"]
        texts.append(conversation["initial_user_message"])
        if conversation.get("resume_user_message"):
            texts.append(conversation["resume_user_message"])
        texts.extend(
            transition["content"]
            for transition in case["user_simulator"]["scripted_transitions"]
        )

    assert not {
        phrase
        for phrase in BANNED_AUTHORING_PHRASES
        if any(phrase in text for text in texts)
    }


def test_recommend_cases_bind_specific_future_context_and_frozen_tools() -> None:
    manifest, artifacts, audit = build()
    recommend = [case for case in manifest["cases"] if case["task_type"] == "outfit_recommend"]

    assert len(recommend) == 60
    assert audit["context_fixture_count"] == 60
    assert audit["cases_with_exact_future_datetime"] == 60
    assert audit["cases_with_specific_venue"] == 60
    assert audit["cases_with_visible_future_time"] == 40
    assert not audit["context_fixture_hash_errors"]
    for case in recommend:
        context = case["scenario"]["context"]
        visible_user_text = " ".join(
            [
                turn["content"]
                for turn in case["conversation"]["prior_turns"]
                if turn["role"] == "user"
            ]
            + [case["conversation"]["initial_user_message"]]
        )
        assert context["location"]["city"] in visible_user_text or context["location"]["venue"] in visible_user_text
        assert date.fromisoformat(context["event_datetime"][:10]) > date(2026, 12, 8)
        assert context["context_fixture_id"] in artifacts["context_fixtures"]
        assert case["oracle"]["context_grounding"]["context_fixture_id"] == context["context_fixture_id"]


def test_frozen_context_providers_replay_success_and_unavailable_branches() -> None:
    _, artifacts, _ = build()
    fixtures = list(artifacts["context_fixtures"].values())
    available = next(row for row in fixtures if row["weather"]["status"] == "available")
    unavailable = next(row for row in fixtures if row["weather"]["status"] == "unavailable")
    weather_ok = FrozenBenchmarkWeatherProvider(available)
    weather_missing = FrozenBenchmarkWeatherProvider(unavailable)
    event_date = date.fromisoformat(available["weather"]["forecast_date"])

    assert weather_ok.forecast(weather_ok.location, event_date).status == "available"
    assert weather_missing.forecast(weather_missing.location, event_date).status == "unavailable"

    no_results = next(row for row in fixtures if row["event_search"]["status"] == "no_results")
    conflict = next(row for row in fixtures if row["event_search"]["status"] == "conflicting_results")
    assert FrozenBenchmarkWebSearchProvider(no_results).search("活动信息").results == []
    search = FrozenBenchmarkWebSearchProvider(conflict)
    assert search.search("活动信息").results == []
    assert len(search.search(conflict["event_search"]["query"]).results) == 2
    assert weather_ok.resolve_location("无关的城市") is None
    assert weather_ok.resolve_location(available["location"]["city"]) is not None
    assert weather_ok.forecast(weather_ok.location, date(2001, 1, 1)).status == "unavailable"
