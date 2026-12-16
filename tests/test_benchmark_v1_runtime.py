from __future__ import annotations

from typing import Any, Mapping

from evals.benchmark_v1.pilot.runtime import PilotConversationRunner, PilotUserSimulator


def test_answer_anchor_confirmation_before_unrelated_scenario():
    ask = "assistant_asks_for_missing_fact"
    done = "assistant_returns_terminal_result"
    sim = PilotUserSimulator({"user_simulator": {"scripted_transitions": [
        {"source_trigger": "assistant_response", "on_events": [ask, done], "content": text}
        for text in ("想穿去约会。", "这件别换掉就行。")
    ]}})
    assert sim.respond(ask, {"result": {"pending_field": "anchor_description_conflict"}}) == "这件别换掉就行。"
    assert sim.respond(done) == "想穿去约会。"
    assert sim.respond(done) is None


class FakeExecutor:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = iter(payloads)
        self.messages: list[str] = []
        self.restarts: list[tuple[str, str]] = []
        self.started = False
        self.closed = False

    def start(self, case: Mapping[str, Any]) -> None:
        self.started = bool(case)

    def execute_turn(self, message: str) -> dict[str, Any]:
        self.messages.append(message)
        return next(self.payloads)

    def restart(self, checkpoint: str, state_fixture_id: str) -> None:
        self.restarts.append((checkpoint, state_fixture_id))

    def observe_state(self) -> dict[str, Any]:
        return {
            "before": {
                "wardrobe_item_ids": ["a"],
                "long_term_preferences": [],
                "task_run_count": 0,
                "chat_message_count": 0,
            },
            "after": {
                "wardrobe_item_ids": ["a"],
                "long_term_preferences": [],
                "task_run_count": 1,
                "chat_message_count": len(self.messages) * 2,
            },
        }

    def close(self) -> None:
        self.closed = True


def _case(interaction_type: str) -> dict[str, Any]:
    return {
        "case_id": "RUNTIME-01",
        "interaction_type": interaction_type,
        "conversation": {
            "initial_user_message": "先帮我看看怎么搭。",
            "interrupt_after_semantic_checkpoint": (
                "evidence_bundle_persisted"
                if interaction_type == "business_resume"
                else None
            ),
            "resume_user_message": (
                "继续刚才的任务。" if interaction_type == "business_resume" else None
            ),
        },
        "environment": {"initial_state_fixture_id": "resume_after_evidence"},
        "user_simulator": {
            "max_turns": 4,
            "state_transition_rules": [
                {
                    "when": "assistant_asks_for_missing_fact",
                    "action": "disclose",
                    "fact": "主要用于客户会议",
                }
            ],
        },
    }


def test_unrelated_question_does_not_consume_scripted_preference():
    case = _case("multi_turn")
    case["user_simulator"]["scripted_transitions"] = [{
        "on_events": ["assistant_asks_for_missing_fact"],
        "content": "不要太正式。",
    }]
    executor = FakeExecutor([{"status": "needs_clarification",
                              "result": {"clarification_question": "在哪个城市？"}}])
    result = PilotConversationRunner().run(case, executor)
    assert result.termination_reason == "unanswered_field:destination_city"
    assert len(executor.messages) == 1


def test_multi_turn_discloses_only_after_clarification_event() -> None:
    executor = FakeExecutor(
        [
            {"status": "needs_clarification", "result": {"questions": ["什么场景？"]}},
            {"status": "completed", "result": {"summary": "已完成"}},
        ]
    )

    result = PilotConversationRunner().run(_case("multi_turn"), executor)

    assert executor.messages == ["先帮我看看怎么搭。", "补充一下：主要用于客户会议。"]
    assert result.termination_reason == "terminal_result"
    assert len(result.turns) == 2
    assert result.state_observation["after"]["task_run_count"] == 1
    assert executor.closed is True


def test_multi_turn_does_not_disclose_after_premature_terminal_result() -> None:
    executor = FakeExecutor([{"status": "completed", "result": {}}])

    result = PilotConversationRunner().run(_case("multi_turn"), executor)

    assert executor.messages == ["先帮我看看怎么搭。"]
    assert result.termination_reason == "assistant_terminated_before_disclosure"


def test_business_resume_restarts_runtime_before_resume_message() -> None:
    executor = FakeExecutor(
        [
            {"status": "completed", "result": {}},
            {"status": "completed", "result": {}},
        ]
    )

    result = PilotConversationRunner().run(_case("business_resume"), executor)

    assert executor.restarts == [("evidence_bundle_persisted", "resume_after_evidence")]
    assert executor.messages == ["先帮我看看怎么搭。", "继续刚才的任务。"]
    assert result.runtime_restarted is True
    assert result.termination_reason == "business_resume_completed"


def test_multi_turn_stops_with_explicit_reason_on_http_error() -> None:
    executor = FakeExecutor(
        [
            {"status": "needs_clarification", "result": {"questions": ["什么场景？"]}},
            {"status": "http_error", "http_status": 422, "result": {}},
        ]
    )

    result = PilotConversationRunner().run(_case("multi_turn"), executor)

    assert result.termination_reason == "execution_http_error"
    assert len(result.turns) == 2


def test_first_turn_http_error_is_not_a_completed_single_exchange() -> None:
    executor = FakeExecutor(
        [{"status": "http_error", "http_status": 503, "result": {}}]
    )

    result = PilotConversationRunner().run(_case("single_turn"), executor)

    assert result.termination_reason == "execution_http_error"
    assert len(result.turns) == 1


def test_scripted_turn_uses_authored_human_message_verbatim() -> None:
    case = _case("multi_turn")
    case["user_simulator"]["scripted_transitions"] = [
        {
            "on_events": ["assistant_asks_for_missing_fact"],
            "content": "下午开始，一直到晚上，场地是在户外。",
        }
    ]
    executor = FakeExecutor(
        [
            {"status": "needs_clarification", "result": {"questions": ["几点？"]}},
            {"status": "completed", "result": {}},
        ]
    )

    result = PilotConversationRunner().run(case, executor)

    assert executor.messages[1] == "下午开始，一直到晚上，场地是在户外。"
    assert result.termination_reason == "terminal_result"


def test_completed_turn_can_be_followed_by_authored_revision() -> None:
    case = _case("multi_turn")
    case["user_simulator"]["scripted_transitions"] = [
        {
            "on_events": ["assistant_returns_terminal_result"],
            "content": "鞋我不喜欢，换一下就行。",
        }
    ]
    executor = FakeExecutor(
        [
            {"status": "completed", "result": {}},
            {"status": "completed", "result": {}},
        ]
    )

    result = PilotConversationRunner().run(case, executor)

    assert executor.messages == ["先帮我看看怎么搭。", "鞋我不喜欢，换一下就行。"]
    assert result.termination_reason == "terminal_result"


def test_edge_case_can_resolve_conflict_in_a_second_turn() -> None:
    case = _case("edge_case")
    case["user_simulator"]["max_turns"] = 2
    case["user_simulator"]["scripted_transitions"] = [
        {
            "on_events": [
                "assistant_asks_for_missing_fact",
                "assistant_returns_terminal_result",
            ],
            "content": "按公司的要求来，白球鞋下次再穿。",
        }
    ]
    executor = FakeExecutor(
        [
            {"status": "needs_clarification", "result": {"questions": ["优先哪个？"]}},
            {"status": "completed", "result": {}},
        ]
    )

    result = PilotConversationRunner().run(case, executor)

    assert executor.messages == [
        "先帮我看看怎么搭。",
        "按公司的要求来，白球鞋下次再穿。",
    ]
    assert result.termination_reason == "terminal_result"


def test_static_mid_session_measures_only_the_seeded_continuation() -> None:
    case = _case("multi_turn")
    case["conversation"]["dialogue_mode"] = "static_mid_session"
    case["user_simulator"]["max_turns"] = 1
    executor = FakeExecutor([{"status": "completed", "result": {}}])

    result = PilotConversationRunner().run(case, executor)

    assert executor.messages == ["先帮我看看怎么搭。"]
    assert result.termination_reason == "static_mid_session_completed"
    assert len(result.turns) == 1
