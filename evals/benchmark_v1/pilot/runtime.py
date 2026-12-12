"""State-constrained conversation runtime for Benchmark v1.0 pilot cases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol


class PilotTurnExecutor(Protocol):
    def start(self, case: Mapping[str, Any]) -> None: ...

    def execute_turn(self, message: str) -> dict[str, Any]: ...

    def restart(self, checkpoint: str, state_fixture_id: str) -> None: ...

    def observe_state(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class PilotTurn:
    index: int
    user_message: str
    assistant_payload: dict[str, Any]
    triggering_event: str | None


@dataclass(frozen=True)
class PilotRun:
    case_id: str
    interaction_type: str
    turns: tuple[PilotTurn, ...]
    final_payload: dict[str, Any]
    termination_reason: str
    runtime_restarted: bool
    state_observation: dict[str, Any]


class PilotUserSimulator:
    """Deterministically disclose only facts authorized by the case policy."""

    def __init__(self, case: Mapping[str, Any]) -> None:
        self.case = case
        self.scripted_transitions = [
            dict(rule)
            for rule in (case.get("user_simulator") or {}).get(
                "scripted_transitions", ()
            )
        ]
        self.rules = [
            dict(rule)
            for rule in (case.get("user_simulator") or {}).get(
                "state_transition_rules", ()
            )
        ]
        self.used_rule_indexes: set[int] = set()
        self.scripted_index = 0

    @staticmethod
    def event_from_payload(payload: Mapping[str, Any]) -> str | None:
        status = str(payload.get("status") or "")
        result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
        questions = (
            result.get("clarification_questions")
            or result.get("questions")
            or result.get("follow_up_questions")
            or []
        )
        text = " ".join(
            str(value)
            for key, value in result.items()
            if key in {"message", "summary", "clarification"}
        )
        if status == "needs_clarification" or questions or "？" in text or "?" in text:
            return "assistant_asks_for_missing_fact"
        if status in {"completed", "infeasible"}:
            return "assistant_returns_terminal_result"
        return None

    def respond(self, event: str | None) -> str | None:
        if event is None:
            return None
        if self.scripted_index < len(self.scripted_transitions):
            transition = self.scripted_transitions[self.scripted_index]
            accepted = transition.get("on_events") or [
                transition.get("when") or "assistant_returns_terminal_result"
            ]
            if event in accepted:
                content = str(transition.get("content") or "").strip()
                if content:
                    self.scripted_index += 1
                    return content
        for index, rule in enumerate(self.rules):
            if index in self.used_rule_indexes or rule.get("when") != event:
                continue
            if rule.get("action") != "disclose":
                continue
            fact = str(rule.get("fact") or "").strip()
            if not fact:
                continue
            self.used_rule_indexes.add(index)
            return f"补充一下：{fact}。"
        return None


class PilotConversationRunner:
    def run(
        self,
        case: Mapping[str, Any],
        executor: PilotTurnExecutor,
    ) -> PilotRun:
        interaction_type = str(case["interaction_type"])
        conversation = case["conversation"]
        max_turns = int(case["user_simulator"]["max_turns"])
        simulator = PilotUserSimulator(case)
        turns: list[PilotTurn] = []
        restarted = False
        executor.start(case)
        try:
            first = executor.execute_turn(str(conversation["initial_user_message"]))
            first_event = simulator.event_from_payload(first)
            turns.append(PilotTurn(1, str(conversation["initial_user_message"]), first, first_event))
            if first.get("status") == "http_error":
                return self._result(
                    case, turns, "execution_http_error", restarted, executor
                )

            if interaction_type == "business_resume":
                checkpoint = str(conversation["interrupt_after_semantic_checkpoint"])
                executor.restart(
                    checkpoint,
                    str(case["environment"]["initial_state_fixture_id"]),
                )
                restarted = True
                resume_message = str(conversation["resume_user_message"])
                resumed = executor.execute_turn(resume_message)
                resumed_event = simulator.event_from_payload(resumed)
                turns.append(PilotTurn(2, resume_message, resumed, resumed_event))
                if resumed.get("status") == "http_error":
                    return self._result(
                        case, turns, "execution_http_error", restarted, executor
                    )
                return self._result(
                    case, turns, "business_resume_completed", restarted, executor
                )

            dialogue_mode = str(conversation.get("dialogue_mode") or "")
            if dialogue_mode == "static_mid_session":
                return self._result(
                    case, turns, "static_mid_session_completed", restarted, executor
                )

            if interaction_type not in {"multi_turn", "edge_case"}:
                return self._result(
                    case, turns, "single_exchange_completed", restarted, executor
                )

            event = first_event
            while len(turns) < max_turns:
                user_message = simulator.respond(event)
                if user_message is None:
                    reason = (
                        "assistant_terminated_before_disclosure"
                        if event == "assistant_returns_terminal_result" and simulator.rules
                        else "simulator_has_no_authorized_transition"
                    )
                    return self._result(case, turns, reason, restarted, executor)
                payload = executor.execute_turn(user_message)
                event = simulator.event_from_payload(payload)
                turns.append(PilotTurn(len(turns) + 1, user_message, payload, event))
                if payload.get("status") == "http_error":
                    return self._result(
                        case, turns, "execution_http_error", restarted, executor
                    )
                if event == "assistant_returns_terminal_result":
                    # A completed answer can be an intermediate turn when the
                    # authored user script explicitly requests another edit.
                    if simulator.scripted_index >= len(simulator.scripted_transitions):
                        return self._result(
                            case, turns, "terminal_result", restarted, executor
                        )
            return self._result(
                case, turns, "max_turns_exceeded", restarted, executor
            )
        finally:
            executor.close()

    @staticmethod
    def _result(
        case: Mapping[str, Any],
        turns: list[PilotTurn],
        reason: str,
        restarted: bool,
        executor: PilotTurnExecutor,
    ) -> PilotRun:
        return PilotRun(
            case_id=str(case["case_id"]),
            interaction_type=str(case["interaction_type"]),
            turns=tuple(turns),
            final_payload=turns[-1].assistant_payload,
            termination_reason=reason,
            runtime_restarted=restarted,
            state_observation=executor.observe_state(),
        )
