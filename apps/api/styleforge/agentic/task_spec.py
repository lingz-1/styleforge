"""Request-owned semantic snapshot shared by every execution path.

Only the semantic router creates this contract. Agent proposals and tool
arguments cannot silently replace it. Legacy callers without a snapshot keep
their existing intent handoff until they migrate to the router entry point.
"""

from __future__ import annotations

from typing import Any, Protocol
from copy import deepcopy

from pydantic import BaseModel, ConfigDict, Field

from styleforge.core.categories import OutfitSlot
from styleforge.models.agentic_contract import UserIntent
from styleforge.orchestration.semantic_constraints import (
    EvidenceTerm, SemanticFitGoal, SemanticItemConstraint, SemanticSlotChoice,
)


class _ItemConstraint(SemanticItemConstraint):
    model_config = ConfigDict(frozen=True, extra="forbid")
    include_any: tuple[EvidenceTerm, ...] = Field(max_length=8)
    exclude_any: tuple[EvidenceTerm, ...] = Field(max_length=8)


class _SlotChoice(SemanticSlotChoice):
    model_config = ConfigDict(frozen=True, extra="forbid")
    slots: tuple[OutfitSlot, ...] = Field(min_length=2, max_length=7)


class _FitGoal(SemanticFitGoal):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TaskSpec(BaseModel):
    """Immutable values; projections are fresh copies, never shared lists."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    request: str
    task_type: str
    goal: str
    scenarios: tuple[str, ...] = Field(default=(), max_length=6)
    requirements: tuple[str, ...] = ()
    required_slots: tuple[OutfitSlot, ...] = ()
    preserve_slots: tuple[OutfitSlot, ...] = ()
    slot_choices: tuple[_SlotChoice, ...] = ()
    item_constraints: tuple[_ItemConstraint, ...] = ()
    fit_goals: tuple[_FitGoal, ...] = ()
    confirmed_anchor_id: str = ""

    @classmethod
    def from_semantics(cls, request: str, task_type: str, goal: str, extracted: dict[str, Any]) -> TaskSpec:
        keys = ("required_slots", "preserve_slots", "slot_choices", "item_constraints", "fit_goals")
        excerpts = list(dict.fromkeys(
            row["source_text"] for key in ("slot_choices", "item_constraints", "fit_goals")
            for row in extracted.get(key, [])
        ))
        confirmed_anchor_id = str(extracted.get("confirmed_anchor_id") or "")
        if confirmed_anchor_id and "保留已确认的锚点单品" not in excerpts:
            excerpts.append("保留已确认的锚点单品")
        return cls(request=request, task_type=task_type, goal=goal or request,
                   scenarios=tuple(dict.fromkeys(extracted.get("scenarios", ()))),
                   requirements=tuple(excerpts),
                   confirmed_anchor_id=confirmed_anchor_id,
                   **{key: extracted.get(key, ()) for key in keys})

    def intent(self) -> UserIntent:
        return UserIntent(message=self.request, goal=self.goal, requirements=list(self.requirements))

    def state_fields(self) -> dict[str, Any]:
        values = self.model_dump(mode="json")
        return {
            "task_spec": values,
            "request": self.request,
            "task_type": self.task_type,
            "goal": self.goal,
            "scenarios": list(self.scenarios),
            "user_intent": self.intent(),
            "confirmed_anchor_id": self.confirmed_anchor_id,
            **{f"semantic_{key}": deepcopy(values[key]) for key in (
                "required_slots", "preserve_slots", "slot_choices", "item_constraints", "fit_goals",
            )},
        }


def task_spec_state(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    spec = value if isinstance(value, TaskSpec) else TaskSpec.model_validate(value)
    return spec.state_fields()


class _StateView(Protocol):
    def get(self, key: str, default: Any = None) -> Any: ...


def intent_update(state: _StateView, proposed: UserIntent | None) -> dict[str, Any]:
    """Preserve authoritative semantics; legacy intents remain supported."""
    if state.get("task_spec") is not None:
        return {"user_intent": TaskSpec.model_validate(state.get("task_spec")).intent()}
    if proposed is None:
        return {}
    return {"user_intent": proposed.model_copy(update={"message": str(state.get("request") or proposed.message)})}
