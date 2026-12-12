"""Deterministic conversation-state fixtures for Benchmark v1.0."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.benchmark_v1._canonical import content_sha256


DEFAULT_PATH = Path(__file__).with_name("fixtures") / "state_fixtures.json"
SCHEMA_VERSION = "styleforge.benchmark-v1.state-fixtures.v1"


@dataclass(frozen=True)
class MaterializedStateFixture:
    fixture_id: str
    semantic_checkpoint: str | None
    state: dict[str, Any]
    sha256: str

    def as_artifact(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "semantic_checkpoint": self.semantic_checkpoint,
            "state": copy.deepcopy(self.state),
            "sha256": self.sha256,
        }


class StateFixtureRegistry:
    def __init__(self, path: Path = DEFAULT_PATH) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported Benchmark v1 state fixture schema")
        fixtures = payload.get("fixtures")
        if not isinstance(fixtures, dict) or not fixtures:
            raise ValueError("State fixture registry must contain fixtures")
        self._fixtures: dict[str, dict[str, Any]] = fixtures

    def fixture_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._fixtures))

    def materialize(
        self,
        fixture_id: str,
        *,
        case_id: str,
        task_type: str,
        interaction_type: str,
    ) -> MaterializedStateFixture:
        raw = self._fixtures.get(fixture_id)
        if raw is None:
            available = ", ".join(self.fixture_ids())
            raise KeyError(f"Unknown state fixture {fixture_id!r}; available: {available}")
        supported = set(raw.get("supported_interaction_types") or ())
        if interaction_type not in supported:
            raise ValueError(
                f"State fixture {fixture_id!r} does not support {interaction_type!r}"
            )
        state = copy.deepcopy(raw.get("state") or {})
        state["active_case_id"] = case_id
        state["active_task_type"] = task_type
        checkpoint = raw.get("semantic_checkpoint")
        payload = {
            "fixture_id": fixture_id,
            "semantic_checkpoint": checkpoint,
            "state": state,
        }
        return MaterializedStateFixture(
            fixture_id=fixture_id,
            semantic_checkpoint=str(checkpoint) if checkpoint is not None else None,
            state=state,
            sha256=content_sha256(payload),
        )
