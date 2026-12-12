"""Harness-owned, serializable checkpoints for reviewed candidate versions."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from styleforge.agentic.environment import Draft
from styleforge.agentic.review_policy import ReviewAssessment
from styleforge.models.agentic_contract import GarmentLayer, OutfitSnapshot, ReviewResult


class CandidateVersion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = Field(ge=1)
    outfit: OutfitSnapshot
    layers: dict[str, GarmentLayer]
    review: ReviewResult
    assessment: ReviewAssessment
    evidence_summary: str = ""

    @classmethod
    def capture(cls, draft: Draft, review: ReviewResult, assessment: dict[str, Any],
                evidence_summary: str = "", *, version: int = 1) -> CandidateVersion:
        return cls.model_validate(deepcopy({
            "version": version, "outfit": draft.outfit.model_dump(mode="json"),
            "layers": dict(draft.layers), "review": review.model_dump(mode="json"),
            "assessment": assessment, "evidence_summary": evidence_summary,
        }))

    def updates(self) -> dict[str, Any]:
        # Never return references into the checkpoint's nested containers.
        return {
            "working_draft": Draft(self.outfit.model_copy(deep=True), deepcopy(self.layers)),
            "critic_result": self.review.model_copy(deep=True),
            "critic_assessment": self.assessment.model_dump(mode="json"),
            "critic_evidence_summary": self.evidence_summary,
            "reviewed_candidate": self.model_dump(mode="json"),
            "environment_valid": True,
            "intent_constraint_failed": False,
            "intent_constraint_issues": [],
            "degraded_accept": not self.review.approved,
        }


def restore_revision(state: dict[str, Any], reason: str) -> dict[str, Any]:
    checkpoint = CandidateVersion.model_validate(state["revision_baseline"])
    return {
        **checkpoint.updates(), "handoff_result": None, "revision_terminal": True,
        "gate_feedback": checkpoint.review.feedback,
        "candidate_revision": {
            "status": "preserved_original", "reason": reason,
            "baseline_version": checkpoint.version, "selected_version": checkpoint.version,
        },
    }
