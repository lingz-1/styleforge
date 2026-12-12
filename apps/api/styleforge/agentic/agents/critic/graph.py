"""Single-candidate Critic using the shared evidence protocol and revision policy."""

from __future__ import annotations

from typing import Any

from styleforge.agentic.candidate_revision import CandidateVersion, restore_revision
from styleforge.agentic.outfit_review import BatchOutfitReviewer
from styleforge.agentic.review_policy import review_assessment, revision_survivors
from styleforge.agentic.runtime.agent_runtime import AgentRuntime, ContextLimitError
from styleforge.agentic.tools.local_tools import AGENT_CRITIC
from styleforge.llm.client import LlmUnavailable
from styleforge.models.agentic_contract import ReviewResult


def make_critic_node(runtime: AgentRuntime):
    def critic_node(state: dict[str, Any]) -> dict[str, Any]:
        draft = state.get("working_draft")
        if draft is None or not draft.outfit.item_ids:
            raise ValueError("Critic requires a nonempty, environment-checked draft")
        baseline = (CandidateVersion.model_validate(state["revision_baseline"])
                    if state.get("revision_baseline") else None)
        diagnostics = list(state.get("critic_diagnostics") or [])
        if baseline and set(baseline.outfit.item_ids) == set(draft.outfit.item_ids) and baseline.layers == draft.layers:
            return {**restore_revision(state, "unchanged_revision"), "critic_diagnostics": diagnostics}
        entries = [{"item_ids": list(draft.outfit.item_ids), "outfit": draft.outfit}]
        if baseline:
            entries.insert(0, {"item_ids": list(baseline.outfit.item_ids), "outfit": baseline.outfit})
        review_start = len(diagnostics)
        try:
            reviews = BatchOutfitReviewer(runtime, diagnostics, agent=AGENT_CRITIC).review(
                state, entries, state.get("user_intent"),
                phase="single_revision_comparison" if baseline else "single_candidate",
            )
        except (ValueError, LlmUnavailable, ContextLimitError) as error:
            reviews = None
            diagnostics.append({"status": "unavailable", "error_type": type(error).__name__})
        verified = (reviews is not None and len(reviews) == len(entries)
                    and all(entry.get("_review_fact_status") == "verified" for entry in entries))
        if baseline:
            cohorts = {entry.get("_critic_review_cohort") for entry in entries}
            if not verified or len(cohorts) != 1 or None in cohorts:
                return {**restore_revision(state, "comparison_unavailable"),
                        "critic_diagnostics": diagnostics}
            selected = revision_survivors(
                reviews, 1, state.get("evaluation_weights"),
                assessments=[entry["_review_assessment"] for entry in entries],
            )[0]
            selected_draft = baseline.updates()["working_draft"] if selected == 0 else draft
            version = baseline.version + selected
        else:
            selected, selected_draft, version = 0, draft, 1
        if not verified:
            review = ReviewResult(approved=False, issues=["审校未完成，不能判断搭配质量"],
                                  feedback="保留已通过客观校验的候选；本次未取得有效质量审校。")
            return {"critic_result": review,
                    "critic_assessment": review_assessment(review, protocol_valid=False).model_dump(),
                    "critic_evidence_summary": "", "reviewed_candidate": None,
                    "critic_diagnostics": diagnostics}
        checkpoint = CandidateVersion.capture(
            selected_draft, reviews[selected], entries[selected]["_review_assessment"],
            entries[selected].get("_review_evidence_summary", ""), version=version,
        )
        result = {**checkpoint.updates(), "critic_diagnostics": diagnostics}
        if baseline:
            result.update(revision_terminal=True, candidate_revision={
                "status": "selected_revision" if selected else "retained_original",
                "baseline_version": baseline.version, "selected_version": version,
                "compared_count": 2, "review_attempts": len(diagnostics) - review_start,
                "policy": "same_cohort_constraints_approval_score_original_on_tie",
            })
        return result

    return critic_node
