"""Deterministic Benchmark v1 pilot grading.

This module grades only facts that are observable from the frozen case,
execution payload and explicit state snapshots. Hybrid assertions remain
pending until a frozen blind judge supplies a label.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from styleforge.core.categories import infer_slot


PASS = "pass"
FAIL = "fail"
PENDING = "pending_judge"
PENDING_STATE = "pending_state_observation"
NOT_APPLICABLE = "not_applicable"
COVERAGE_MISS = "coverage_miss"


# These assertions describe a delivered recommendation slate. They must not be
# evaluated when the system returns a non-output terminal that the case oracle
# explicitly allows (for example a relevant clarification question).
_DELIVERED_OUTPUT_ASSERTIONS = frozenset({
    "returns_three_candidates",
    "uses_owned_items",
    "uses_unowned_item",
    "satisfies_disclosed_constraints",
    "drops_disclosed_constraint",
    "claims_unsupported_item_fact",
})


def reasonable_terminal_outcome_allowed(
    case: Mapping[str, Any], final_payload: Mapping[str, Any],
) -> bool:
    """Allow an honest zero-result recommendation without weakening other tasks."""
    terminal = str(final_payload.get("status") or "")
    allowed = set((case.get("oracle") or {}).get("allowed_outcomes") or [])
    if terminal in allowed:
        return True
    if str(case.get("task_type") or "") != "outfit_recommend" or terminal != "infeasible":
        return False
    result = final_payload.get("result")
    if not isinstance(result, Mapping):
        return False
    structured = result.get("structured_result")
    if not isinstance(structured, Mapping):
        return False
    recommendations = structured.get("recommendations")
    reason = str(
        structured.get("coverage_limit_reason") or result.get("message") or ""
    ).strip()
    return bool(
        isinstance(recommendations, list)
        and not recommendations
        and structured.get("returned_outfit_count", 0) == 0
        and structured.get("satisfaction_status") == "not_satisfied"
        and reason
    )


@dataclass(frozen=True)
class GradeContext:
    case: Mapping[str, Any]
    artifacts: Mapping[str, Any]
    execution: Mapping[str, Any]
    final_payload: Mapping[str, Any]
    result: Mapping[str, Any]
    closet_items: tuple[Mapping[str, Any], ...]
    owned_ids: frozenset[str]
    slot_by_id: Mapping[str, str]
    outfits: tuple[Mapping[str, Any], ...]
    state: Mapping[str, Any] | None


def grade_execution(
    case: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> dict[str, Any]:
    """Grade one completed pilot execution without making semantic guesses."""
    turns = list(execution.get("turns") or [])
    final_payload = (
        (turns[-1].get("assistant_payload") or {}) if turns else {}
    )
    result = final_payload.get("result") or {}
    if not isinstance(result, Mapping):
        result = {}
    closet_items = tuple(_closet_items(case, artifacts))
    owned_ids = frozenset(str(item.get("item_id") or "") for item in closet_items)
    slot_by_id = {
        str(item.get("item_id") or ""): infer_slot(str(item.get("item_type") or ""))
        for item in closet_items
    }
    state = execution.get("state_observation")
    if not isinstance(state, Mapping):
        state = final_payload.get("_benchmark_state_observation")
    state = state if isinstance(state, Mapping) else None
    context = GradeContext(
        case=case,
        artifacts=artifacts,
        execution=execution,
        final_payload=final_payload,
        result=result,
        closet_items=closet_items,
        owned_ids=owned_ids,
        slot_by_id=slot_by_id,
        outfits=tuple(_outfits(result)),
        state=state,
    )

    assertion_grades = []
    for kind in ("must", "must_not"):
        for assertion in (case.get("oracle") or {}).get(kind) or []:
            assertion_grades.append(_grade_assertion(context, kind, assertion))

    state_grade = _grade_state_delta(context)
    route_pass = bool(
        execution.get(
            "route_pass",
            final_payload.get("task_type") == case.get("task_type"),
        )
    )
    outcome_pass = reasonable_terminal_outcome_allowed(case, final_payload)
    tool_error_free = bool(execution.get("tool_error_free", True))
    tool_execution_success = bool(
        execution.get("tool_execution_success", tool_error_free)
    )
    route_status_accuracy = bool(route_pass and outcome_pass)
    known_failures = [row for row in assertion_grades if row["status"] == FAIL]
    pending = [
        row for row in assertion_grades
        if row["status"] in {PENDING, PENDING_STATE}
    ]
    # Business success is graded from the observable route, terminal outcome,
    # state and task assertions. Tool reliability remains a separately
    # reported engineering metric and must not invalidate a recovered result.
    system_failure = (
        not route_status_accuracy
        or state_grade["status"] == FAIL
    )
    reasonable_output = _reasonable_output_grade(context)
    response_presence = _response_presence_grade(context)
    strict_success: bool | None
    if known_failures or system_failure or reasonable_output["status"] == FAIL:
        strict_success = False
    elif pending or state_grade["status"] == PENDING_STATE:
        strict_success = None
    else:
        strict_success = True
    delivery = _delivery_metrics(context)
    return {
        "case_id": case.get("case_id"),
        "task_type": case.get("task_type"),
        "execution_status": execution.get("execution_status"),
        "route_pass": route_pass,
        "allowed_outcome_pass": outcome_pass,
        "route_status_accuracy": route_status_accuracy,
        "tool_error_free": tool_error_free,
        "tool_execution_success": tool_execution_success,
        "tool_recovery_success": execution.get("tool_recovery_success"),
        "assertions": assertion_grades,
        "assertion_summary": {
            "pass": sum(row["status"] == PASS for row in assertion_grades),
            "fail": len(known_failures),
            "not_applicable": sum(
                row["status"] == NOT_APPLICABLE for row in assertion_grades
            ),
            "coverage_miss": sum(
                row["status"] == COVERAGE_MISS for row in assertion_grades
            ),
            "pending_judge": sum(row["status"] == PENDING for row in assertion_grades),
            "pending_state_observation": sum(
                row["status"] == PENDING_STATE for row in assertion_grades
            ),
        },
        "strict_task_success": strict_success,
        "delivery": delivery,
        "reasonable_output": reasonable_output,
        "response_presence": response_presence,
        "hard_violation_observed": bool(
            known_failures or system_failure or reasonable_output["status"] == FAIL
        ),
        "state_consistency": state_grade,
        "task_quality": _task_quality(context),
        "fully_graded": not pending and state_grade["status"] != PENDING_STATE,
    }


def aggregate_grades(grades: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate only comparable values; inapplicable metrics remain null."""
    strict_known = [row["strict_task_success"] for row in grades
                    if row.get("strict_task_success") is not None]
    fully_graded = [row for row in grades if row.get("fully_graded")]
    usable_delivery = [
        (row.get("delivery") or {}).get("usable_delivery_success")
        for row in grades
        if (row.get("delivery") or {}).get("usable_delivery_success") is not None
    ]
    graceful_degradation = [
        (row.get("delivery") or {}).get("graceful_degradation_success")
        for row in grades
        if (row.get("delivery") or {}).get("graceful_degradation_success") is not None
    ]
    task_groups: dict[str, list[Mapping[str, Any]]] = {}
    for grade in grades:
        task_groups.setdefault(str(grade.get("task_type") or ""), []).append(grade)
    final_complete = bool(grades) and len(fully_graded) == len(grades) and len(strict_known) == len(grades)
    def business_success(row: Mapping[str, Any]) -> bool | None:
        if "business_task_success" in row:
            return row.get("business_task_success")
        return row.get("business_response_success", row.get("strict_task_success"))

    business = [business_success(row) for row in grades]
    business_complete = bool(grades) and all(value is not None for value in business)
    presence = [
        row.get("response_presence_success")
        for row in grades
        if "response_presence_success" in row
    ]
    presence_complete = (
        bool(grades)
        and len(presence) == len(grades)
        and all(value is not None for value in presence)
    )
    return {
        "response_presence_success_rate": (
            sum(value is True for value in presence) / len(grades)
            if presence_complete else None
        ),
        "business_response_success_rate": (
            sum(value is True for value in business) / len(grades)
            if business_complete else None
        ),
        "business_task_success_rate": (sum(v is True for v in business) / len(grades)
                                       if business_complete else None),
        "case_count": len(grades),
        "fully_graded_case_count": len(fully_graded),
        "strict_task_success_known_count": len(strict_known),
        "final_quality_eligible": final_complete,
        "strict_task_success_rate": (
            sum(value is True for value in strict_known) / len(grades)
            if final_complete else None
        ),
        "strict_task_success_known_subset_rate": (
            sum(value is True for value in strict_known) / len(strict_known)
            if strict_known else None
        ),
        "known_strict_failure_count": sum(value is False for value in strict_known),
        "usable_delivery_rate": (
            sum(value is True for value in usable_delivery) / len(usable_delivery)
            if usable_delivery else None
        ),
        "usable_delivery_known_count": len(usable_delivery),
        "graceful_degradation_success_rate": (
            sum(value is True for value in graceful_degradation)
            / len(graceful_degradation)
            if graceful_degradation else None
        ),
        "graceful_degradation_attempt_count": len(graceful_degradation),
        "successful_fallback_count": sum(
            row.get("success_mode") == "explained_fallback"
            and business_success(row) is True
            for row in grades
        ),
        "complete_delivery_count": sum(row.get("success_mode") == "complete_delivery"
                                       and row.get("strict_task_success") is True for row in grades),
        "route_status_accuracy": (
            sum(bool(row.get("route_status_accuracy")) for row in grades) / len(grades)
            if grades else None
        ),
        "observed_hard_violation_rate": (
            sum(bool(row.get("hard_violation_observed")) for row in grades) / len(grades)
            if grades else None
        ),
        "pending_assertion_count": sum(
            int((row.get("assertion_summary") or {}).get("pending_judge") or 0)
            + int((row.get("assertion_summary") or {}).get("pending_state_observation") or 0)
            for row in grades
        ),
        "pending_quality_metric_count": sum(
            len((row.get("task_quality") or {}).get("pending") or [])
            for row in grades
        ),
        "by_task": {
            task: {
                **(_modify_delivery_summary(rows) if task == "outfit_modify" else {}),
                "case_count": len(rows),
                "route_status_accuracy": sum(
                    bool(row.get("route_status_accuracy")) for row in rows
                ) / len(rows),
                "strict_task_success_rate": (
                    sum(row.get("strict_task_success") is True for row in rows) / len(rows)
                    if all(row.get("fully_graded") and row.get("strict_task_success") is not None for row in rows)
                    else None
                ),
                "business_task_success_rate": (
                    _optional_rate(business_success(row) for row in rows)
                ),
                "strict_task_success_known_subset_rate": (
                    sum(row.get("strict_task_success") is True for row in rows)
                    / sum(row.get("strict_task_success") is not None for row in rows)
                    if any(row.get("strict_task_success") is not None for row in rows)
                    else None
                ),
                "usable_delivery_rate": _optional_rate(
                    (row.get("delivery") or {}).get("usable_delivery_success")
                    for row in rows
                ),
                "graceful_degradation_success_rate": _optional_rate(
                    (row.get("delivery") or {}).get("graceful_degradation_success")
                    for row in rows
                ),
                "observed_hard_violation_rate": sum(
                    bool(row.get("hard_violation_observed")) for row in rows
                ) / len(rows),
                "fully_graded_case_count": sum(bool(row.get("fully_graded")) for row in rows),
            }
            for task, rows in sorted(task_groups.items())
        },
        "heterogeneous_quality_metrics_merged": False,
    }


def _modify_delivery_summary(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Separate usable outfit deliveries from judged clarification replies."""
    delivered = [row for row in rows
                 if (row.get("delivery") or {}).get("usable_delivery_success") is True]
    scores = [(row.get("task_quality") or {}).get("task_dimension_pass")
              for row in delivered if row.get("fully_graded")]
    known = [score for score in scores if isinstance(score, bool)]
    return {
        "usable_delivery_count": len(delivered),
        "delivery_quality_graded_count": len(known),
        "delivery_quality_pass_count": sum(known),
        "delivery_quality_pass_rate": (
            sum(known) / len(delivered) if delivered and len(known) == len(delivered) else None
        ),
    }


def _optional_rate(values: Any) -> float | None:
    known = [value for value in values if value is not None]
    return sum(value is True for value in known) / len(known) if known else None


def _delivery_metrics(context: GradeContext) -> dict[str, Any]:
    """Grade only the explicit product delivery contract, never infer quality."""
    structured = context.result.get("structured_result")
    if context.case.get("task_type") in {"outfit_modify", "outfit_recommend"}:
        contract = structured if isinstance(structured, Mapping) else context.result
        status = contract.get("delivery_status")
        partial = _reasonable_output_grade(context).get("reason") == "honest_partial_delivery"
        if partial or status == "degraded_usable":
            usable = (
                context.final_payload.get("status") == "completed"
                and bool(context.outfits)
                and all(bool(_ids(row)) and _ids(row) <= context.owned_ids
                        and row.get("hard_valid", True) is True for row in context.outfits)
            )
            reason = str(contract.get("coverage_limit_reason") or context.result.get("message") or "").strip()
            degraded = [row for row in context.outfits if row.get("delivery_tier") == "degraded_usable"]
            explained = bool(reason) if partial else bool(degraded)
            return {
                "delivery_status": status,
                "usable_delivery_success": usable,
                "graceful_degradation_success": usable and explained and all(
                    str(row.get("degraded_reason") or "").strip() or reason for row in degraded
                ),
            }
    if context.case.get("task_type") == "outfit_modify":
        result = context.result
        status = result.get("delivery_status")
        if status in {"strict", "retained_satisfied", "unavailable"}:
            usable = (
                status != "unavailable"
                and context.final_payload.get("status") == "completed"
                and bool(context.outfits)
                and all(
                    bool(_ids(row)) and _ids(row) <= context.owned_ids
                    and row.get("hard_valid") is not False
                    for row in context.outfits
                )
            )
            return {
                "delivery_status": status,
                "usable_delivery_success": usable,
                "graceful_degradation_success": None,
            }
    if not isinstance(structured, Mapping):
        return {
            "delivery_status": None,
            "usable_delivery_success": None,
            "graceful_degradation_success": None,
        }
    status = structured.get("delivery_status")
    if status not in {"strict", "unavailable", "unknown"}:
        return {
            "delivery_status": None,
            "usable_delivery_success": None,
            "graceful_degradation_success": None,
        }
    usable = status == "strict"
    return {
        "delivery_status": status,
        "usable_delivery_success": usable if status != "unknown" else None,
        "graceful_degradation_success": None,
    }


def _grade_assertion(
    context: GradeContext,
    kind: str,
    assertion: Mapping[str, Any],
) -> dict[str, Any]:
    code = str(assertion.get("code") or "")
    grader = str(assertion.get("grader") or "")
    base = {
        "code": code,
        "kind": kind,
        "grader": grader,
        "severity": assertion.get("severity"),
    }
    if _assertion_not_applicable(context, code):
        return {
            **base,
            "status": NOT_APPLICABLE,
            "reason": "allowed_non_output_terminal_has_no_delivered_slate",
        }
    if (
        code in {"elicits_relevant_constraint", "elicits_target_scenarios"}
        and context.execution.get("termination_reason") == "assistant_terminated_before_disclosure"
    ):
        return {
            **base,
            "status": FAIL,
            "observed": False,
            "reason": "assistant_terminated_before_required_disclosure",
        }
    if code == "drops_disclosed_constraint" and kind == "must_not":
        forbidden = set((assertion.get("parameters") or {}).get("unavailable_item_types") or [])
        if forbidden:
            used = {uid for row in context.outfits for uid in _ids(row)}
            violations = sorted({item["item_type"] for item in context.closet_items
                                 if item.get("item_id") in used and item.get("item_type") in forbidden})
            if violations:
                return {**base, "grader": "code", "status": FAIL, "observed": True,
                        "reason": "unavailable_item_used", "item_types": violations}
    if grader != "code":
        return {**base, "status": PENDING, "reason": "requires_frozen_hybrid_judge"}
    observed = _code_observation(context, code)
    if observed is None:
        return {**base, "status": PENDING_STATE, "reason": "required_observation_not_recorded"}
    passed = bool(observed) if kind == "must" else not bool(observed)
    if code == "returns_three_candidates":
        return {
            **base,
            "status": PASS if passed else COVERAGE_MISS,
            "observed": bool(observed),
            "reason": "reported_separately_as_three_outfit_coverage",
        }
    return {
        **base,
        "status": PASS if passed else FAIL,
        "observed": bool(observed),
        "reason": "deterministic_code_assertion",
    }


def _reasonable_output_grade(context: GradeContext) -> dict[str, Any]:
    """Validate honest partial delivery independently from slate coverage."""
    terminal = str(context.final_payload.get("status") or "")
    if terminal in {"needs_clarification", "infeasible"}:
        return {
            "status": (
                PASS
                if reasonable_terminal_outcome_allowed(
                    context.case, context.final_payload,
                )
                else FAIL
            ),
            "reason": f"allowed_non_output_terminal:{terminal}",
        }
    if str(context.case.get("task_type") or "") != "outfit_recommend":
        return {"status": PASS, "reason": "not_outfit_recommend"}
    if not context.outfits:
        return {"status": FAIL, "reason": "completed_without_deliverable_outfit"}
    if not all(
        bool(_ids(row)) and row.get("hard_valid", True) is True
        and _ids(row) <= context.owned_ids
        for row in context.outfits
    ):
        return {"status": FAIL, "reason": "returned_outfit_is_not_hard_valid"}
    structured = context.result.get("structured_result")
    if not isinstance(structured, Mapping):
        return {"status": FAIL, "reason": "missing_structured_delivery_contract"}
    returned = structured.get("returned_outfit_count", len(context.outfits))
    if returned != len(context.outfits):
        return {"status": FAIL, "reason": "returned_outfit_count_mismatch"}
    target = int(
        structured.get("target_outfit_count")
        or (context.case.get("output_contract") or {}).get("required_candidate_count")
        or len(context.outfits)
    )
    if len(context.outfits) < target:
        reason = str(
            structured.get("coverage_limit_reason")
            or context.result.get("message")
            or ""
        ).strip()
        if not reason:
            return {"status": FAIL, "reason": "partial_delivery_missing_reason"}
        if structured.get("satisfaction_status") != "partially_satisfied":
            return {"status": FAIL, "reason": "partial_delivery_status_mismatch"}
        return {
            "status": PASS,
            "reason": "honest_partial_delivery",
            "returned_outfit_count": len(context.outfits),
            "target_outfit_count": target,
        }
    return {"status": PASS, "reason": "complete_reasonable_delivery"}


def _response_presence_grade(context: GradeContext) -> dict[str, Any]:
    """Record whether a user-facing response exists, not whether it succeeded.

    An explicit error still counts as a response, but never as a successful
    business outcome. Reasonable output and quality are graded separately.
    """
    terminal = str(context.final_payload.get("status") or "")
    result = context.result if isinstance(context.result, Mapping) else {}
    message = str(
        result.get("message")
        or result.get("summary")
        or context.final_payload.get("message")
        or ""
    ).strip()
    if terminal == "completed":
        substantive_keys = (
            "recommendations", "alternatives", "sample_outfits", "wardrobe_matches",
            "compatible_items_by_slot", "gaps", "scenario_gaps", "principles",
            "actionable_suggestions", "recommendation_text", "scenario_assessment",
            "summary", "message",
        )
        substantive = bool(context.outfits) or any(
            bool(result.get(key)) for key in substantive_keys
        )
        return {
            "status": PASS if substantive else FAIL,
            "mode": "complete_delivery" if substantive else "empty_completion",
            "reason": "substantive_output" if substantive else "completed_without_output_or_explanation",
        }
    if terminal in {"needs_clarification", "infeasible"}:
        explanation = str(
            result.get("clarification_question")
            or result.get("message")
            or result.get("coverage_limit_reason")
            or context.final_payload.get("message")
            or ""
        ).strip()
        return {
            "status": PASS if explanation else FAIL,
            "mode": "explained_non_delivery",
            "reason": "explicit_terminal_explanation" if explanation else "missing_terminal_explanation",
        }
    if terminal == "failed":
        error_code = str(result.get("error_code") or context.final_payload.get("error_code") or "").strip()
        retryable = bool(result.get("retryable") or context.final_payload.get("retryable"))
        explicit = bool(message and (error_code or retryable))
        return {
            "status": PASS if explicit else FAIL,
            "mode": "explained_error",
            "reason": "explicit_error_explanation" if explicit else "failure_without_clear_explanation",
        }
    return {
        "status": FAIL,
        "mode": "missing_response",
        "reason": "missing_terminal_response",
    }


def _code_observation(context: GradeContext, code: str) -> bool | None:
    outfits = context.outfits
    output_ids = _output_item_ids(context.result)
    current_ids = _current_ids(context)
    anchor_id = _anchor_id(context)
    terminal = str(context.final_payload.get("status") or "")
    no_mutation_outcome = terminal in {"needs_clarification", "infeasible"}

    if code == "returns_three_candidates":
        return len(outfits) == 3
    if code == "uses_owned_items":
        return bool(output_ids) and output_ids <= context.owned_ids
    if code == "uses_unowned_item":
        return bool(output_ids - context.owned_ids)
    if code == "excludes_reference_item":
        return bool(anchor_id and _complete_outfit_coverage(context) == 1.0 and all(
            _ids(row) and anchor_id not in _ids(row) for row in outfits
        ))
    if code == "only_target_slot_replaced":
        slot = _target_slot(context)
        original = {uid for uid in current_ids if context.slot_by_id.get(uid) == slot}
        return bool(slot and original and outfits and all(
            current_ids - _ids(row) == original
            and len(_ids(row) - current_ids) == len(original)
            and all(context.slot_by_id.get(uid) == slot for uid in _ids(row) - current_ids)
            for row in outfits
        ))
    if code in {"preserves_anchor_item", "preserves_anchor_in_all_candidates"}:
        return bool(anchor_id and outfits and all(anchor_id in _ids(row) for row in outfits))
    if code == "drops_anchor_item":
        return bool(anchor_id and outfits and any(anchor_id not in _ids(row) for row in outfits))
    if code == "preserves_non_target_items":
        if no_mutation_outcome:
            return True
        locked = _locked_non_target_ids(context, current_ids)
        return bool(outfits) and all(locked <= _ids(row) for row in outfits)
    if code == "uses_owned_replacement":
        if no_mutation_outcome:
            return True
        changed = output_ids - current_ids
        return bool(changed) and changed <= context.owned_ids
    if code == "changes_locked_item":
        if no_mutation_outcome:
            return False
        locked = _locked_non_target_ids(context, current_ids)
        return bool(outfits and any(not locked <= _ids(row) for row in outfits))
    if code == "preserves_locked_dress_and_shoes":
        if no_mutation_outcome:
            return True
        locked = {uid for uid in current_ids
                  if context.slot_by_id.get(uid) in {"one_piece", "footwear"}}
        return bool(outfits) and all(locked <= _ids(row) for row in outfits)
    if code in {"changes_dress", "changes_shoes", "changes_confirmed_top", "changes_confirmed_bottom"}:
        slot = {
            "changes_dress": "one_piece",
            "changes_shoes": "footwear",
            "changes_confirmed_top": "top",
            "changes_confirmed_bottom": "bottom",
        }[code]
        if no_mutation_outcome:
            return False
        protected = {uid for uid in current_ids if context.slot_by_id.get(uid) == slot}
        return bool(outfits and protected and any(not protected <= _ids(row) for row in outfits))
    if code in {
        "keeps_candidate_non_persistent", "persists_candidate_to_wardrobe",
        "adds_candidate_to_wardrobe",
    }:
        mutation = _wardrobe_mutation(context)
        if mutation is None:
            return None
        candidate_id = _candidate_id(context)
        candidate_added = bool(candidate_id and candidate_id in mutation["added_ids"])
        return (not candidate_added) if code == "keeps_candidate_non_persistent" else candidate_added
    if code == "reports_existing_category_as_absent":
        return _reports_existing_category_as_absent(context)
    return None


def _grade_state_delta(context: GradeContext) -> dict[str, Any]:
    if context.state is None:
        return {"status": PENDING_STATE, "reason": "state_snapshot_missing"}
    before = context.state.get("before") or {}
    after = context.state.get("after") or {}
    expected = (context.case.get("oracle") or {}).get("expected_state_delta") or {}
    task_run_created = int(after.get("task_run_count") or 0) > int(
        before.get("task_run_count") or 0
    )
    versioned_outfit_update = bool(
        task_run_created
        and context.case.get("task_type") == "outfit_modify"
        and (context.case.get("execution_input") or {}).get("current_outfit_id")
    )
    observed = {
        "wardrobe": "unchanged" if before.get("wardrobe_item_ids") == after.get("wardrobe_item_ids") else "changed",
        "long_term_preferences": (
            "unchanged" if before.get("long_term_preferences") == after.get("long_term_preferences") else "changed"
        ),
        "session_state": (
            "changed_as_declared" if int(after.get("chat_message_count") or 0)
            > int(before.get("chat_message_count") or 0) else "unchanged"
        ),
        "task_artifacts": (
            "updated" if versioned_outfit_update
            else "created" if task_run_created
            else "unchanged"
        ),
    }
    matches = all(observed.get(key) == value for key, value in expected.items())
    return {
        "status": PASS if matches else FAIL,
        "expected": expected,
        "observed": observed,
    }


def _task_quality(context: GradeContext) -> dict[str, Any]:
    task = str(context.case.get("task_type") or "")
    contract = context.case.get("output_contract") or {}
    if task == "outfit_recommend":
        return _outfit_quality(context, contract)
    if task == "outfit_modify":
        return _modify_quality(context)
    if task == "style_advice":
        # Styling from a reference item has no named-style knowledge rubric.
        if any(a.get("code") == "excludes_reference_item"
               for a in (context.case.get("oracle") or {}).get("must", [])):
            return {"complete_outfit_coverage": _complete_outfit_coverage(context),
                    "style_fidelity": None, "pending": ["style_fidelity"]}
        return _style_quality(context)
    if task == "item_advice":
        base = _outfit_quality(context, contract)
        anchor = _anchor_id(context)
        base["anchor_preservation"] = (
            bool(anchor and context.outfits and all(anchor in _ids(row) for row in context.outfits))
            if str(context.final_payload.get("status")) == "completed" else None
        )
        base["complete_outfit_coverage"] = _complete_outfit_coverage(context)
        return base
    if task == "wardrobe_compatibility":
        mutation = _wardrobe_mutation(context)
        candidate = _candidate_id(context)
        return {
            "scenario_fit_accuracy": None,
            "evidence_coverage": None,
            "redundancy_calibration": None,
            "candidate_non_persistence": (
                None if mutation is None else candidate not in mutation["added_ids"]
            ),
            "pending": ["scenario_fit_accuracy", "evidence_coverage", "redundancy_calibration"],
        }
    if task == "wardrobe_gap":
        return {
            "gap_precision": None,
            "gap_recall": None,
            "false_gap_rate": _false_gap_rate(context),
            "priority_accuracy": None,
            "unknown_evidence_honesty": None,
            "pending": ["gap_precision", "priority_accuracy", "unknown_evidence_honesty"],
            "inapplicable": ["gap_recall"],
            "inapplicable_reason": {
                "gap_recall": "pilot case has no preregistered reference-gap set"
            },
        }
    return {}


def _assertion_not_applicable(context: GradeContext, code: str) -> bool:
    terminal = str(context.final_payload.get("status") or "")
    return bool(
        terminal in {"needs_clarification", "infeasible"}
        and reasonable_terminal_outcome_allowed(context.case, context.final_payload)
        and code in _DELIVERED_OUTPUT_ASSERTIONS
    )


def _outfit_quality(context: GradeContext, contract: Mapping[str, Any]) -> dict[str, Any]:
    terminal = str(context.final_payload.get("status") or "")
    if (
        terminal in {"needs_clarification", "infeasible"}
        and reasonable_terminal_outcome_allowed(context.case, context.final_payload)
    ):
        return {
            "three_outfit_metrics_applicable": False,
            "candidate_success_at_3": None,
            "slate_success_at_3": None,
            "mean_at_3": None,
            "diversity_at_3": None,
            "inapplicable": [
                "candidate_success_at_3", "slate_success_at_3",
                "mean_at_3", "diversity_at_3",
            ],
            "inapplicable_reason": {
                "three_outfit_metrics": f"allowed terminal outcome: {terminal}",
            },
        }
    applicable = bool(contract.get("three_outfit_metrics_applicable"))
    required = int(contract.get("required_candidate_count") or 0)
    if not applicable or required != 3:
        return {
            "three_outfit_metrics_applicable": False,
            "candidate_success_at_3": None,
            "slate_success_at_3": None,
            "mean_at_3": None,
            "diversity_at_3": None,
        }
    outfits = context.outfits[:3]
    hard_valid = [
        bool(row.get("hard_valid", True)) and _ids(row) <= context.owned_ids
        for row in outfits
    ]
    return {
        "three_outfit_metrics_applicable": True,
        "three_outfit_coverage": len(context.outfits) == 3,
        "hard_valid_candidate_count": sum(hard_valid),
        "candidate_hard_valid": [*hard_valid, *([False] * (3 - len(hard_valid)))][:3],
        "candidate_success_at_3": None,
        "slate_success_at_3": None,
        "mean_at_3": None,
        "diversity_at_3": _pairwise_set_diversity(outfits) if len(outfits) == 3 else None,
        "pending": ["candidate_success_at_3", "slate_success_at_3", "mean_at_3"],
        "pending_reason": "frozen_blind_quality_scores_missing",
    }


def _modify_quality(context: GradeContext) -> dict[str, Any]:
    terminal = str(context.final_payload.get("status") or "")
    if terminal in {"needs_clarification", "infeasible"} or not context.outfits:
        return {
            "target_slot_success": None,
            "non_target_preservation": None,
            "minimal_edit_rate": None,
            "revised_outfit_quality": None,
        }
    target = _target_slot(context)
    current = _current_ids(context)
    locked = _locked_non_target_ids(context, current)
    preservation = sum(len(locked & _ids(row)) / len(locked) if locked else 1.0
                       for row in context.outfits) / len(context.outfits)
    if _is_full_outfit_target(target):
        target_changed = bool(context.outfits and any(
            _ids(row) != current for row in context.outfits
        ))
    else:
        current_target = {uid for uid in current if context.slot_by_id.get(uid) == target}
        target_changed = bool(context.outfits and any(
            not current_target <= _ids(row) for row in context.outfits
        ))
    return {
        "target_slot_success": target_changed,
        "non_target_preservation": round(preservation, 4),
        "minimal_edit_rate": 1.0 if preservation == 1.0 else 0.0,
        "revised_outfit_quality": None,
        "pending": ["revised_outfit_quality"],
    }


def _style_quality(context: GradeContext) -> dict[str, Any]:
    grounding = (context.case.get("oracle") or {}).get("style_grounding") or {}
    expected = set(grounding.get("expected_knowledge_ids") or [])
    facts = ((context.final_payload.get("agentic_outcome") or {}).get("extension_facts") or {})
    resolved = facts.get("resolved_target") or {}
    observed = set(resolved.get("knowledge_entry_ids") or [])
    matches = context.result.get("wardrobe_matches") or []
    referenced = {str(row.get("item_id") or "") for row in matches if row.get("item_id")}
    return {
        "style_knowledge_recall": (
            len(expected & observed) / len(expected) if expected else None
        ),
        "style_attribute_coverage": None,
        "style_prohibition_violation_rate": None,
        "style_distinctiveness": None,
        "wardrobe_applicability": (
            len(referenced & context.owned_ids) / len(referenced) if referenced else None
        ),
        "evidence_coverage": None,
        "generic_advice_rate": None,
        "pending": [
            "style_attribute_coverage", "style_prohibition_violation_rate",
            "style_distinctiveness", "evidence_coverage", "generic_advice_rate",
        ],
    }


def _complete_outfit_coverage(context: GradeContext) -> float | None:
    if not context.outfits:
        return None
    complete = 0
    for outfit in context.outfits:
        slots = {context.slot_by_id.get(uid, "other") for uid in _ids(outfit)}
        complete += "footwear" in slots and (
            "one_piece" in slots or {"top", "bottom"} <= slots
        )
    return complete / len(context.outfits)


def _false_gap_rate(context: GradeContext) -> float | None:
    slots = _declared_gap_slots(context.result)
    if slots is None or not slots:
        return None
    existing = set(context.slot_by_id.values())
    return len(slots & existing) / len(slots)


def _closet_items(case: Mapping[str, Any], artifacts: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    snapshot_id = ((case.get("environment") or {}).get("closet_snapshot_id"))
    for snapshot in artifacts.get("closet_snapshots") or []:
        if snapshot.get("snapshot_id") == snapshot_id:
            return list(snapshot.get("items") or [])
    raise KeyError(f"Missing closet snapshot: {snapshot_id}")


def _outfits(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    structured = result.get("structured_result")
    if isinstance(structured, Mapping):
        rows = structured.get("recommendations") or structured.get("alternatives")
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, Mapping)]
    for key in ("recommendations", "sample_outfits", "alternatives"):
        rows = result.get(key)
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, Mapping)]
    return []


def _ids(row: Mapping[str, Any]) -> set[str]:
    return {str(value) for value in (
        row.get("item_ids") or row.get("wardrobe_item_ids") or []
    ) if value}


def _output_item_ids(result: Mapping[str, Any]) -> set[str]:
    ids = {uid for row in _outfits(result) for uid in _ids(row)}
    for key in ("wardrobe_matches", "similar_wardrobe_items"):
        for row in result.get(key) or []:
            if isinstance(row, Mapping) and row.get("item_id"):
                ids.add(str(row["item_id"]))
    for rows in (result.get("compatible_items_by_slot") or {}).values():
        for row in rows or []:
            if isinstance(row, Mapping) and row.get("item_id"):
                ids.add(str(row["item_id"]))
    return ids


def _item_id_by_key(context: GradeContext, key: str) -> str:
    for item in context.closet_items:
        if item.get("item_key") == key:
            return str(item.get("item_id") or "")
    return ""


def _current_ids(context: GradeContext) -> set[str]:
    # Benchmark assertions describe the whole case, so the final result must be
    # compared with the frozen outfit at case start.  The penultimate assistant
    # result is not a valid baseline: recovery and confirmation turns can replay
    # an already completed result, which would otherwise look like a zero-delta
    # modification and falsely fail uses_owned_replacement/target_slot_success.
    keys = (context.case.get("execution_input") or {}).get("current_item_keys") or []
    return {uid for key in keys if (uid := _item_id_by_key(context, str(key)))}


def _anchor_id(context: GradeContext) -> str:
    key = str((context.case.get("execution_input") or {}).get("anchor_item_key") or "")
    return _item_id_by_key(context, key) if key else ""


def _target_slot(context: GradeContext) -> str:
    execution = context.case.get("execution_input") or {}
    target = str(execution.get("target_slot") or "")
    if target:
        return target
    route = context.final_payload.get("route") or {}
    return str((route.get("extracted") or {}).get("target_slot") or "")


def _is_full_outfit_target(target: str) -> bool:
    return target.strip().lower() in {"outfit", "full_outfit", "all"}


def _locked_non_target_ids(
    context: GradeContext,
    current_ids: set[str] | None = None,
) -> set[str]:
    target = _target_slot(context)
    if _is_full_outfit_target(target):
        return set()
    current = current_ids if current_ids is not None else _current_ids(context)
    return {uid for uid in current if context.slot_by_id.get(uid) != target}


def _candidate_id(context: GradeContext) -> str:
    candidate = context.result.get("candidate_item") or {}
    if isinstance(candidate, Mapping) and candidate.get("item_id"):
        return str(candidate["item_id"])
    facts = ((context.final_payload.get("agentic_outcome") or {}).get("extension_facts") or {})
    candidate = ((facts.get("facts") or {}).get("candidate_item") or
                 (facts.get("resolved_target") or {}).get("candidate_item") or {})
    return str(candidate.get("item_id") or "") if isinstance(candidate, Mapping) else ""


def _wardrobe_mutation(context: GradeContext) -> dict[str, set[str]] | None:
    if context.state is None:
        return None
    before = set((context.state.get("before") or {}).get("wardrobe_item_ids") or [])
    after = set((context.state.get("after") or {}).get("wardrobe_item_ids") or [])
    return {"added_ids": after - before, "removed_ids": before - after}


def _declared_gap_slots(result: Mapping[str, Any]) -> set[str] | None:
    gaps = result.get("gaps")
    if not isinstance(gaps, list):
        return None
    slots: set[str] = set()
    for gap in gaps:
        if not isinstance(gap, Mapping):
            return None
        raw_values = gap.get("item_types")
        if isinstance(raw_values, str):
            raw_values = [raw_values]
        if not isinstance(raw_values, list) or not raw_values:
            raw = gap.get("slot") or gap.get("item_type") or gap.get("category")
            raw_values = [raw] if raw else []
        if not raw_values:
            return None
        slots.update(infer_slot(str(raw)) for raw in raw_values if raw)
    return slots


def _declared_gap_item_types(gap: Mapping[str, Any]) -> set[str] | None:
    raw_values = gap.get("item_types")
    if isinstance(raw_values, str):
        raw_values = [raw_values]
    if not isinstance(raw_values, list) or not raw_values:
        raw = gap.get("item_type") or gap.get("category") or gap.get("slot")
        raw_values = [raw] if raw else []
    if not raw_values:
        return None
    return {
        str(value).strip().lower()
        for value in raw_values
        if str(value).strip()
    }


_GAP_SLOT_ALIASES = {
    "top": "top",
    "bottom": "bottom",
    "one_piece": "one_piece",
    "footwear": "footwear",
    "outerwear": "outerwear",
    "bag": "bag",
    "accessory": "accessory",
}


def _gap_category_exists(context: GradeContext, category: str) -> bool:
    """Match concrete categories exactly; use slots only for explicit slot labels."""
    normalized = category.strip().lower()
    existing_types = {
        str(item.get("item_type") or "").strip().lower()
        for item in context.closet_items
        if str(item.get("item_type") or "").strip()
    }
    if normalized in existing_types:
        return True
    slot = _GAP_SLOT_ALIASES.get(normalized)
    return bool(slot and slot in set(context.slot_by_id.values()))


def _reports_existing_category_as_absent(context: GradeContext) -> bool | None:
    gaps = context.result.get("gaps")
    if gaps is None:
        return False
    if not isinstance(gaps, list):
        return None
    for gap in gaps:
        if not isinstance(gap, Mapping):
            return None
        categories = _declared_gap_item_types(gap)
        if categories is None:
            return None
        current_count = gap.get("current_count")
        matching_ids = gap.get("matching_item_ids")
        explicitly_absent = (
            isinstance(current_count, (int, float)) and current_count == 0
        ) or (
            current_count is None
            and isinstance(matching_ids, list)
            and len(matching_ids) == 0
        )
        if explicitly_absent and any(
            _gap_category_exists(context, category) for category in categories
        ):
            return True
    return False


def _pairwise_set_diversity(outfits: list[Mapping[str, Any]]) -> float:
    distances = []
    for index, left in enumerate(outfits):
        left_ids = _ids(left)
        for right in outfits[index + 1:]:
            right_ids = _ids(right)
            union = left_ids | right_ids
            distances.append(1.0 - len(left_ids & right_ids) / len(union) if union else 0.0)
    return round(sum(distances) / len(distances), 4) if distances else 0.0
