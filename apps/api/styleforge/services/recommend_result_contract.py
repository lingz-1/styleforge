"""Canonical response contract for outfit recommendation results."""

from __future__ import annotations

from typing import Any, Final


OUTFIT_RECOMMEND_RESULT_SCHEMA: Final = "styleforge.outfit-recommend-result.v1"


def normalize_outfit_recommend_result(
    result: dict[str, Any],
    *,
    run_id: str,
    status: str | None = None,
    target_outfit_count: int | None = None,
) -> dict[str, Any]:
    """Return one versioned result shape for every recommendation engine.

    ``structured_result.recommendations`` is canonical. The flat
    ``recommendations`` field remains as a deprecated compatibility alias so
    existing clients and persisted-session readers continue to work during the
    migration. If both forms are present, the canonical structured form wins.
    """
    payload = dict(result)
    structured_source = payload.get("structured_result")
    structured = (
        dict(structured_source) if isinstance(structured_source, dict) else {}
    )

    recommendations = structured.get("recommendations")
    if not isinstance(recommendations, list):
        recommendations = payload.get("recommendations")
    if not isinstance(recommendations, list):
        recommendations = []

    resolved_status = str(
        status
        or payload.get("status")
        or structured.get("status")
        or "infeasible"
    )
    resolved_target = int(
        structured.get("target_outfit_count")
        or target_outfit_count
        or max(1, len(recommendations))
    )
    verified_sets = {
        tuple(sorted(str(value) for value in recommendation.get("item_ids") or ()))
        for recommendation in recommendations
        if isinstance(recommendation, dict)
        and recommendation.get("acceptance_status") != "DEGRADED_ACCEPTED"
    }
    verified_sets.discard(())
    usable_sets = {
        tuple(sorted(str(value) for value in recommendation.get("item_ids") or ()))
        for recommendation in recommendations
        if isinstance(recommendation, dict)
        and recommendation.get("hard_valid") is not False
        and recommendation.get("delivery_tier") != "blocked"
    }
    usable_sets.discard(())
    available_count = structured.get("available_outfit_count")
    if not isinstance(available_count, int):
        available_count = len(verified_sets)
    usable_count = structured.get("usable_outfit_count")
    if not isinstance(usable_count, int):
        usable_count = len(usable_sets)
    if resolved_status == "needs_clarification":
        inferred_satisfaction = "unknown"
    elif available_count >= resolved_target:
        inferred_satisfaction = "fully_satisfied"
    elif usable_count > 0:
        inferred_satisfaction = "partially_satisfied"
    else:
        inferred_satisfaction = "not_satisfied"
    if resolved_status == "needs_clarification":
        inferred_delivery = "unknown"
    elif available_count >= resolved_target:
        inferred_delivery = "strict"
    elif usable_count > 0:
        inferred_delivery = "degraded_usable"
    else:
        inferred_delivery = "unavailable"
    unmet_constraints = structured.get("unmet_constraints")
    if not isinstance(unmet_constraints, list):
        unmet_constraints = []
    coverage_limit_reason = str(
        structured.get("coverage_limit_reason") or ""
    ).strip()
    if usable_count < resolved_target and not coverage_limit_reason:
        if usable_count:
            coverage_limit_reason = (
                f"当前衣橱仅找到 {usable_count} 套可交付方案，"
                f"少于期望的 {resolved_target} 套；"
                "未使用重复或未通过约束校验的候选凑数。"
            )
        elif resolved_status not in {"needs_clarification", "failed"}:
            coverage_limit_reason = (
                "当前衣橱没有找到满足核心约束且达到最低可用质量的方案。"
            )
    structured.update(
        {
            "run_id": run_id,
            "status": resolved_status,
            "recommendations": recommendations,
            "satisfaction_status": str(
                structured.get("satisfaction_status") or inferred_satisfaction
            ),
            "delivery_status": str(
                structured.get("delivery_status") or inferred_delivery
            ),
            "target_outfit_count": resolved_target,
            "available_outfit_count": available_count,
            "usable_outfit_count": usable_count,
            "returned_outfit_count": len(recommendations),
            "unmet_constraints": unmet_constraints,
            "coverage_limit_reason": coverage_limit_reason,
        }
    )

    payload.update(
        {
            "schema_version": OUTFIT_RECOMMEND_RESULT_SCHEMA,
            "run_id": run_id,
            "status": resolved_status,
            "structured_result": structured,
            # Deprecated compatibility alias. Remove only in a future major
            # contract version after all clients and stored sessions migrate.
            "recommendations": recommendations,
        }
    )
    return payload
