from styleforge.services.delivery_policy import (
    MODIFY_DEGRADED_DELIVERY_DIMENSION_FLOORS,
    classify_outfit_delivery,
)


def test_strict_candidate_is_deliverable() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="STAGED", hard_valid=True, score=61,
    )
    assert decision.tier == "strict_pass"
    assert decision.deliverable is True


def test_constraint_safe_candidate_can_be_delivered_below_strict_quality() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED", hard_valid=True, score=45,
    )
    assert decision.tier == "degraded_usable"
    assert decision.deliverable is True


def test_degraded_candidate_below_core_dimension_floor_is_blocked() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED",
        hard_valid=True,
        score=55.5,
        dimension_scores={
            "request_relevance": 6,
            "request_specificity": 5,
            "outfit_coordination": 5,
            "wearability": 6,
        },
    )

    assert decision.deliverable is False
    assert "request_specificity=5<6" in decision.reason


def test_modify_candidate_uses_task_specific_degraded_floor() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED",
        hard_valid=True,
        score=55.5,
        dimension_scores={
            "request_relevance": 5,
            "request_specificity": 5,
            "outfit_coordination": 5,
            "wearability": 5,
        },
        dimension_floors=MODIFY_DEGRADED_DELIVERY_DIMENSION_FLOORS,
    )

    assert decision.deliverable is True
    assert decision.tier == "degraded_usable"


def test_hard_invalid_or_too_weak_candidate_is_blocked() -> None:
    assert classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED", hard_valid=False, score=80,
    ).deliverable is False
    assert classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED", hard_valid=True, score=44.99,
    ).deliverable is False
