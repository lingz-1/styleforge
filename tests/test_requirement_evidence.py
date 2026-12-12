from dataclasses import replace

from styleforge.services.requirement_evidence import (
    build_candidate_evidence_matrix,
    select_product_evidence_candidates,
)
from styleforge.orchestration.semantic_constraints import product_verification_issues
from tests.helpers import make_item


def _goal(**overrides):
    value = {
        "slot": "footwear",
        "source_text": "适合长时间步行",
        "goal": "鞋履具有可验证的缓震或支撑",
        "priority": "required",
        "evidence_basis": "product_verification",
        "verification_terms": ["cushioned", "arch support"],
    }
    value.update(overrides)
    return value


def test_catalog_description_creates_frozen_supported_evidence():
    shoe = make_item(
        "shoe-1", "shoes", "Leather Oxford", description="Lace-up shoe with a cushioned insole."
    )

    matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[shoe],
        fit_goals=[_goal()],
        requirements=["城市旅行，需要适合长时间步行", "适合长时间步行"],
    )

    row = matrix.rows[0]
    assert row.requirement_index == 1
    assert row.status == "supported"
    assert row.item_ids == ("shoe-1",)
    assert row.evidence[0].source == "catalog_description"
    assert row.evidence[0].matched_term == "cushioned"


def test_standing_comfort_requires_multiple_independent_strong_concepts():
    lightly_padded = make_item(
        "padded",
        "shoes",
        "Faux Suede Loafers",
        description="Lightly padded insole. Stacked heel.",
    )
    supported = make_item(
        "supported",
        "shoes",
        "Air Cushion Trainer",
        description="Comfortable shoe with performance cushioning and targeted support.",
    )
    goal = _goal(
        source_text="鞋一定要适合久站",
        goal="鞋适合连续站立两小时",
        capability="comfort",
        verification_terms=["comfortable", "cushioning", "support", "padded", "insole"],
    )

    selection = select_product_evidence_candidates(
        items=[lightly_padded, supported],
        fit_goals=[goal],
    )
    weak_matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[lightly_padded],
        fit_goals=[goal],
        requirements=["鞋一定要适合久站"],
    )
    strong_matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[supported],
        fit_goals=[goal],
        requirements=["鞋一定要适合久站"],
    )

    assert selection.item_ids == ("supported",)
    assert weak_matrix.rows[0].status == "unknown"
    assert strong_matrix.rows[0].status == "supported"
    assert product_verification_issues([lightly_padded], [goal]) == [
        "衣柜缺少可验证的功能证据：鞋一定要适合久站"
    ]
    assert product_verification_issues([supported], [goal]) == []


def test_explicit_catalog_long_standing_claim_is_direct_strong_evidence():
    shoe = make_item(
        "standing-loafer", "shoes", "通勤乐福鞋",
        description="适合久站的低跟通勤鞋",
        features=("comfortable", "formal"),
    )
    goal = _goal(
        source_text="换双能久站的",
        goal="鞋适合久站，有足够缓震与支撑",
        verification_terms=["comfort", "cushion", "support", "久站"],
    )

    matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[shoe],
        fit_goals=[goal],
        requirements=["换双能久站的"],
    )

    assert matrix.rows[0].status == "supported"
    assert matrix.rows[0].item_ids == ("standing-loafer",)


def test_visual_hint_cannot_prove_hidden_product_performance():
    shoe = replace(
        make_item("shoe-1", "shoes", "Leather Oxford"),
        visual_description="Looks cushioned and supportive",
        feature_sources={"catalog": [], "visual": [], "visual_hints": ["cushioned"]},
    )

    matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[shoe],
        fit_goals=[_goal()],
        requirements=["城市旅行，需要适合长时间步行", "适合长时间步行"],
    )

    assert matrix.rows[0].status == "unknown"
    assert matrix.rows[0].item_ids == ()
    assert matrix.rows[0].evidence == ()


def test_product_evidence_is_scoped_to_requested_slot():
    top = make_item("top-1", "top", "Support top", description="Cushioned shoulder construction")
    shoe = make_item("shoe-1", "shoes", "Plain Oxford")

    matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[top, shoe],
        fit_goals=[_goal()],
        requirements=["城市旅行，需要适合长时间步行", "适合长时间步行"],
    )

    assert matrix.rows[0].status == "unknown"


def test_preferred_or_visible_goals_do_not_create_objective_gate_rows():
    shoe = make_item("shoe-1", "shoes", "Cushioned walking shoe")
    goals = [
        _goal(priority="preferred"),
        _goal(evidence_basis="visible_assessment", source_text="鞋型轻便"),
    ]

    matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[shoe],
        fit_goals=goals,
        requirements=["城市旅行", "适合长时间步行", "鞋型轻便"],
    )

    assert matrix.rows == ()


def test_legacy_catalog_features_agree_with_product_gate_and_matrix():
    shoe = make_item("shoe-1", "shoes", "Oxford", features=("arch support",))
    goal = _goal()

    matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[shoe],
        fit_goals=[goal],
        requirements=["城市旅行，需要适合长时间步行", "适合长时间步行"],
    )

    assert product_verification_issues([shoe], [goal]) == []
    assert matrix.rows[0].status == "supported"
    assert matrix.rows[0].evidence[0].source == "catalog_feature"


def test_multiple_goals_bound_to_same_requirement_are_conjunctive():
    shoe = make_item("shoe-1", "shoes", "Oxford", description="Cushioned insole")
    goals = [
        _goal(goal="需要缓震", verification_terms=["cushioned"]),
        _goal(goal="需要足弓支撑", verification_terms=["arch support"]),
    ]

    matrix = build_candidate_evidence_matrix(
        candidate_index=1,
        items=[shoe],
        fit_goals=goals,
        requirements=["城市旅行，需要适合长时间步行", "适合长时间步行"],
    )

    assert len(matrix.rows) == 1
    assert matrix.rows[0].requirement_id == "fit_goal_1+fit_goal_2"
    assert matrix.rows[0].status == "unknown"


def test_evidence_candidate_lane_prefers_catalog_proof_over_similarity_score():
    plain = make_item("plain", "shoes", "Minimal Oxford")
    proven = make_item(
        "proven", "shoes", "Walking Oxford", description="Cushioned insole with arch support."
    )

    selection = select_product_evidence_candidates(
        items=[plain, proven],
        fit_goals=[_goal()],
        relevance_scores={"plain": 1.0, "proven": 0.1},
    )

    assert selection.item_ids == ("proven",)
    assert selection.groups[0].status == "supported"
    assert selection.unresolved_requirement_ids == ()


def test_evidence_candidate_lane_ranks_qualified_items_by_request_relevance():
    keyword_dense = make_item(
        "dense", "shoes", "Technical Trainer", description="Comfort cushioned arch support."
    )
    context_relevant = make_item(
        "relevant", "shoes", "Minimal Walking Oxford", description="Cushioned insole."
    )

    selection = select_product_evidence_candidates(
        items=[keyword_dense, context_relevant],
        fit_goals=[_goal()],
        relevance_scores={"dense": 0.2, "relevant": 0.9},
        per_goal_limit=1,
    )

    assert selection.item_ids == ("relevant",)


def test_evidence_candidate_lane_never_uses_visual_hints():
    visual_only = replace(
        make_item("visual", "shoes", "Plain Oxford"),
        visual_description="Looks cushioned and supportive",
        feature_sources={"catalog": [], "visual": [], "visual_hints": ["cushioned"]},
    )

    selection = select_product_evidence_candidates(
        items=[visual_only],
        fit_goals=[_goal()],
    )

    assert selection.item_ids == ()
    assert selection.groups[0].status == "unknown"
    assert selection.unresolved_requirement_ids == ("fit_goal_1",)


def test_down_material_evidence_rejects_turn_down_collar_false_positive():
    goal = _goal(
        slot="outerwear",
        source_text="需要保暖外层",
        goal="外层有羽绒保暖证据",
        verification_terms=["down"],
    )
    collar = make_item("collar", "outwear", "Turn-down collar linen jacket")
    insulated = make_item(
        "insulated", "outwear", "Winter parka", description="Filled with 80% down insulation."
    )

    selection = select_product_evidence_candidates(
        items=[collar, insulated],
        fit_goals=[goal],
    )

    assert selection.item_ids == ("insulated",)
    assert selection.groups[0].evidence[0].matched_term == "down"
    assert product_verification_issues([collar], [goal]) == [
        "衣柜缺少可验证的功能证据：需要保暖外层"
    ]
    assert product_verification_issues([insulated], [goal]) == []


def test_llm_selected_capability_expands_incomplete_verification_terms():
    padded = make_item(
        "padded", "outwear", "Winter parka", description="Soft padded parka jacket."
    )
    goal = _goal(
        slot="outerwear",
        source_text="需要保暖外层",
        goal="外层具备保暖性",
        capability="warmth",
        verification_terms=["warm", "down"],
    )

    selection = select_product_evidence_candidates(items=[padded], fit_goals=[goal])

    assert selection.item_ids == ("padded",)
    assert selection.groups[0].evidence[0].matched_term == "padded"
    assert product_verification_issues([padded], [goal]) == []
