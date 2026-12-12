"""Structured wardrobe retrieval plans stay bounded and router-owned."""

from styleforge.services.retrieval_planning import build_structured_retrieval_plan


def test_plan_prioritises_required_slots_across_three_style_directions() -> None:
    plan = build_structured_retrieval_plan(
        base_query="summer wedding guest",
        available_slots=["top", "footwear", "outerwear", "other"],
        required_slots=["footwear"],
        slot_choices=[{"slots": ["outerwear", "accessory"]}],
        look_briefs=[
            {"brief_id": "look-1", "retrieval_query": "minimal monochrome"},
            {"brief_id": "look-2", "retrieval_query": "soft romantic"},
            {"brief_id": "look-3", "retrieval_query": "modern contrast"},
        ],
        candidate_limit=12,
        per_search_limit=2,
    )

    assert plan.required_slots == ("footwear", "outerwear")
    assert len(plan.searches) == 9
    assert [search.slot for search in plan.searches[:3]] == [
        "footwear",
        "outerwear",
        "top",
    ]
    assert {search.brief_id for search in plan.searches} == {
        "look-1",
        "look-2",
        "look-3",
    }
    assert all(search.limit == 2 for search in plan.searches)
    assert all("summer wedding guest" in search.query for search in plan.searches)


def test_plan_uses_anchor_context_without_inventing_unavailable_slots() -> None:
    plan = build_structured_retrieval_plan(
        base_query="office dinner",
        available_slots=["footwear", "bag"],
        required_slots=["footwear", "accessory"],
        anchor_context="dress navy Navy midi dress",
    )

    assert plan.required_slots == ("footwear",)
    assert [search.slot for search in plan.searches] == ["footwear", "bag"]
    assert all("compatible with dress navy Navy midi dress" in search.query for search in plan.searches)
    assert all("accessory" not in search.query for search in plan.searches)


def test_product_verification_terms_only_enrich_their_own_slot_query() -> None:
    plan = build_structured_retrieval_plan(
        base_query="winter market outfit",
        available_slots=["top", "footwear", "outerwear"],
        required_slots=["footwear", "outerwear"],
        fit_goals=[
            {
                "slot": "footwear",
                "evidence_basis": "product_verification",
                "verification_terms": ["walking", "cushioned", "support"],
            },
            {
                "slot": "outerwear",
                "evidence_basis": "product_verification",
                "verification_terms": ["insulated", "thermal"],
            },
        ],
    )

    evidence = {
        search.slot: search.query
        for search in plan.searches
        if search.brief_id.startswith("evidence-")
    }
    top_queries = [search.query for search in plan.searches if search.slot == "top"]
    assert "walking cushioned support" in evidence["footwear"]
    assert "insulated thermal" in evidence["outerwear"]
    assert all("walking" not in query for query in top_queries)


def test_llm_selected_capability_adds_stable_catalog_vocabulary() -> None:
    plan = build_structured_retrieval_plan(
        base_query="winter market outfit",
        available_slots=["outerwear"],
        required_slots=["outerwear"],
        fit_goals=[{
            "slot": "outerwear",
            "evidence_basis": "product_verification",
            "capability": "warmth",
            "verification_terms": ["warm", "down"],
        }],
    )

    evidence_query = next(
        search.query for search in plan.searches if search.brief_id == "evidence-outerwear"
    )
    assert "wool" in evidence_query
    assert "cashmere" in evidence_query
    assert "padded" in evidence_query


def test_visible_outfit_material_goal_enriches_every_slot_query() -> None:
    plan = build_structured_retrieval_plan(
        base_query="formal white dinner outfit",
        available_slots=["top", "bottom", "footwear", "bag"],
        required_slots=["top", "bottom", "footwear"],
        fit_goals=[{
            "slot": "outfit",
            "source_text": "皮革",
            "goal": "整体搭配应明显体现皮革材质",
            "priority": "required",
            "evidence_basis": "visible_assessment",
        }],
    )

    assert len(plan.searches) == 4
    assert all("leather faux-leather" in search.query for search in plan.searches)


def test_visible_color_and_silhouette_goals_reach_their_retrieval_slots() -> None:
    plan = build_structured_retrieval_plan(
        base_query="summer outfit with shorts",
        available_slots=["top", "bottom", "footwear"],
        required_slots=["top", "bottom", "footwear"],
        fit_goals=[
            {
                "slot": "outfit",
                "source_text": "黑色",
                "goal": "整体以黑色为主",
                "priority": "required",
                "evidence_basis": "visible_assessment",
            },
            {
                "slot": "bottom",
                "source_text": "高腰",
                "goal": "下装应为高腰版型",
                "priority": "required",
                "evidence_basis": "visible_assessment",
            },
        ],
    )

    by_slot = {search.slot: search.query for search in plan.searches}
    assert all("black" in query for query in by_slot.values())
    assert "high waist high-waisted" in by_slot["bottom"]
    assert "high waist" not in by_slot["top"]
    assert "high waist" not in by_slot["footwear"]
