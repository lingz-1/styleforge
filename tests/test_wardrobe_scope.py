from dataclasses import replace

from styleforge.services.wardrobe_scope import diverse_items, inventory_scope
from tests.helpers import make_item


def test_diverse_items_exposes_families_not_only_top_ranked_scarves():
    scarves = [replace(make_item(f"scarf-{i}", "accessory", "Scarf", "gray"),
                       attributes={"confidence": .95, "subtype": "scarf"}) for i in range(50)]
    items = [*scarves, make_item("necklace", "jewellery", "Necklace", "gold"),
             make_item("hat", "hats", "Hat", "black"), make_item("top", "top", "Shirt", "white")]
    chosen = diverse_items(items, 5)
    assert {"necklace", "hat", "top"} <= {item.item_id for item in chosen}
    assert len(chosen) == len({item.item_id for item in chosen}) == 5
    assert diverse_items(items, 1, pinned_ids=["hat"])[0].item_id == "hat"
    assert len(diverse_items(items, 999)) == len(items)
    assert diverse_items(items, 0) == []


def test_inventory_scope_uses_full_inventory_not_filtered_sample():
    items = [make_item(f"top-{i}", "top", "Shirt", "white") for i in range(30)]
    scope = inventory_scope(items, ["top-0", "unknown"])
    assert scope["inventory_item_count"] == 30 and scope["visible_item_count"] == 1
    assert scope["inventory_slot_counts"] == {"top": 30}
    assert not scope["visible_is_complete_inventory"]
    assert inventory_scope(items, [item.item_id for item in items])["visible_is_complete_inventory"]


def test_diverse_items_exhausted_first_family_does_not_starve_later_family():
    items = [make_item("hat", "hats", "Hat"),
             *[make_item(f"scarf-{i}", "accessory", "Scarf") for i in range(20)]]
    selected = diverse_items(items, 100)
    assert [item.item_id for item in selected] == [item.item_id for item in items]
    repeated = [*items, *items]
    assert len(diverse_items(repeated, len(repeated))) == len(items)
    assert len(diverse_items(repeated, 6, pinned_ids=["scarf-10"])) == 6


def test_diverse_items_handles_large_unequal_families_and_every_limit():
    items = [replace(make_item(f"item-{i}", "accessory", "Accessory"),
                     attributes={"confidence": .95, "subtype": "rare" if i == 0 else "common"})
             for i in range(600)]
    for limit in (0, 1, 2, 6, 32, 600, 900):
        chosen = diverse_items([*items, *items[:20]], limit)
        assert len(chosen) == len({item.item_id for item in chosen}) == min(limit, len(items))
    assert diverse_items([], 100) == []


def test_gap_sanitizer_keeps_semantics_but_restores_full_inventory_counts():
    from styleforge.models.agent_tasks import Agent1TaskOutput
    from styleforge.orchestration.task_router import TaskType
    from styleforge.tools.extension_validation import _sanitize_gap_result
    facts = Agent1TaskOutput(task_type=TaskType.WARDROBE_GAP, intent_summary="分析衣柜", facts={
        "wardrobe_item_count": 100, "slot_counts": {"top": 100}, "missing_elements": [],
        "coverage_scope": "category_count_only"})
    result = _sanitize_gap_result(facts, {"summary": "类别虽存在，但具体功能证据未知。",
                                         "wardrobe_item_count": 1, "slot_counts": {"top": 1},
                                         "unknown_requirements": ["防水性能需验证"],
                                         "actionable_suggestions": ["检查商品功能标签"]})
    assert result["wardrobe_item_count"] == 100 and result["slot_counts"] == {"top": 100}
    assert result["summary"] == "类别虽存在，但具体功能证据未知。"
    assert result["unknown_requirements"] == ["防水性能需验证"] and not result["gaps"]


def test_scope_and_representatives_render_as_sample_not_full_inventory():
    from styleforge.agentic.context.prompt_assembler import _format_extension_fact_body
    facts = {"inventory_scope": {"inventory_item_count": 100, "visible_item_count": 1},
             "representative_wardrobe_items": [{"item_id": "one", "name": "Shirt", "item_type": "top"}],
             "coverage_scope": "category_count_only"}
    prompt = _format_extension_fact_body(facts)
    assert "100" in prompt and "全库唯一" in prompt and "[one]" in prompt


def test_critic_requirement_indices_are_visible_in_model_prompt():
    from styleforge.agentic.context.prompt_assembler import _format_batch_review_context
    prompt = _format_batch_review_context({"intent_requirements": ["原始请求", "语义需求"]})
    assert "requirement_index=0：原始请求" in prompt
    assert "requirement_index=1：语义需求" in prompt
