from copy import deepcopy

import pytest

from evals.benchmark_v1.pilot.judge_evidence import PROFILE, project


def packet():
    items = [dict(item_id=f"item-{i:03d}", name=f"garment {i:03d}", item_type="top",
                  visual_inference={"description":"蓝色上衣"}) for i in range(50)]
    final = {"item_ids":["item-003"],"reason":"搭配 garment 004"}
    return dict(task_type="outfit_recommend",
                necessary_context={"initial_selected_item_ids":["item-001"]},
                frozen_evidence=dict(wardrobe_items=items,external_facts=[
                    {"kind":"wardrobe_snapshot","payload":{"item_keys":["key"]}},
                    {"kind":"external_fact","payload":{"weather":"rain"}}]),
                business_turns=[{"business_result":{"item_ids":["item-002"]}},
                                {"business_result":final}],
                normalized_business_result=final)


def test_projection_keeps_prior_selection_turns_and_named_items():
    source = packet()
    original = deepcopy(source)
    compact = project(source,PROFILE)
    evidence = compact["frozen_evidence"]
    assert source == original == project(source)
    assert evidence["wardrobe_items"] == source["frozen_evidence"]["wardrobe_items"][1:5]
    assert evidence["external_facts"] == [source["frozen_evidence"]["external_facts"][1]]
    assert evidence["inventory_scope"]["item_type_counts"] == {"top":50}
    assert compact["business_turns"][-1]["business_result"] == {"$ref":"normalized_business_result"}
    assert compact["normalized_business_result"] == source["normalized_business_result"]
    source["frozen_evidence"]["wardrobe_items"][-1]["name"] = "changed"
    assert project(source,PROFILE) != compact
    with pytest.raises(ValueError):
        project(source,"unknown")


@pytest.mark.parametrize("task",["wardrobe_gap","wardrobe_compatibility","outfit_modify"])
def test_remaining_inventory_for_broad_claims(task):
    source = packet()
    source["task_type"] = task
    if task=="outfit_modify":
        source["normalized_business_result"]["message"] = "无法满足，只能给替代方案"
    evidence = project(source,PROFILE)["frozen_evidence"]
    scope = evidence["inventory_scope"]
    assert len(scope["remaining_catalog_name_and_visual_inference"])+scope["detailed"]==50
