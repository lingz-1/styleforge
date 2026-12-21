from dataclasses import replace
from types import SimpleNamespace
from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.agentic.environment import Environment
from styleforge.models.agentic_contract import EnvironmentFacts, ItemSnapshot
from styleforge.services.revision_evidence import category_guidance, revision_links, render_links
from tests.helpers import make_item


def test_adjacent_guidance_preserves_alternatives_and_scopes_conflicts():
    items = [
        ItemSnapshot(item_id="p", item_type="pants", name="blue jeans"),
        ItemSnapshot(item_id="s", item_type="skirt", name="pleated"),
        ItemSnapshot(
            item_id="cape",
            item_type="outwear",
            name="cape",
            feature_sources={"visual": ["sleeveless"]},
        ),
        ItemSnapshot(item_id="heels", item_type="shoes", name="Red Stiletto"),
    ]
    targets = [
        dict(replacements=[dict(slot="bottom", goal="全长保暖长裤")]),
        dict(
            replacements=[
                dict(slot="bottom", goal="长裤或及膝裙"),
                dict(slot="outerwear", goal="覆盖至手腕，挡雨"),
            ]
        ),
        dict(replacements=[dict(slot="footwear", goal="久站防滑")]),
    ]
    notes = category_guidance(targets, revision_links(targets, items), items)
    assert "裤装类别候选=p。" in notes[1] and "优先于相似检索" in notes[1]
    assert "优先于相似检索" not in notes[2] and "cape" in notes[2] and "雨水防护" in notes[2]
    assert "heels" in notes[3] and "抓地" in notes[3] and "cape" not in notes[3]
    assert "heels" not in notes[2] and "cape" not in notes[1]


def test_category_hints_distinguish_old_and_desired_items():
    items = [ItemSnapshot(item_id="p", item_type="pants", name="blue trousers")]
    goals = [
        "将七分阔腿裤替换为全长下装",
        "换成弹力紧身裤或阔腿裤",
        "不要阔腿裤",
        "将长裤换为及膝裙",
        "换为长裤，避免七分裤",
    ]
    for idx, goal in enumerate(goals):
        targets = [dict(replacements=[dict(slot="bottom", goal=goal)])]
        links = revision_links(targets, items)
        assert bool(category_guidance(targets, links, items)) == (idx in {1, 4})


def test_revision_hints_are_scoped_and_grounded():
    items = [
        ItemSnapshot(item_id=uid, item_type=kind, name=name, description=description)
        for uid, kind, name, description in [
            ("old", "shoes", "cushioned", ""),
            ("ok", "shoes", "sneakers", "Details. " * 30 + "minimal cushioning and grip"),
            ("bad", "shoes", "without cushioning", "no grip"),
            ("other", "top", "Cushioned", "grip"),
            ("image", "shoes", "flats", ""),
        ]
    ]
    items[-1].feature_sources = {"visual": ["cushioning"], "visual_hints": ["grip"]}
    links = revision_links(
        [dict(item_ids=["old"], replacements=[dict(slot="footwear", goal="已试穿缓震防滑")])], items
    )
    assert [link.aspect for link in links] == ["缓震", "抓地", "个人试穿经历需用户确认"]
    assert all([uid for uid, _, _ in link.references] == ["ok"] for link in links[:2])
    assert "minimal cushioning" in render_links(links)
    assert not links[-1].references


def test_retrieval_supplements_without_removing_original(monkeypatch):
    items = [make_item(f"shoe-{n}", "shoes", "walking shoe") for n in range(60)]
    env = Environment(None, items, EnvironmentFacts())
    policy = SimpleNamespace(mode="off")
    runner = BatchRecommendationRunner(
        runtime=SimpleNamespace(structured_context=policy), environment=env
    )
    baseline = dict(
        item_ids=["shoe-0"],
        outfit=env.snapshot_outfit("old", ["shoe-0"]),
        review=dict(
            approved=False,
            revision_directive=dict(
                preserve_slots=[], replace_slots=["footwear"], replacement_goals=["有可信防滑证据"]
            ),
        ),
    )
    state = dict(request="看演唱会", environment_facts=env.facts)

    def search(queries, groups, *, limit):
        return [
            SimpleNamespace(results=group[:limit], retrieval_mode="test", semantic_available=False)
            for group in groups
        ]

    monkeypatch.setattr(env, "search_wardrobe_many", search)

    def generate():
        state["batch_revision_retrieval"] = runner._retrieve_revision_alternatives(
            state, [baseline]
        )
        return [
            i.item_id
            for i in runner._expanded_candidate_facts(state, [baseline]).request_candidates
        ]

    ordinary = generate()
    hidden = next(i for i in items if i.item_id not in ordinary)
    updated = [replace(i, description="non-slip outsole") if i == hidden else i for i in items]
    env = Environment(None, updated, EnvironmentFacts())
    monkeypatch.setattr(env, "search_wardrobe_many", search)
    runner.environment = env
    ordinary = generate()
    assert hidden.item_id not in ordinary
    policy.mode = "revision_evidence"
    expanded = generate()
    assert set(ordinary) <= set(expanded) and hidden.item_id in expanded
    info = state["batch_revision_retrieval"]
    assert info["added_evidence_ids"] == [hidden.item_id]
    assert info["evidence_filters"][0]["required_product_goal_count"] == 0
    cards = env.snapshot_outfit("after", expanded).items
    links = revision_links(info["targets"], cards)
    assert links[0].references == ((hidden.item_id, "描述", "non slip"),)
