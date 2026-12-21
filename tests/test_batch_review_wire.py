from pathlib import Path

import pytest

from styleforge.agentic.outfit_review import (
    BatchReview, _BATCH_CRITIC_SCHEMA, normalize_compact_reviews, review_requirements,
)
from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.prompt_assembler import PromptAssembler
from styleforge.agentic.environment import Draft, Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.models.agentic_contract import EnvironmentFacts, UserIntent
from styleforge.core.rubric import critic_evidence_score_calibration_text
from styleforge.llm.judge_prompts import build_judge_prompt
from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


def test_overlong_evidence_repair_names_the_exact_field(monkeypatch):
    from types import SimpleNamespace
    from styleforge.agentic.outfit_review import BatchOutfitReviewer, CompactIntentEvidenceRow

    reviewer = BatchOutfitReviewer(SimpleNamespace(can_afford_calls=lambda *a, **kw: True))
    attempts = []

    def attempt(state, candidates, intent, **kwargs):
        attempts.append(state)
        reviewer.review_diagnostics.append({})
        CompactIntentEvidenceRow.model_validate([0, "supported", [1], "长" * 61])

    monkeypatch.setattr(reviewer, "_review_once", attempt)
    assert reviewer.review({}, [{}], None) is None
    assert len(attempts) == 2
    hint = attempts[1]["review_protocol_feedback"][0]
    assert "intent_checks" in hint and "60" in hint


def _payload():
    return {"reviews": [{
        "candidate_index": 1, "approved": True, "issues": [], "feedback": "",
        "evidence_summary": "裙装与鞋履的真实配色呼应",
        "fact_check": {"item_indices": [1, 2], "missing_required_slots": []},
        "intent_checks": [[0, "supported", [1, 2], "符合原话场景与配色"]],
        "dimension_scores": [9, 8, 7, 8, 7],
        "revision_directive": {
            "preserve_slots": [], "replace_slots": [], "replacement_goals": [],
        },
    }], "preference_order": [1]}


@pytest.mark.parametrize("summary,expected", [
    ("裙装便于行走，配色略显普通", True),
    ("手提包难腾手", False),
    ("手提包难以腾出双手", False),
    ("久站舒适性有风险", False),
    ("斜挎包不难腾手", True),
    ("鞋底支撑未知", False),
])
def test_stable_review_flags_functional_risk(monkeypatch, summary, expected):
    monkeypatch.setenv("STYLEFORGE_STABLE_REVIEW", "true")
    env = Environment(None, [make_item("dress", "dress", "Real dress"),
                             make_item("shoe", "shoes", "Real shoe")], EnvironmentFacts())
    payload = _payload()
    payload["reviews"][0]["evidence_summary"] = summary
    llm = FakeLlm([payload])
    harness = StyleForgeHarness(llm=llm, environment=env)
    entry = {"outfit": env.snapshot_outfit("look", ["dress", "shoe"])}
    reviews = harness.batch_recommendation._review_batch({"request": "搭配裙装"}, [entry], None)
    assert reviews and reviews[0].approved is expected
    assert llm.calls[0]["temperature"] == 0
    assert "逐套使用同一判据" in llm.calls[0]["system"]
    assert entry["_review_assessment"]["constraint_status"] == ("satisfied" if expected else "unknown")
    trace = harness.batch_recommendation.review_diagnostics[0]["reviews"][0]["decision_trace"]
    assert trace["model_approved"] and trace["final_approved"] is expected
    assert trace["functional_caveat"] is not expected


def test_scope_does_not_infer_two_free_hands_or_hidden_straps():
    from types import SimpleNamespace
    from styleforge.agentic.review_scope import hand_scope, carry_cues

    assert hand_scope("站着跟唱和散场步行") == hand_scope("不用举灯牌")
    assert "有举牌活动" in hand_scope("要举灯牌站很久")
    assert "明确要求" in hand_scope("必须腾出双手")
    bag = SimpleNamespace(name="crossbody bag", visual_description="手提包")
    assert carry_cues(bag) == ["目录斜挎", "图示手提"]
    bag.color_conflict = True
    assert carry_cues(bag) == ["目录斜挎"]


def test_research_label_preserves_restrictions_and_uncertainty():
    from styleforge.agentic.agentic_contract import ResearchEvidence
    from styleforge.agentic.context.prompt_assembler import _format_evidence
    evidence = ResearchEvidence(practical_requirements=["建议提前试走", "尽量腾手"],
                                restrictions=["禁止携带长柄伞"], uncertainties=["未核实场馆"])
    raw = _format_evidence(evidence)
    labeled = _format_evidence(evidence, label_research=True)
    assert labeled.replace("研究整理（建议不新增硬性要求，用户明示条件和已核实限制仍须满足）", "实际需求") == raw
    assert "限制：禁止携带长柄伞" in labeled
    assert "未确认：未核实场馆" in labeled


def test_review_scope_only_projects_grounded_required_goals():
    from styleforge.agentic.review_scope import review_scope

    goal = dict(priority="required", source_text="方便活动", evidence_basis="visible_assessment")
    assert not review_scope("搭配", [], [], [goal])
    assert not review_scope("方便活动", [], [], [dict(goal, priority="optional")])
    assert review_scope("方便活动", [], [], [goal]) == {"要求及依据": [("方便活动", "visible_assessment")]}
    assert review_scope("搭配", [], [1], []) == {"缺少明确要求的穿脱层次": [1]}


def test_unconfirmed_comfort_respects_required_scope():
    from styleforge.agentic.outfit_review import _unresolved_function
    required = dict(priority="required", slot="outfit", source_text="舒服保暖")
    texts = ["鞋履久站舒适度未确认"]
    assert _unresolved_function(texts, [required])
    assert not _unresolved_function(texts, [dict(required, priority="optional")])
    assert not _unresolved_function(texts, [dict(required, source_text="色彩协调")])
    assert not _unresolved_function(["舒适性已确认，配色偏暗"], [required])


def test_layer_gap_only_for_explicit_required_goal():
    from types import SimpleNamespace
    from styleforge.agentic.outfit_review import _layer_gap

    goal = dict(slot="outfit", priority="required", source_text="能层叠穿脱")
    top = SimpleNamespace(item_id="one", item_type="top", name="普通卫衣")
    coat = SimpleNamespace(item_id="two", item_type="outwear", name="外套")
    assert _layer_gap([goal], [top])
    assert _layer_gap([goal], [top, top])
    assert not _layer_gap([goal], [top, coat])
    assert not _layer_gap([dict(goal, priority="optional")], [top])
    assert not _layer_gap([dict(goal, source_text="不用层叠穿脱")], [top])
    coat.description = "带可拆卸内胆"
    assert not _layer_gap([goal], [coat])


def test_compact_review_round_trip_preserves_evidence_and_score_order():
    raw = _payload()
    normalized = normalize_compact_reviews(raw, [{"item_ids": ["dress", "shoe"]}])
    review = BatchReview.model_validate(normalized["reviews"][0])
    assert review.dimension_scores.model_dump() == {
        "request_relevance": 9, "request_specificity": 8, "outfit_coordination": 7,
        "wearability": 8, "freshness": 7,
    }
    assert review.intent_checks[0].item_ids == ["dress", "shoe"]
    assert review.revision_directive.replace_slots == []
    assert review.as_review_result().approved
    assert raw["reviews"][0]["dimension_scores"] == [9, 8, 7, 8, 7]
    fields = _BATCH_CRITIC_SCHEMA["properties"]["reviews"]["items"]["properties"]
    assert fields["dimension_scores"]["minItems"] == 5
    assert fields["intent_checks"]["items"]["maxItems"] == 4


def test_flattened_directive_preserves_every_field_and_input():
    prefix = [1, [[0, "supported", [1], "长裙"]], "需要换鞋", [8, 7, 6, 5, 4],
              False, ["鞋履不合适"], "替换鞋履"]
    tail = [["one_piece"], ["footwear"], ["换低跟鞋"]]
    candidates = [{"item_ids": ["dress", "shoe"]}]
    raw = {"reviews": [prefix + tail]}
    repairs = []
    restored = normalize_compact_reviews(raw, candidates, wire_repairs=repairs)
    assert restored == normalize_compact_reviews({"reviews": [prefix + [tail]]}, candidates)
    assert repairs[0]["repair"] == "regroup_flat_directive"
    assert len(raw["reviews"][0]) == 10
    for malformed in (None, 1, "text", [None], [prefix + [[], ["bag"], []]],
                      [prefix + [[], ["invalid"], ["换包"]]]):
        with pytest.raises(ValueError):
            normalize_compact_reviews({"reviews": malformed}, candidates)


def test_numeric_directive_item_positions_are_bounded_and_normalized_to_slots():
    raw = {"reviews": [[
        1, [[0, "supported", [1, 2], "符合请求"]], "搭配可用", [8, 8, 8, 8, 7],
        False, ["鞋履不合适"], "替换鞋履", [[1], [2], ["换低跟鞋"]],
    ]], "preference_order": [1]}
    outfit = Environment(None, [
        make_item("dress", "dress", "Dress"), make_item("shoe", "shoes", "Shoe"),
    ], EnvironmentFacts()).snapshot_outfit("look", ["dress", "shoe"])
    repairs = []
    normalized = normalize_compact_reviews(
        raw, [{"outfit": outfit}], requirement_count=1, wire_repairs=repairs,
    )
    directive = normalized["reviews"][0]["revision_directive"]
    assert directive["preserve_slots"] == ["one_piece"]
    assert directive["replace_slots"] == ["footwear"]
    assert [row["field"] for row in repairs] == [
        "revision_directive.preserve_slots", "revision_directive.replace_slots",
    ]


def test_numeric_directive_item_position_cannot_escape_candidate():
    raw = {"reviews": [[
        1, [[0, "supported", [1], "符合请求"]], "搭配可用", [8, 8, 8, 8, 7],
        False, ["问题"], "修改", [[3], [], []],
    ]], "preference_order": [1]}
    outfit = Environment(
        None, [make_item("dress", "dress", "Dress")], EnvironmentFacts(),
    ).snapshot_outfit("look", ["dress"])
    with pytest.raises(ValueError, match="outside the current candidate"):
        normalize_compact_reviews(raw, [{"outfit": outfit}], requirement_count=1)


def test_object_review_accepts_compact_directive_and_drops_blank_slot_placeholders():
    raw = _payload()
    raw["reviews"][0]["revision_directive"] = [[], ["", " footwear "], ["换低跟鞋"]]
    repairs = []
    normalized = normalize_compact_reviews(
        raw, [{"item_ids": ["dress", "shoe"]}], requirement_count=1, wire_repairs=repairs,
    )
    directive = normalized["reviews"][0]["revision_directive"]
    assert directive == {
        "preserve_slots": [], "replace_slots": ["footwear"],
        "replacement_goals": ["换低跟鞋"],
    }
    assert repairs == [{
        "candidate_index": 1,
        "field": "revision_directive.replace_slots",
        "repair": "normalize_slot_wire_values",
        "repaired_value_count": 2,
    }]


@pytest.mark.parametrize("vector", [[8, 8, 8, 8], [8] * 6, [True, 8, 8, 8, 8],
                                   ["8", 8, 8, 8, 8], [8.0, 8, 8, 8, 8], [0, 8, 8, 8, 8], [11] * 5])
def test_invalid_score_vectors_do_not_coerce_or_change_gate(vector):
    raw = _payload()
    raw["reviews"][0]["dimension_scores"] = vector
    with pytest.raises(ValueError):
        normalize_compact_reviews(raw, [{"item_ids": ["dress", "shoe"]}])


@pytest.mark.parametrize("check", [[0, "supported", [3], "越界证据"],
                                  [True, "supported", [1], "错误索引"],
                                  [0, "maybe", [1], "错误状态"],
                                  [0, "supported", ["1"], "错误位置"],
                                  [0, "supported", [1], "   "],
                                  [0, "supported", [1], "依据", "extra"]])
def test_invalid_evidence_rows_are_rejected(check):
    raw = _payload()
    raw["reviews"][0]["intent_checks"] = [check]
    with pytest.raises(ValueError):
        normalize_compact_reviews(raw, [{"item_ids": ["dress", "shoe"]}])


def test_review_requirements_exclude_model_plans_and_ungrounded_excerpts():
    request = "婚礼搭配，鞋子要防滑"
    intent = UserIntent(message="篡改原话", goal="规划", requirements=["必须红色", "必须高跟"])
    state = {"request": request, "semantic_item_constraints": [
        {"source_text": "防滑"}, {"source_text": "必须高跟"}, {"source_text": "防滑"},
    ]}
    assert review_requirements(state, intent) == [request, "防滑"]


def test_live_compact_review_ignores_stylist_invented_requirement():
    items = [make_item("dress", "dress", "Green dress", "green"),
             make_item("shoe", "shoes", "Black shoes", "black")]
    environment = Environment(connection=None, wardrobe_items=items, facts=EnvironmentFacts())
    llm = FakeLlm([_payload()])
    harness = StyleForgeHarness(llm=llm, environment=environment,
                               instructions_root=Path("apps/api/styleforge/agentic/instructions"))
    intent = UserIntent(message="必须红色", goal="设计", requirements=["必须红色"])
    entry = {"item_ids": ["dress", "shoe"], "outfit": environment.snapshot_outfit("look", ["dress", "shoe"])}
    reviews = harness.batch_recommendation._review_batch(
        {"request": "婚礼穿搭", "semantic_required_slots": ["footwear"]}, [entry], intent,
    )
    assert reviews[0].approved and entry["_review_fact_status"] == "verified"
    assert "必须红色" not in llm.calls[0]["user"]
    assert "requirement_index=0：婚礼穿搭" in llm.calls[0]["user"]
    assert "requirement_index=1" not in llm.calls[0]["user"]


@pytest.mark.parametrize("status,deliverable", [("supported", True), ("unknown", False), ("contradicted", False)])
def test_mixed_goals_only_allow_unverified_product_performance(status, deliverable):
    from styleforge.agentic.batch_recommendation import _constraint_safe_degraded_candidate

    items = [make_item("dress", "dress", "Green dress", "green"),
             make_item("shoe", "shoes", "Black shoes", "black")]
    env = Environment(connection=None, wardrobe_items=items, facts=EnvironmentFacts())
    payload = _payload()
    checks = payload["reviews"][0]["intent_checks"]
    checks[0][1] = status
    checks.append([1, "unknown", [], "舒适度待核实"])
    harness = StyleForgeHarness(llm=FakeLlm([payload]), environment=env,
                                instructions_root=Path("apps/api/styleforge/agentic/instructions"))
    entry = {"item_ids": ["dress", "shoe"], "outfit": env.snapshot_outfit("look", ["dress", "shoe"])}
    goal = {"source_text": "步行通勤", "slot": "footwear", "goal": "步行舒适", "priority": "required"}
    state = {"request": "上班要步行通勤", "semantic_fit_goals": [
        dict(goal, evidence_basis="product_verification", capability="comfort", verification_terms=["cushioned"]),
        dict(goal, evidence_basis="visible_assessment")]}
    harness.batch_recommendation._review_batch(state, [entry], UserIntent(message=state["request"], goal="搭配"))
    assert _constraint_safe_degraded_candidate(entry) is deliverable


@pytest.mark.parametrize("status", ["unknown", "contradicted"])
def test_compact_evidence_does_not_relax_unknown_or_conflict_gate(status):
    raw = _payload()
    raw["reviews"][0]["intent_checks"][0][1] = status
    normalized = normalize_compact_reviews(raw, [{"item_ids": ["dress", "shoe"]}])
    review = BatchReview.model_validate(normalized["reviews"][0]).as_review_result()
    assert not review.approved and review.dimension_scores.request_relevance == 9


def test_revision_context_has_private_bounded_score_free_visibility():
    state = {"request": "通勤搭配", "batch_revision_context": {
        "needed_count": 1, "attempted_item_sets": [[f"top-{i}", "shoe"] for i in range(15)],
        "targets": [{
            "item_ids": ["top-0", "shoe"],
            "preserve_item_ids_by_slot": {"top": ["top-0"]},
            "replacements": [{
                "slot": "footwear", "goal": "换成适合步行的鞋",
                "candidate_item_ids": ["walking-shoe", "neutral-sneaker"],
            }],
        }],
        "score": 999, "private_reasoning": "HIDDEN_TRAJECTORY",
    }}
    assembler = ContextAssembler()
    for agent in ("research", "critic", "critic_batch", "stylist", "extension"):
        assert assembler.assemble(agent, state).batch_revision_context is None
    context = assembler.assemble("stylist_batch", state)
    bundle = PromptAssembler(instructions_root=Path("apps/api/styleforge/agentic/instructions")).build(
        "stylist_batch", context, [],
    )
    assert "已尝试组合12：top-11,shoe" in bundle.runtime_context
    assert "top-12" not in bundle.runtime_context
    assert "原样保留=top:top-0" in bundle.runtime_context
    assert "footwear→换成适合步行的鞋" in bundle.runtime_context
    assert "优先候选ID=walking-shoe,neutral-sneaker" in bundle.runtime_context
    assert "999" not in bundle.runtime_context and "HIDDEN_TRAJECTORY" not in bundle.runtime_context
    assert "已尝试组合12：top-11,shoe" not in bundle.system_text


def test_review_wire_uses_named_eight_field_object_without_repeated_fact_echo():
    review = _BATCH_CRITIC_SCHEMA["properties"]["reviews"]["items"]
    assert review["type"] == "object"
    assert len(review["properties"]) == 8
    assert set(review["required"]) == set(review["properties"])
    assert review["additionalProperties"] is False
    assert "fact_check" not in str(review)


@pytest.mark.parametrize("agent", ["critic", "critic_batch"])
def test_review_roles_do_not_inherit_execution_or_high_score_templates(agent):
    assembler = PromptAssembler(instructions_root=Path("apps/api/styleforge/agentic/instructions"))
    bundle = assembler.build(agent, ContextAssembler().assemble(agent, {"request": "日常穿搭"}), [])
    assert "Outfit Review" in bundle.system_text
    assert "Prompt Security" in bundle.system_text
    assert "Harness Core" not in bundle.system_text and "Tool Protocol" not in bundle.system_text
    assert "满足即止" not in bundle.system_text
    assert "[8, 8, 8, 8, 7]" not in bundle.system_text
    assert bundle.prompt_profile_key.startswith(f"{agent}:outfit-review-v2:review-v8:")


def test_runtime_critic_adopts_frozen_judge_evidence_score_boundary():
    calibration = critic_evidence_score_calibration_text()
    assembler = PromptAssembler(instructions_root=Path("apps/api/styleforge/agentic/instructions"))
    critic = assembler.build(
        "critic_batch", ContextAssembler().assemble("critic_batch", {"request": "冬季户外久走"}), [],
    )
    judge_system, _ = build_judge_prompt(
        user_request="冬季户外久走",
        item_texts=["shoe | cushioned insole", "pants | cropped"],
    )

    assert calibration in critic.system_text
    assert calibration not in judge_system
    assert "冻结证据只约束相关功能事实，不直接决定搭配协调性或总分" in judge_system
    assert "不等于source_text所概括的完整场景目标已充分满足" in calibration.replace(" ", "")
    assert "缓震鞋垫只支持缓震" in calibration
    assert "一件合格外层或鞋履不能抵消其他单品" in calibration
    assert "对应核心维度通常只能为 5–6" in calibration


@pytest.mark.parametrize("low_dimension", ["request_relevance", "request_specificity", "outfit_coordination",
                                          "wearability"])
def test_single_critic_low_dimension_is_advisory(low_dimension):
    from styleforge.agentic.agents.critic.graph import make_critic_node

    scores = dict.fromkeys(["request_relevance", "request_specificity", "outfit_coordination",
                           "wearability", "freshness"], 8)
    scores[low_dimension] = 6
    payload = _payload()
    payload["reviews"][0]["dimension_scores"] = list(scores.values())
    llm = FakeLlm([payload])
    environment = Environment(None, [make_item("dress", "dress", "Blue dress"),
                                    make_item("shoe", "shoes", "White shoes")], EnvironmentFacts())
    harness = StyleForgeHarness(llm=llm, environment=environment,
                               instructions_root=Path("apps/api/styleforge/agentic/instructions"))
    draft = Draft(environment.snapshot_outfit("look", ["dress", "shoe"]))
    review = make_critic_node(harness.runtime)({"request": "日常穿搭", "working_draft": draft})["critic_result"]
    assert review.approved
    assert review.dimension_scores.model_dump() == scores
    assert harness.model_calls == 1
    assert '"reviews"' in llm.calls[0]["system"]
    assert '"additionalProperties":false' in llm.calls[0]["system"]


def test_batch_critic_schema_is_present_in_real_model_input():
    environment = Environment(None, [make_item("dress", "dress", "Real dress"),
                                    make_item("shoe", "shoes", "Real shoe")], EnvironmentFacts())
    llm = FakeLlm([_payload()])
    harness = StyleForgeHarness(llm=llm, environment=environment,
                               instructions_root=Path("apps/api/styleforge/agentic/instructions"))
    candidates = [{"outfit": environment.snapshot_outfit("look", ["dress", "shoe"])}]
    reviews = harness.batch_recommendation._review_batch({"request": "日常穿搭"}, candidates, None)
    assert reviews and len(reviews) == 1
    assert '"reviews"' in llm.calls[0]["system"]
    assert '"prefixItems"' in llm.calls[0]["system"]
    assert '"supported"' in llm.calls[0]["system"]


@pytest.mark.parametrize("mode", ["off", "review_compact", "review_rows", "review_named"])
def test_batch_critic_schema_is_bounded_to_current_candidates_and_requirements(monkeypatch, mode):
    monkeypatch.setenv("STYLEFORGE_STRUCTURED_CONTEXT", mode)
    environment = Environment(None, [make_item("dress", "dress", "Real dress"),
                                    make_item("shoe", "shoes", "Real shoe")], EnvironmentFacts())
    review = _payload()["reviews"][0]
    payload = {
        "reviews": [{**review, "candidate_index": index,
                     "intent_checks": [[0, "supported", [1], "符合请求"],
                                       [1, "supported", [1], "属于裙装"],
                                       [2, "unknown", [1], "模型自创需求"]]}
                    for index in range(1, 4)],
        "preference_order": [1, 2, 3],
    }
    llm = FakeLlm([payload])
    harness = StyleForgeHarness(llm=llm, environment=environment,
                               instructions_root=Path("apps/api/styleforge/agentic/instructions"))
    candidates = [{"outfit": environment.snapshot_outfit(f"look-{index}", ["dress", "shoe"])}
                  for index in range(3)]
    state = {"request": "给我三套裙装", "semantic_item_constraints": [
        {"slot": "one_piece", "source_text": "裙装", "include_any": ["dress"], "exclude_any": []},
    ]}
    reviews = harness.batch_recommendation._review_batch(state, candidates, None)
    assert reviews and len(reviews) == 3
    assert all(review.approved for review in reviews)
    assert llm.call_count == 1
    schema = llm.calls[0]["json_schema"]
    review_array = schema["properties"]["reviews"]
    assert review_array["minItems"] == review_array["maxItems"] == 3
    row = review_array["items"]
    if mode in {"review_compact", "review_rows"}:
        assert row["type"] == "array"
        assert row["minItems"] == row["maxItems"] == 8
        fields = dict(zip((
            "candidate_index", "intent_checks", "evidence_summary", "dimension_scores",
            "approved", "issues", "feedback", "revision_directive",
        ), row["prefixItems"], strict=True))
    else:
        fields = row["properties"]
    assert fields["candidate_index"]["enum"] == [1, 2, 3]
    checks = fields["intent_checks"]
    assert checks["minItems"] == checks["maxItems"] == 2
    assert checks["items"]["prefixItems"][0]["enum"] == [0, 1]
    preference = schema["properties"]["preference_order"]
    assert preference["minItems"] == preference["maxItems"] == 3
    assert preference["uniqueItems"] is True
    assert preference["items"]["enum"] == [1, 2, 3]
