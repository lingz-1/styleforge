"""The four extension tasks run the current bounded Agent chain.

STYLE_ADVICE / ITEM_ADVICE / WARDROBE_COMPATIBILITY / WARDROBE_GAP now execute
through the Multi-Agent Harness (Extension subgraph → closing node).
``extension_result`` rides ``agentic_outcome`` so ``payload.result`` keeps the
public result contract.

These tests drive the loop with a scripted FakeLlm; the closing-node drafts are
built from ``analyze_extension_task`` output so they provably satisfy the hard
validators (``validate_task_result`` + ``validate_extension_draft``).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pytest

from styleforge.llm.client import LlmInvalidJson, LlmUnavailable
from styleforge.models.task import CandidateItem, TaskExecutionInput
from styleforge.orchestration.task_router import TaskType, build_task_route
from styleforge.orchestration.semantic_router import SemanticRouteOutcome
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.wardrobe_repository import add_items
from styleforge.tools.extension_analysis import analyze_extension_task
from styleforge.workflow.task_workflow import MultiTaskWorkflow

from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm as ScriptedLlm, fake_diagnostics


class FakeLlm(ScriptedLlm):
    """Bind the scripted review placeholder to actual closing candidates."""

    def chat_json(self, **kwargs):
        payload, diagnostics = super().chat_json(**kwargs)
        if payload == {"evidence": []} and "reviews" in kwargs["json_schema"].get("properties", {}):
            members = re.findall(r"^候选(\d+)：([^\n]*)$", kwargs["user"], re.MULTILINE)
            requirements = sorted(set(int(value) for value in re.findall(
                r"requirement_index=(\d+)：", kwargs["user"],
            )))
            payload = {"reviews": [{
                "candidate_index": int(index), "approved": True, "issues": [], "feedback": "",
                "evidence_summary": "脚本审校依据当前真实单品组合。",
                "fact_check": {"item_ids": ids.split(","), "missing_required_slots": []},
                "intent_checks": [{"requirement_index": requirement, "status": "supported",
                                   "item_ids": ids.split(","), "evidence": "脚本已核对该套真实单品"}
                                  for requirement in requirements],
                "dimension_scores": dict.fromkeys([
                    "request_relevance", "request_specificity", "outfit_coordination", "wearability", "freshness",
                ], 8),
            } for index, ids in members], "preference_order": [int(index) for index, _ in members]}
        return payload, diagnostics


KNOWLEDGE_ROOT = Path("knowledge")


class _ExplicitSemanticRouter:
    """Test double for a route already fixed by the controlled task input."""

    def route(self, _request: str, *, requested_task_type=None, **_kwargs):
        assert requested_task_type is not None
        return SemanticRouteOutcome(
            route=build_task_route(requested_task_type),
            diagnostics=fake_diagnostics(),
        )


class _ClarificationSemanticRouter:
    def route(self, request: str, *, requested_task_type=None, **_kwargs):
        task_type = TaskType(requested_task_type or TaskType.STYLE_ADVICE)
        return SemanticRouteOutcome(
            route=build_task_route(
                task_type,
                extracted={
                    "needs_clarification": True,
                    "clarification_question": "请具体说说你不喜欢哪些颜色、版型或单品。",
                    "task_spec": {
                        "request": request,
                        "task_type": task_type.value,
                        "goal": request,
                        "scenarios": [],
                        "requirements": [],
                        "required_slots": [],
                        "preserve_slots": [],
                        "slot_choices": [],
                        "item_constraints": [],
                        "fit_goals": [],
                    },
                },
            ),
            diagnostics=fake_diagnostics(),
        )


def _seed(database_path: str) -> str:
    initialize_database(database_path)
    items = [
        make_item("vest", "top", "White tailored waistcoat vest", "white"),
        make_item("shirt", "top", "White collared shirt", "white"),
        make_item("tee", "top", "Vintage graphic t-shirt", "cream"),
        make_item("knit", "top", "Brown knit sweater", "brown"),
        make_item("trousers", "pants", "Black tailored trousers", "black"),
        make_item("jeans", "pants", "Blue straight jeans", "blue"),
        make_item("skirt", "skirt", "Gray pleated skirt", "gray"),
        make_item("loafers", "shoes", "Black leather loafers", "black"),
        make_item("sneakers", "shoes", "White running sneakers", "white"),
        make_item("boots", "shoes", "Brown ankle boots", "brown"),
        make_item("trench", "outwear", "Beige trench coat", "beige"),
        make_item("leather", "outwear", "Black leather jacket", "black"),
        make_item("bag", "bag", "Brown tote bag", "brown"),
    ]
    with database_session(database_path) as connection:
        upsert_items(connection, items, "test")
        add_items(connection, "u", [item.item_id for item in items])
    return database_path


def _workflow(database_path: str, llm: Any) -> MultiTaskWorkflow:
    return MultiTaskWorkflow(
        database_path=database_path,
        knowledge_root=KNOWLEDGE_ROOT,
        llm_client=llm,
        semantic_router=_ExplicitSemanticRouter() if llm is not None else None,
    )


def _intent(task_input: TaskExecutionInput, goal: str) -> dict[str, Any]:
    return {
        "message": task_input.request,
        "goal": goal,
        "requirements": [],
    }


def _analyzed(database_path: str, task_input: TaskExecutionInput):
    """Deterministic facts the execute side will pre-compute for this input.

    The tests build closing-node drafts from these facts so the scripted LLM
    output provably passes ``validate_extension_draft`` — no guessing at the
    exact candidate scope the analyzer derives from the real wardrobe.
    """
    route = build_task_route(task_input.requested_task_type)
    agent1 = analyze_extension_task(
        database_path=database_path,
        knowledge_root=KNOWLEDGE_ROOT,
        task_input=task_input,
        route=route,
        context_pack=None,  # _analyze_* discards it; not touched here
    )
    return route, agent1


# ── closing-draft builders (from the deterministic Agent1 facts) ───────────


def _style_result(agent1: Any) -> dict[str, Any]:
    target = agent1.resolved_target or {}
    matches = list((agent1.facts.get("wardrobe_matches") or [])[:4])
    from styleforge.core.categories import infer_slot

    grouped = {}
    for card in agent1.facts.get("style_wardrobe_items") or []:
        grouped.setdefault(infer_slot(card["item_type"]), card["item_id"])
    core = ([grouped["one_piece"]] if "one_piece" in grouped else
            [grouped[slot] for slot in ("top", "bottom") if slot in grouped])
    examples = ([{"outfit_id": "style-example", "item_ids": [*core, grouped["footwear"]],
                  "reasoning": "Use the real core and shoes for a complete everyday outfit."}]
                if agent1.facts.get("style_outfit_structurally_possible") else [])
    return {
        "status": "completed",
        "title": str(target.get("style") or "风格建议"),
        "summary": "以简约剪裁与中性色为主，突出质感与松弛感。",
        "principles": [
            {
                "title": "简约剪裁",
                "section": "风格建议",
                "content": "以基础款为主，线条干净利落。",
                "description": "减少装饰性元素，靠版型和面料体现质感。",
            }
        ],
        "wardrobe_matches": matches,
        "sample_outfits": examples,
        "evidence": [],
        "limitations": [],
    }


def _item_result(agent1: Any) -> dict[str, Any]:
    anchor = dict(agent1.facts.get("anchor_item") or {})
    anchor_id = str(anchor.get("item_id", ""))
    candidate_ids = list(agent1.candidate_item_ids)
    compatible_sel: dict[str, list[dict[str, Any]]] = {}
    for slot, items in (agent1.facts.get("compatible_items_by_slot") or {}).items():
        if items:
            compatible_sel[slot] = [items[0]]
    supporters = [items[0] for items in compatible_sel.values()]
    if not supporters and len(candidate_ids) > 1:
        supporters = [{"item_id": candidate_ids[1]}]
    sample_ids = [anchor_id] + [str(item["item_id"]) for item in supporters]
    return {
        "status": "completed",
        "title": str(anchor.get("name") or "单品搭配"),
        "summary": "以锚点单品为中心，组合衣橱内可搭单品。",
        "anchor_item": anchor,
        "anchor_source": agent1.facts.get("anchor_source") or "wardrobe",
        "compatible_items_by_slot": compatible_sel,
        "wardrobe_matches": list((agent1.facts.get("wardrobe_matches") or [])[:2]),
        "wardrobe_matches_by_slot": {},
        "sample_outfits": [
            {
                "outfit_id": "look-1",
                "item_ids": sample_ids,
                "reasoning": "锚点单品居核心，选择可搭的上下装与鞋履。",
            }
        ],
        "evidence": [],
        "clarification_question": "",
        "limitations": [],
    }


def _compatibility_result(agent1: Any) -> dict[str, Any]:
    facts = agent1.facts
    compatible_sel: dict[str, list[dict[str, Any]]] = {}
    for slot, items in (facts.get("compatible_items_by_slot") or {}).items():
        if items:
            compatible_sel[slot] = [items[0]]
    return {
        "status": "completed",
        "candidate_item": dict(facts.get("candidate_item") or {}),
        "candidate_slot": str(facts.get("candidate_slot") or ""),
        "compatibility_score": 82.0,
        "recommendation": "recommended",
        "recommendation_text": "该新品能与衣橱内多数单品自然组合。",
        "compatible_item_counts": {slot: 1 for slot in compatible_sel},
        "compatible_items_by_slot": compatible_sel,
        "complete_outfit_count": 0,
        "sample_outfits": [],
        "redundancy_score": 18.0,
        "similar_wardrobe_items": list((facts.get("similar_wardrobe_items") or [])[:2]),
        "evidence": [],
        "clarification_question": "",
        "limitations": [],
    }


def _gap_result(agent1: Any) -> dict[str, Any]:
    facts = agent1.facts
    target = agent1.resolved_target or {}
    missing = list(facts.get("missing_elements") or [])
    gaps = [
        {
            "id": str(element.get("id") or f"gap-{index}"),
            "priority": element.get("priority", "medium"),
            "label": str(element.get("label") or element.get("id") or ""),
            "gap_type": "missing",
            "suggestion": str(element.get("suggestion") or ""),
        }
        for index, element in enumerate(missing)
    ]
    return {
        "status": "completed",
        "analysis_mode": target.get("analysis_mode") or "general",
        "target": {"style": target.get("style", "")},
        "wardrobe_item_count": int(facts.get("wardrobe_item_count") or 0),
        "slot_counts": dict(facts.get("slot_counts") or {}),
        "covered_elements": list(facts.get("covered_elements") or []),
        "gaps": gaps,
        "gap_count": len(gaps),
        "summary": "衣橱缺口分析完成。",
        "evidence": [],
        "limitations": [],
    }


# ── end-to-end: each extension task through the Harness ────────────────────


def test_style_advice_primary_end_to_end(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="想要简约耐看的日常穿搭风格建议",
        requested_task_type=TaskType.STYLE_ADVICE,
    )
    route, agent1 = _analyzed(database_path, task_input)
    assert route.task_type is TaskType.STYLE_ADVICE
    llm = FakeLlm(
        [
            {
                "user_intent": {
                    "message": task_input.request,
                    "goal": "获得简约耐看的日常风格建议",
                    "requirements": ["简约", "耐看", "适合日常"],
                },
                "status": "completed",
                "summary": "风格建议",
                "result": _style_result(agent1),
            },
            {"evidence": []},  # memory extraction (outside the harness proxy)
        ]
    )
    workflow = _workflow(database_path, llm)

    payload = workflow.execute(task_input)

    assert payload["task_type"] == "style_advice"
    assert payload["status"] == "completed"
    result = payload["result"]
    assert result["status"] == "completed"
    assert result["title"]
    assert result["principles"]
    assert payload["selected_subgraph"] == "agentic_harness"
    assert payload["agents"] == {"harness": "styleforge_harness"}
    assert payload["llm_call_count"] == 2  # semantic route plus direct closing
    assert payload["agentic_outcome"]["extension_result"]["status"] == "completed"
    assert payload["agentic_outcome"]["user_intent"].requirements == [
        "简约", "耐看", "适合日常",
    ]
    assert payload["semantic_intent"] == {
        "message": task_input.request,
        "goal": "获得简约耐看的日常风格建议",
        "requirements": ["简约", "耐看", "适合日常"],
    }
    assert "结果综合模式" in llm.calls[0]["system"]
    assert "禁止输出 control" in llm.calls[0]["system"]
    assert "【输出 JSON Schema】" in llm.calls[0]["system"]
    assert '"principles"' in llm.calls[0]["system"]
    assert "<STYLEFORGE_RUNTIME_DATA" in llm.calls[0]["user"]
    assert "<STYLEFORGE_USER_REQUEST" in llm.calls[0]["user"]
    # Closing does not need the general ReAct/tool protocol or full wardrobe
    # context. Keep this bound explicit so future prompt growth is visible.
    assert len(llm.calls[0]["system"]) < 8_000


def test_item_advice_primary_end_to_end(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="黑色夹克怎么搭配",
        requested_task_type=TaskType.ITEM_ADVICE,
    )
    route, agent1 = _analyzed(database_path, task_input)
    assert route.task_type is TaskType.ITEM_ADVICE
    assert agent1.facts.get("anchor_item")  # deterministic anchor resolved from wardrobe
    llm = FakeLlm(
        [
            {
                "user_intent": _intent(task_input, "获得黑色夹克的搭配建议"),
                "status": "completed",
                "summary": "单品搭配建议",
                "result": _item_result(agent1),
            },
            {"evidence": []},
        ]
    )
    workflow = _workflow(database_path, llm)

    payload = workflow.execute(task_input)

    assert payload["task_type"] == "item_advice"
    assert payload["status"] == "completed"
    result = payload["result"]
    assert result["status"] == "completed"
    assert result["anchor_source"] == "wardrobe"
    anchor_id = result["anchor_item"]["item_id"]
    assert result["sample_outfits"][0]["item_ids"][0] == anchor_id
    assert result["sample_outfits"][0]["item_ids"][0] in result["sample_outfits"][0]["item_ids"]
    assert payload["llm_call_count"] == 3  # route, closing and one shared Critic batch
    assert result["review_status"] == "completed"
    assert all(outfit["review_status"] == "approved" for outfit in result["sample_outfits"])
    assert payload["agentic_outcome"]["extension_result"]["status"] == "completed"


def test_item_advice_accepts_compact_agent_output_and_restores_facts(
    db_dsn: str,
) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="黑色夹克怎么搭配，给我三套不同方向",
        requested_task_type=TaskType.ITEM_ADVICE,
    )
    _, agent1 = _analyzed(database_path, task_input)
    support_id = next(
        item["item_id"]
        for items in agent1.facts["compatible_items_by_slot"].values()
        for item in items
    )
    llm = FakeLlm(
        [
            {
                "user_intent": _intent(task_input, "围绕黑色夹克生成三套搭配"),
                "status": "completed",
                "summary": "三种搭配方向",
                "result": {
                    "status": "completed",
                    "title": "黑色夹克三种搭法",
                    "summary": "从轻松到利落的三种方向。",
                    "sample_outfits": [
                        {
                            "outfit_id": "look-1",
                            "item_ids": [support_id],
                            "reasoning": "第一套偏轻松日常。",
                        }
                    ],
                    "clarification_question": "",
                    "limitations": [],
                },
            },
            {"evidence": []},
        ]
    )

    payload = _workflow(database_path, llm).execute(task_input)

    result = payload["result"]
    anchor_id = agent1.facts["anchor_item"]["item_id"]
    assert payload["status"] == "completed"
    assert result["anchor_item"] == agent1.facts["anchor_item"]
    assert result["compatible_items_by_slot"]
    assert anchor_id in result["sample_outfits"][0]["item_ids"]
    assert len(result["sample_outfits"]) == 3
    result_properties = llm.calls[0]["json_schema"]["properties"]["result"][
        "properties"
    ]
    assert set(result_properties) == {
        "status",
        "title",
        "summary",
        "sample_outfits",
        "clarification_question",
        "limitations",
    }


def test_item_advice_closing_uses_grounded_fallback_after_false_infeasible(
    db_dsn: str,
) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="黑色夹克怎么搭配",
        requested_task_type=TaskType.ITEM_ADVICE,
    )
    route, agent1 = _analyzed(database_path, task_input)
    assert route.task_type is TaskType.ITEM_ADVICE
    assert agent1.facts.get("anchor_item")
    assert any((agent1.facts.get("compatible_items_by_slot") or {}).values())
    false_infeasible = {
        "user_intent": _intent(task_input, "获得黑色夹克的搭配建议"),
        "status": "infeasible",
        "summary": "无法搭配",
        "result": {
            "status": "infeasible",
            "title": "单品搭配",
            "summary": "无法搭配",
        },
    }
    llm = FakeLlm(
        [
            false_infeasible,
            {"evidence": []},
        ]
    )
    payload = _workflow(database_path, llm).execute(task_input)

    assert payload["status"] == "completed"
    assert payload["llm_call_count"] == 3
    assert payload["result"]["generation_mode"] == "deterministic_grounded_fallback"
    assert payload["result"]["review_status"] == "completed"
    assert payload["result"]["sample_outfits"]
    anchor_id = agent1.facts["anchor_item"]["item_id"]
    assert all(
        anchor_id in outfit["item_ids"]
        for outfit in payload["result"]["sample_outfits"]
    )
    assert "黑色夹克怎么搭配" in payload["result"]["summary"]
    assert all(
        outfit["reasoning"] == outfit["review_evidence"]
        and outfit["score_source"] == "critic"
        for outfit in payload["result"]["sample_outfits"]
    )


def test_item_advice_repairs_missing_llm_intent_before_grounded_result(
    db_dsn: str,
) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="黑色夹克怎么搭配",
        requested_task_type=TaskType.ITEM_ADVICE,
    )
    _, agent1 = _analyzed(database_path, task_input)
    result = _item_result(agent1)
    llm = FakeLlm(
        [
            {"status": "completed", "summary": "缺少意图", "result": result},
            {
                "user_intent": _intent(task_input, "获得黑色夹克的搭配建议"),
                "status": "completed",
                "summary": "单品搭配建议",
                "result": result,
            },
            {"evidence": []},
        ]
    )

    payload = _workflow(database_path, llm).execute(task_input)

    assert payload["status"] == "completed"
    assert payload["llm_call_count"] == 4
    assert payload["semantic_intent"]["goal"] == "获得黑色夹克的搭配建议"
    assert payload["agentic_outcome"]["extension_validation_failures"] == [
        "missing_user_intent"
    ]


def test_wardrobe_compatibility_primary_end_to_end(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="评估这件棕色皮夹克是否适合我的衣橱",
        requested_task_type=TaskType.WARDROBE_COMPATIBILITY,
        candidate_item=CandidateItem(
            item_id="candidate-preview",
            name="brown leather jacket",
            item_type="outwear",
            color="brown",
            subtype="jacket",
        ),
    )
    route, agent1 = _analyzed(database_path, task_input)
    assert route.task_type is TaskType.WARDROBE_COMPATIBILITY
    draft = _compatibility_result(agent1)
    draft["clarification_question"] = None
    draft["candidate_slot"] = "wrong-slot"
    draft["compatible_items_by_slot"] = {
        "one_piece": [{"item_id": "candidate-preview", "name": "transient"}]
    }
    llm = FakeLlm(
        [
            {
                "user_intent": _intent(task_input, "评估棕色皮夹克与衣橱的兼容性"),
                "status": "completed",
                "summary": "兼容性评估",
                "result": draft,
            },
            {"evidence": []},
        ]
    )
    workflow = _workflow(database_path, llm)

    payload = workflow.execute(task_input)

    assert payload["task_type"] == "wardrobe_compatibility"
    assert payload["status"] == "completed"
    result = payload["result"]
    assert result["status"] == "completed"
    assert result["recommendation"] in ("recommended", "consider", "not_recommended")
    assert 0 <= result["compatibility_score"] <= 100
    assert result["candidate_item"]["item_id"] == "candidate-preview"
    assert result["candidate_slot"] == agent1.facts["candidate_slot"]
    assert all(
        item["item_id"] != "candidate-preview"
        for items in result["compatible_items_by_slot"].values()
        for item in items
    )
    assert payload["llm_call_count"] == 2
    assert payload["agentic_outcome"]["extension_result"]["status"] == "completed"


def test_wardrobe_compatibility_accepts_compact_agent_output(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="评估这件棕色夹克是否适合我的衣橱",
        requested_task_type=TaskType.WARDROBE_COMPATIBILITY,
        candidate_item=CandidateItem(
            item_id="candidate-preview",
            name="brown leather jacket",
            item_type="outwear",
            color="brown",
            subtype="jacket",
        ),
    )
    _route, agent1 = _analyzed(database_path, task_input)
    first_group = next(
        items
        for items in (agent1.facts.get("compatible_items_by_slot") or {}).values()
        if items
    )
    llm = FakeLlm(
        [
            {
                "user_intent": _intent(task_input, "判断候选夹克是否值得加入衣橱"),
                "status": "completed",
                "summary": "兼容度分析完成",
                "result": {
                    "status": "completed",
                    "scenario_fit": "conditional",
                    "scenario_assessment": "适合休闲场景，正式场景需确认版型。",
                    "sample_outfits": [
                        {
                            "outfit_id": "look-1",
                            "wardrobe_item_ids": [first_group[0]["item_id"]],
                            "reasoning": "候选夹克可与该衣橱单品组合。",
                        }
                    ],
                    "clarification_question": "",
                },
            },
            {"evidence": []},
        ]
    )

    payload = _workflow(database_path, llm).execute(task_input)

    assert payload["status"] == "completed"
    assert payload["llm_call_count"] == 2
    assert 0 <= payload["result"]["compatibility_score"] <= 100
    assert payload["result"]["candidate_item"]["item_id"] == "candidate-preview"
    assert payload["result"]["compatible_item_counts"]
    closing_schema = llm.calls[0]["json_schema"]
    result_properties = closing_schema["properties"]["result"]["properties"]
    assert set(result_properties) == {
        "status",
        "sample_outfits",
        "scenario_fit",
        "scenario_assessment",
        "scenario_assessments",
        "clarification_question",
    }


def test_wardrobe_compatibility_does_not_reask_grounded_usage_scenarios(
    db_dsn: str,
) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="这件上衣主要上班穿，偶尔周末吃饭，值不值得买？",
        requested_task_type=TaskType.WARDROBE_COMPATIBILITY,
        candidate_item=CandidateItem(
            item_id="candidate-preview",
            name="cream knit top",
            item_type="top",
            color="cream",
            subtype="knit",
        ),
    )
    _route, agent1 = _analyzed(database_path, task_input)
    assert agent1.needs_clarification is False
    llm = FakeLlm(
        [
            {
                "user_intent": _intent(task_input, "判断候选上衣是否值得购买"),
                "status": "needs_clarification",
                "summary": "还需确认场景",
                "result": {
                    "status": "needs_clarification",
                    "scenario_fit": "conditional",
                    "scenario_assessment": "通勤正式度仍需结合实际版型判断。",
                    "scenario_assessments": [
                        {
                            "source_text": "主要上班穿",
                            "fit": "conditional",
                            "reasoning": "可与通勤下装组合，版型正式度未知。",
                            "conditions": ["购买前确认版型"],
                            "evidence_item_ids": [],
                            "alternative_item_ids": [],
                        },
                        {
                            "source_text": "偶尔周末吃饭",
                            "fit": "supported",
                            "reasoning": "现有休闲下装可提供搭配。",
                            "conditions": [],
                            "evidence_item_ids": [],
                            "alternative_item_ids": [],
                        },
                    ],
                    "sample_outfits": [],
                    "clarification_question": "最常穿去什么场合？",
                },
            },
            {"evidence": []},
        ]
    )

    payload = _workflow(database_path, llm).execute(task_input)

    assert payload["status"] == "completed"
    assert payload["result"]["status"] == "completed"
    assert payload["result"]["clarification_question"] == ""
    assert payload["result"]["recommendation"] != "unknown"


def test_wardrobe_gap_primary_end_to_end(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="分析我的衣橱缺少哪些风格单品",
        requested_task_type=TaskType.WARDROBE_GAP,
    )
    route, agent1 = _analyzed(database_path, task_input)
    assert route.task_type is TaskType.WARDROBE_GAP
    draft = _gap_result(agent1)
    draft["wardrobe_item_count"] = 999
    draft["slot_counts"] = {"hallucinated": 999}
    llm = FakeLlm(
        [
            {
                "user_intent": _intent(task_input, "分析衣橱缺失的风格单品"),
                "status": "completed",
                "summary": "衣橱缺口分析",
                "result": draft,
            },
            {"evidence": []},
        ]
    )
    workflow = _workflow(database_path, llm)

    payload = workflow.execute(task_input)

    assert payload["task_type"] == "wardrobe_gap"
    assert payload["status"] == "completed"
    result = payload["result"]
    assert result["status"] == "completed"
    assert result["gap_count"] == len(result["gaps"])
    assert result["analysis_mode"] in ("targeted", "general")
    assert result["wardrobe_item_count"] == agent1.facts["wardrobe_item_count"]
    assert result["slot_counts"] == agent1.facts["slot_counts"]
    assert result["summary"] == draft["summary"]
    assert result["coverage_scope"]
    assert payload["llm_call_count"] == 2
    assert payload["agentic_outcome"]["extension_result"]["status"] == "completed"


def test_wardrobe_gap_invalid_closing_json_uses_deterministic_audit(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="看看衣柜结构上还缺什么",
        requested_task_type=TaskType.WARDROBE_GAP,
    )
    llm = FakeLlm([LlmInvalidJson("invalid closing json"), {"evidence": []}])

    payload = _workflow(database_path, llm).execute(task_input)

    assert payload["status"] == "completed"
    assert payload["result"]["status"] == "completed"
    assert payload["result"]["structural_status"] in {"covered", "gaps"}
    assert payload["result"]["wardrobe_item_count"] > 0
    failures = payload["agentic_outcome"]["extension_validation_failures"]
    assert failures == ["gap_closing_model_fallback:LlmInvalidJson"]


def test_formal_dinner_gap_has_deterministic_missing_elements(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="如果下个月参加正式晚宴，这个衣柜还缺什么？",
        requested_task_type=TaskType.WARDROBE_GAP,
    )

    _, agent1 = _analyzed(database_path, task_input)

    assert agent1.resolved_target["analysis_mode"] == "targeted"
    assert agent1.facts["missing_elements"]
    assert any(
        element["id"] == "occasion:formal_main"
        for element in agent1.facts["missing_elements"]
    )


# ── clarification + no-LLM paths ───────────────────────────────────────────


def test_item_advice_unresolved_anchor_ships_clarification(db_dsn: str) -> None:
    # Deterministic missing-anchor facts bypass semantic planning and ship a
    # contract-shaped clarification without spending model calls.
    database_path = _seed(db_dsn)
    task_input = TaskExecutionInput(
        user_id="u",
        request="这件单品怎么搭配",
        requested_task_type=TaskType.ITEM_ADVICE,
    )
    route, agent1 = _analyzed(database_path, task_input)
    assert route.task_type is TaskType.ITEM_ADVICE
    assert agent1.needs_clarification is True
    llm = FakeLlm(
        [
            {
                "decision_summary": "识别为单品建议任务",
                "goal": "给出单品搭配建议",
                "intent": _intent(task_input, "给出单品搭配建议"),
                "next_agent": "EXTENSION",
            },
            {
                "decision_summary": "需要澄清",
                "control": "READY",
                "intent": _intent(task_input, "给出单品搭配建议"),
            },
            {
                "user_intent": _intent(task_input, "给出单品搭配建议"),
                "status": "needs_clarification",
                "summary": "需要确认单品",
                "result": {},
            },
            {"evidence": []},
        ]
    )
    workflow = _workflow(database_path, llm)

    payload = workflow.execute(task_input)

    assert payload["status"] == "needs_clarification"
    assert payload["result"]["status"] == "needs_clarification"
    assert payload["result"]["clarification_question"]
    assert payload["agentic_outcome"]["extension_result"]["status"] == "needs_clarification"
    assert payload["llm_call_count"] == 1


def test_extension_preserves_router_authored_clarification_question(db_dsn: str) -> None:
    database_path = _seed(db_dsn)
    workflow = MultiTaskWorkflow(
        database_path=database_path,
        knowledge_root=KNOWLEDGE_ROOT,
        llm_client=FakeLlm([]),
        semantic_router=_ClarificationSemanticRouter(),
    )

    payload = workflow.execute(TaskExecutionInput(
        user_id="u",
        request="中性风常见元素我都不喜欢，还能怎么搭？",
        requested_task_type=TaskType.STYLE_ADVICE,
    ))

    assert payload["status"] == "needs_clarification"
    assert payload["result"]["clarification_question"] == (
        "请具体说说你不喜欢哪些颜色、版型或单品。"
    )


def test_extension_without_llm_raises(db_dsn: str) -> None:
    # No model means semantic routing cannot start; no deterministic bypass exists.
    database_path = _seed(db_dsn)
    workflow = _workflow(database_path, None)

    with pytest.raises(LlmUnavailable, match="semantic routing requires an LLM client"):
        workflow.execute(
            TaskExecutionInput(
                user_id="u",
                request="我的衣橱适合什么风格",
                requested_task_type=TaskType.STYLE_ADVICE,
            )
        )

    with database_session(database_path) as connection:
        count = connection.execute("SELECT COUNT(*) AS n FROM task_runs").fetchone()["n"]
    assert count == 0
