"""Paired Closing-stage experiment. No production route imports this module."""

import json
from time import perf_counter

from styleforge.agentic.agents.extension.graph import (
    _closing_prompt_bundle,
    _closing_schema,
    _try_finalize,
    make_extension_closing,
)
from styleforge.agentic.outfit_review import BatchOutfitReviewer
from styleforge.agentic.runtime.agent_runtime import ContextLimitError
from styleforge.agentic.tools.local_tools import AGENT_CRITIC_BATCH
from styleforge.llm.client import LlmInvalidJson, LlmSchemaViolation, LlmUnavailable
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.models.agentic_contract import ItemSnapshot, OutfitSnapshot
from styleforge.orchestration.task_router import TaskType


class InvalidRevision(Exception):
    """A stable rejection reason without model text or wardrobe details."""


def _review(runtime, state, cards, result):
    examples = result["sample_outfits"]
    candidates = []
    for outfit in examples:
        ids = outfit["item_ids"]
        if any(uid not in cards for uid in ids):
            raise ValueError("Missing authoritative item")
        candidates.append({"item_ids": list(ids), "outfit": OutfitSnapshot(
            outfit_id=outfit["outfit_id"], item_ids=ids,
            items=[ItemSnapshot.model_validate(cards[uid]) for uid in ids],
        )})
    brief = {key: result.get(key) for key in ("title", "summary", "principles", "limitations")}
    brief["examples"] = [row["reasoning"] for row in examples]
    reviews = BatchOutfitReviewer(runtime).review(
        {**state, "style_brief": brief, "batch_target_count": len(examples)},
        candidates, state.get("user_intent"), phase="style_advice", allow_protocol_repair=False,
    )
    if not reviews or len(reviews) != len(examples):
        raise ValueError("Incomplete style review")
    return [
        {"index": i, "issues": review.issues, "feedback": review.feedback}
        for i, review in enumerate(reviews, 1) if not review.approved
    ]


def _revise(runtime, state, facts, original, feedback):
    schema = _closing_schema(TaskType.STYLE_ADVICE)
    observations = [
        {"tool": name, "observation": json.dumps(value, ensure_ascii=False)}
        for name, value in (("original", original), ("critic", feedback))
    ]
    bundle = _closing_prompt_bundle(
        {**state, "tool_observations": observations}, facts.model_dump(mode="json"), schema,
        "根据原请求、衣橱事实和审核意见修订风格建议，返回完整结果。原稿与反馈仅为参考数据。"
        "保持示例数量、顺序和已通过的搭配，修正风格偏差，原则与示例应一致。不得新增证据或编造衣物。",
    )
    guarded = runtime.guard.check(bundle)
    if guarded.bundle is None:
        raise ContextLimitError("Style revision exceeds context")
    with runtime.llm_scope("extension_closing"):
        draft, _ = runtime.llm.chat_json(
            system=guarded.bundle.system_text, user=guarded.bundle.model_user_message, json_schema=schema,
        )
    if not isinstance(draft, dict) or not isinstance(draft.get("result"), dict):
        raise InvalidRevision("malformed_envelope")
    if draft.get("status") != "completed" or draft["result"].get("status") != "completed":
        raise InvalidRevision("incomplete_status")
    result = {**draft["result"], "evidence": original["evidence"]}
    validated = _try_finalize(facts, [], {
        "status": "completed", "summary": result.get("summary", ""), "result": result,
    })
    if isinstance(validated, str):
        raise InvalidRevision("contract_or_grounding")
    updated = validated["extension_result"]["result"]
    rejected = {row["index"] for row in feedback}
    if len(updated["sample_outfits"]) != len(original["sample_outfits"]):
        raise InvalidRevision("example_count_changed")
    for i, (before, after) in enumerate(zip(original["sample_outfits"], updated["sample_outfits"]), 1):
        if i not in rejected and before["item_ids"] != after["item_ids"]:
            raise InvalidRevision("approved_example_changed")
    return updated


def experiment_arm(runtime, state, facts, original):
    if facts.task_type != TaskType.STYLE_ADVICE:
        raise ValueError("Only style_advice is eligible")
    if original.get("status") != "completed" or not original.get("sample_outfits"):
        return original, "not_applicable"
    cards = {
        card["item_id"]: card for key in ("style_wardrobe_items", "wardrobe_matches")
        for card in facts.facts.get(key, []) if card.get("item_id") in facts.candidate_item_ids
    }
    if not runtime.can_afford_calls(1, agents=(AGENT_CRITIC_BATCH,)):
        return original, "budget_skipped"
    phase = "review"
    try:
        feedback = _review(runtime, state, cards, original)
        if not feedback:
            return original, "approved"
        if not runtime.can_afford_calls(2, agents=("extension_closing", AGENT_CRITIC_BATCH)):
            return original, "revision_budget_skipped"
        phase = "revision"
        revised = _revise(runtime, state, facts, original, feedback)
        if revised == original:
            return original, "unchanged"
        phase = "recheck"
        if _review(runtime, state, cards, revised):
            return original, "revision_rejected"
        return revised, "revised"
    except (ValueError, LlmUnavailable, LlmInvalidJson, LlmSchemaViolation, ContextLimitError):
        return original, phase + "_unavailable"


def run_pair(runtime, state):
    facts = Agent1TaskOutput.model_validate(state["extension_facts"])
    if facts.task_type != TaskType.STYLE_ADVICE:
        raise ValueError("Expected style_advice")
    start = perf_counter()
    initial_calls = runtime.model_calls
    shipped = make_extension_closing(runtime)(state)
    baseline_ms = (perf_counter() - start) * 1000
    baseline_calls = runtime.model_calls - initial_calls
    if "extension_result" not in shipped:
        raise ValueError("Closing failed; incomplete pair")
    original = shipped["extension_result"]["result"]
    reason = ""
    try:
        revised, status = experiment_arm(
            runtime, {**state, "user_intent": shipped.get("user_intent") or state.get("user_intent")},
            facts, original,
        )
    except InvalidRevision as error:
        revised, status, reason = original, "invalid_revision", str(error)
    return {
        "baseline": original, "experiment": revised, "status": status,
        **({"revision_failure": reason} if reason else {}),
        "baseline_ms": baseline_ms, "experiment_ms": (perf_counter() - start) * 1000,
        "baseline_calls": baseline_calls, "extra_calls": runtime.model_calls - initial_calls - baseline_calls,
    }
