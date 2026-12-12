"""Environment Gate: physical/structural validity of a candidate (Harness node).

The Stylist subgraph only *produces*; this Main-Graph node verifies the
candidate against the deterministic Environment (``check_environment``) before
the Critic ever sees it. The gate lives in the Main Graph — never inside a
subgraph — so every future candidate producer (Wardrobe, subagents) reuses it.
On failure it writes ``gate_feedback`` for the next candidate run.
"""

from __future__ import annotations

from typing import Any

from styleforge.agentic.environment import Environment
from styleforge.agentic.intent_constraints import (
    explicit_modify_target_slots,
    latest_revision_text,
    missing_feature_requirements,
    missing_required_slots,
    requested_positive_color,
)
from styleforge.orchestration.semantic_constraints import (
    semantic_capability_covers_feature,
    semantic_constraint_issues,
    slot_choice_issues,
)
from styleforge.core.categories import infer_slot


def make_environment_gate(environment: Environment):
    """A Main-Graph node over one Environment (runtime dep, never in state)."""

    def environment_gate(state: dict[str, Any]) -> dict[str, Any]:
        draft = state.get("working_draft")
        if draft is None:
            return {
                "environment_valid": False,
                "intent_constraint_failed": False,
                "intent_constraint_issues": [],
                "gate_feedback": "没有可校验的候选（working_draft 为空）",
            }
        # An empty draft is physically "valid" to check_environment but is not a
        # usable candidate — the Stylist must replan, never let an empty outfit
        # slip through to the Critic and get staged.
        if not draft.outfit.item_ids:
            return {
                "environment_valid": False,
                "intent_constraint_failed": False,
                "intent_constraint_issues": [],
                "gate_feedback": "候选为空：还没有任何单品，请重新组合",
            }
        result = environment.check_environment(draft)
        if not result.valid:
            return {
                "environment_valid": False,
                "intent_constraint_failed": False,
                "intent_constraint_issues": [],
                "gate_feedback": "物理校验未通过：" + "；".join(result.issues),
            }

        if str(state.get("task_type") or "") == "outfit_modify":
            base = state.get("base_draft")
            base_ids = list(base.outfit.item_ids) if base is not None else []
            if base_ids and set(base_ids) == set(draft.outfit.item_ids):
                return {
                    "environment_valid": False,
                    "intent_constraint_failed": True,
                    "intent_constraint_issues": ["修改任务没有改变任何单品"],
                    "gate_feedback": "明确需求校验未通过：修改任务至少需要改变一件单品",
                }

        if str(state.get("task_type") or "") == "outfit_modify":
            base = state.get("base_draft")
            preserved = {item.item_id for item in getattr(getattr(base, "outfit", None), "items", [])
                         if infer_slot(item.item_type) in (state.get("semantic_preserve_slots") or [])}
            if not preserved <= set(draft.outfit.item_ids):
                return {
                    "environment_valid": False, "intent_constraint_failed": True,
                    "intent_constraint_issues": ["修改任务丢失用户明确要求原样保留的单品"],
                    "gate_feedback": "请保留 base_draft 中指定类别的原始单品 ID，仅修改允许变化的单品",
                }

        if str(state.get("task_type") or "") == "outfit_modify":
            base = state.get("base_draft")
            request = str(state.get("request") or "")
            target_slots = set(explicit_modify_target_slots(request))
            if base is not None and target_slots:
                implied_preserved = {
                    item.item_id
                    for item in getattr(base.outfit, "items", [])
                    if infer_slot(item.item_type) not in target_slots
                }
                if not implied_preserved <= set(draft.outfit.item_ids):
                    return {
                        "environment_valid": False,
                        "intent_constraint_failed": True,
                        "intent_constraint_issues": ["局部修改改变了用户未要求变化的类别"],
                        "gate_feedback": (
                            "本轮是局部修改，只能改变 " + ",".join(sorted(target_slots))
                            + "；其余 base_draft 单品必须按原始 ID 保留"
                        ),
                    }

            latest_request = latest_revision_text(request)
            desired_color = requested_positive_color(latest_request)
            if base is not None and not target_slots and desired_color and "色系" in latest_request:
                color_families = {
                    "blue": {"blue", "navy"},
                    "red": {"red", "burgundy"},
                    "pink": {"pink", "rose"},
                    "brown": {"brown", "camel", "beige"},
                }
                accepted_colors = color_families.get(desired_color, {desired_color})
                core_items = [
                    item
                    for item in draft.outfit.items
                    if infer_slot(item.item_type) in {"top", "bottom", "one_piece", "footwear", "outerwear"}
                ]
                matched = sum(
                    str(item.color or "").casefold() in accepted_colors
                    for item in core_items
                )
                required_matches = min(2, len(core_items))
                if matched < required_matches:
                    return {
                        "environment_valid": False,
                        "intent_constraint_failed": True,
                        "intent_constraint_issues": [f"整套造型未形成{desired_color}色系"],
                        "gate_feedback": (
                            f"用户要求整套改为{desired_color}色系；核心单品至少需要"
                            f" {required_matches} 件具有可验证的{desired_color}色族，当前只有 {matched} 件"
                        ),
                    }

        if str(state.get("task_type") or "") not in {"outfit_recommend", "outfit_modify"}:
            return {
                "environment_valid": True,
                "intent_constraint_failed": False,
                "intent_constraint_issues": [],
            }

        missing_slots = missing_required_slots(
            draft.outfit.items, state.get("semantic_required_slots") or [],
        )
        semantic_issues = semantic_constraint_issues(
            draft.outfit.items, state.get("semantic_item_constraints") or [],
            slot_choices=state.get("semantic_slot_choices"), required_slots=state.get("semantic_required_slots"),
        )
        semantic_issues.extend(slot_choice_issues(
            {infer_slot(item.item_type) for item in draft.outfit.items},
            state.get("semantic_slot_choices"),
        ))
        if semantic_issues:
            return {
                "environment_valid": False, "intent_constraint_failed": True,
                "intent_constraint_issues": semantic_issues,
                "gate_feedback": "明确需求校验未通过：" + "；".join(semantic_issues),
            }
        if missing_slots:
            details = ["缺少用户明确要求的类别：" + ",".join(missing_slots)]
            return {
                "environment_valid": False,
                "intent_constraint_failed": True,
                "intent_constraint_issues": details,
                "gate_feedback": "明确需求校验未通过：" + "；".join(details),
            }

        wardrobe_items_for = getattr(environment, "wardrobe_items_for", None)
        if wardrobe_items_for is None:
            # Lightweight test/third-party environments may only implement the
            # original physical gate contract. With no authoritative feature
            # metadata, semantic enforcement must degrade to the Critic.
            return {
                "environment_valid": True,
                "intent_constraint_failed": False,
                "intent_constraint_issues": [],
            }
        selected = wardrobe_items_for(list(draft.outfit.item_ids))
        missing = missing_feature_requirements(
            str(state.get("request") or ""),
            selected,
            available_items=environment.wardrobe_items,
        )
        missing = [
            requirement
            for requirement in missing
            if not semantic_capability_covers_feature(
                requirement.feature,
                state.get("semantic_fit_goals") or [],
            )
        ]
        if missing:
            details = [
                f"{requirement.reason}需要"
                f"{(' ' + requirement.slot) if requirement.slot else ''} 特征 {requirement.feature}"
                for requirement in missing
            ]
            return {
                "environment_valid": False,
                "intent_constraint_failed": True,
                "intent_constraint_issues": details,
                "gate_feedback": "明确需求校验未通过：" + "；".join(details),
            }
        return {
            "environment_valid": True,
            "intent_constraint_failed": False,
            "intent_constraint_issues": [],
        }

    return environment_gate
