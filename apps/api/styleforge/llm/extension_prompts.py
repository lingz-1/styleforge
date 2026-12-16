"""Strict prompts for the five extension tasks handled by the shared agents."""

from __future__ import annotations

import json
from typing import Any

from styleforge.core.decision import Agent2Decision, DecisionType
from styleforge.models.agent_tasks import (
    Agent1TaskOutput,
    Agent2TaskOutput,
    ExtensionIntentEnrichment,
    ExtensionReview,
)
from styleforge.models.context import ContextPack
from styleforge.models.task_results import RESULT_MODELS
from styleforge.orchestration.task_router import TaskType


EXTENSION_PROMPT_VERSION = "extension-three-agent-v3.3"

TASK_COMPLETION_RULES: dict[TaskType, str] = {
    TaskType.OUTFIT_MODIFY: (
        "completed 时 alternatives 至少一套；result 的 locked_item_ids 与 "
        "replaced_item_ids 由系统按 Agent 1 facts 自动回填，你无需填写这两项；"
        "每套备选方案的 item_ids 必须原样包含 Agent 1 facts.locked_item_ids 中"
        "的全部锁定单品（锁定单品绝不丢弃或替换），移除 facts.replaced_item_ids，"
        "且只使用 facts.replacement_item_ids 替换目标槽位；"
        "优先依据 Agent 1 facts.candidate_item_texts（含单品名称与类型）挑选替换单品，"
        "用户指名具体单品或类型时（如\"帽子\"），必须选名称/类型匹配该词的候选，"
        "不得用同槽位的其他单品替代。"
    ),
    TaskType.STYLE_ADVICE: (
        "completed 时 principles 至少一条，并说明如何用 wardrobe_matches 落地；"
        "facts.style_outfit_structurally_possible=true 时必须提供 1–3 套 sample_outfits，"
        "每套包含真实穿衣核心和鞋履，引用候选 item_ids 并说明组合依据；不能只给单品清单。"
        "没有指定场合不属于阻塞信息，应给通用风格建议。"
    ),
    TaskType.ITEM_ADVICE: (
        "通常只要 Agent 1 已解析 anchor_item，就不得因缺少场合、季节或偏好返回 needs_clarification；"
        "但用户明确要求提高利用率、覆盖不同用途且没有给出任何用途时，必须服从 Agent 1 的"
        "确定性 needs_clarification，只追问一次目标用途。用户补充后不得重复追问。"
        "completed 时必须原样保留 anchor_item，compatible_items_by_slot 至少一个分组非空，"
        "sample_outfits 至少一套；每套 item_ids 必须包含锚点和衣橱支撑单品，并提供 reasoning。"
        "只能引用 Agent 1 candidate_item_ids 中出现的单品 ID；"
        "严禁联想或补全同系列、同款不同色等候选范围外单品，"
        "候选支撑不足时宁可减少搭配套数或分组数量，也绝不引用范围外 ID。"
    ),
    TaskType.WARDROBE_COMPATIBILITY: (
        "普通兼容性分析在候选新品已解析后不得仅因缺少场合返回 needs_clarification；"
        "但用户要求判断是否值得购买、入手或加入衣橱时，使用场景属于购买结论的必要信息。"
        "此时必须服从 Agent 1 的确定性 needs_clarification，只追问最常用和偶尔使用的场景一次；"
        "用户补充场景后必须继续原购买评估，不得重复追问。"
        "complete_outfit_count 大于零时必须给出 sample_outfits；每套先满足 "
        "facts.core_support_slots 对应的完整核心结构，再尽量加入 facts.compatible_items_by_slot "
        "中已有的外套、包袋或配饰，使方案可直接穿着。"
        "用户点名多个场景时，sample_outfits 或 reasoning 必须逐一覆盖这些场景。"
        "必须用 scenario_fit 判断候选单品对用户明确点名场景的适配程度，并在 "
        "scenario_assessment 中直接说明哪些场景适合、哪些不适合或证据不足；"
        "scenario_assessments 按用户明确场景逐项给 source_text（摘录原话）、fit、reasoning、"
        "conditions、evidence_item_ids 和 alternative_item_ids；有条件适配必须给具体条件。"
        "适配与是否值得重复购买是不同问题；同类数量不证明功能重复，不得自设行业或天气。"
        "衣橱中能组成搭配不等于适合指定场景。"
        "recommendation_text 必须同时说明互补搭配、与 existing_same_slot_items 的重复/替代关系，"
        "以及仅凭文字元数据无法确定的配色、材质或正式度风险。"
    ),
    TaskType.WARDROBE_GAP: (
        "general 和 targeted 都是完整输入，不得仅因缺少场合返回 needs_clarification；"
        "covered_elements 可从 Agent 1 facts.covered_elements 中选取最相关的覆盖证据，但不得新增；"
        "gaps 必须逐项对应 Agent 1 facts.missing_elements；gap_count 必须等于 gaps 数量。"
        "如果 missing_elements 为空，gap_count=0 只表示结构/元素计数没有缺口，不能推出场景与功能全部满足。"
        "必须在 scenario_assessment 分析用户场景，在 unknown_requirements 列出不能从当前事实验证的要求，"
        "在 actionable_suggestions 给出可执行的已有衣物组合、验证或补充方向；不要虚构物理缺品。"
        "structural_status 必须与 facts.missing_elements 一致；为空时为 covered，summary 必须明确"
        "目前是否需要买衣服，用日常语言说明理由。不要输出结构、槽位等内部术语。不能把已有品类说成缺少。"
        "功能未知时用“如果……才考虑补……”给出具体单品和使用场合。核验细节放入场景分析与"
        "unknown_requirements；已有覆盖的类别不重复携带补充优先级。不要自行假设地区、季节或预算。"
        "如果 facts.scenario_gaps 非空，scenario_assessment 必须逐项说明其证据状态和优先级，"
        "actionable_suggestions 必须逐项对应 scenario_gaps.action；禁止输出与这些缺口无关的"
        "通用购物清单或固定件数胶囊衣橱模板。"
    ),
}


_FLEXIBLE_ADJUST_RULE = (
    "completed 时 alternatives 至少 3 套，每套风格/单品组合应有差异，且每套是一套完整可穿搭配；"
    "target_slot 为空、无强制锁定单品；每套只可从 Agent 1 candidate_item_ids 中选择单品，"
    "至少更换或新增 1 件；整套朝向用户请求的正式度/颜色/风格方向调整；"
    "每套中鞋/下装/外套/连衣裙等核心槽位各至多 1 件，不得出现两双鞋、"
    "两条下装或裤+裙同穿等重复核心槽位单品；上衣可叠穿多件，"
    "耳饰/戒指/手链/项链等配饰可自由叠加，但帽子/包/眼镜/腰带等非叠加类型只能各 1 件；"
    "若 Agent 1 facts 指定了 required_slot（当前搭配缺少该槽位），"
    "每套必须从 required_slot_item_ids 中选择至少 1 件补齐该槽位；"
    "优先依据 Agent 1 facts.candidate_item_texts（含单品名称与类型）挑选单品，"
    "当用户指名具体单品或类型（如\"帽子\"\"项链\"）时，必须从名称/类型匹配该词的候选中选择，"
    "不得用同槽位的其他单品替代（例如要帽子不能给戒指）；"
    "若衣橱无法满足调整方向或缺少 required_slot 单品则返回 infeasible。"
)


def completion_rule_for(agent1_output: Agent1TaskOutput) -> str:
    """Return the task-completion rule, branching for flexible-adjust mode."""
    if agent1_output.task_type is TaskType.OUTFIT_MODIFY and agent1_output.facts.get(
        "adjustment_mode"
    ) == "flexible":
        return _FLEXIBLE_ADJUST_RULE
    base_rule = TASK_COMPLETION_RULES[agent1_output.task_type]
    if agent1_output.task_type is TaskType.ITEM_ADVICE:
        requested_slots = agent1_output.facts.get("requested_support_slots") or []
        requested_scenarios = agent1_output.facts.get("requested_scenarios") or []
        available = int(agent1_output.facts.get("available_distinct_outfit_count") or 0)
        target = min(
            int(agent1_output.facts.get("output_target_count") or 1),
            available,
        )
        additions = []
        if requested_slots:
            additions.append(
                f"用户明确点名的支撑槽位为 {requested_slots}；每套 sample_outfits 都必须从 "
                "facts.compatible_items_by_slot 对应分组中各选择至少一件，不得省略或用其他槽位替代。"
            )
        if target > 1:
            additions.append(
                f"当前事实最多支持至少 {target} 套不同单品组合，completed 时应返回 {target} 套互不重复的 sample_outfits。"
            )
        if requested_scenarios:
            covered = requested_scenarios[:target] if target else []
            additions.append(
                f"用户点名场景为 {requested_scenarios}；按该顺序让每套方案明确对应一个场景，"
                f"当前至少覆盖 {covered}，在 reasoning 中直接写出分配场景。"
                "单套只需满足分配给它的场景，不能要求每一套同时满足全部场景。"
            )
        if additions:
            return base_rule + " " + " ".join(additions)
    return base_rule


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)


def agent2_llm_schema() -> dict[str, Any]:
    """Agent2TaskOutput schema as the LLM may fill it.

    PR4A: ``decision`` is derived deterministically from the feasibility facts
    and is excluded here so the LLM never guesses it -- the composer attaches
    the decision after validation, overriding anything the model tried to write.
    Both the prompt text and the ``chat_json(json_schema=...)`` argument use
    this, so the JSON-mode constraint agrees with what the model was told.
    """
    schema = Agent2TaskOutput.model_json_schema()
    schema.get("properties", {}).pop("decision", None)
    schema.get("$defs", {}).pop("Agent2Decision", None)
    return schema


def _decision_guidance(decision: Agent2Decision) -> str:
    """How Agent 2 must behave given the deterministic decision."""
    decision_type = decision.decision
    if decision_type is DecisionType.ASK_USER:
        return (
            f"决策：ASK_USER（{decision.rationale}）\n"
            "Agent 1 需要澄清。必须输出 status=needs_clarification，"
            "并在 summary 中用一句自然语言向用户提出澄清问题。不要组合方案。"
        )
    if decision_type is DecisionType.WARDROBE_GAP:
        return (
            f"决策：WARDROBE_GAP（{decision.rationale}）\n"
            f"无法满足的 MUST 目标：{decision.unmet_must or '无'}。\n"
            "必须输出 status=infeasible，并在 summary 中如实说明缺口"
            "（缺失哪类单品、为何无法满足），不得用其他品类顶替硬目标，也不得虚构候选。"
        )
    if decision_type is DecisionType.RETRIEVE_MORE:
        relaxed_must = decision.relaxed_must or ["（见决策）"]
        return (
            f"决策：RETRIEVE_MORE（{decision.rationale}）\n"
            f"精确条件无法满足的 MUST 目标：{'、'.join(relaxed_must)}。\n"
            "MUST/MUST_NOT/LOCK 都是硬条件，绝不能像偏好一样自行放宽——"
            "无论颜色、品类还是槽位，任何 MUST 维度的放宽都必须由用户确认。"
            "请优先使用现有候选中最接近的单品尽力组合，并在 summary 中如实说明"
            "当前只能近似满足；若用户明确接受放宽再落实替换。"
        )
    if decision_type is DecisionType.RELAX_PREFERENCE:
        return (
            f"决策：RELAX_PREFERENCE（{decision.rationale}）\n"
            f"你被允许放弃的偏好色（仅这些）：{decision.relaxed_prefers or '无'}。\n"
            "你可以选择不含这些偏好色的候选中方案；但 MUST/MUST_NOT/LOCK 目标必须保持精确满足，"
            "绝不放宽或替换成其他品类（例如必须给发夹，就不许换成其他配饰或移除）。"
        )
    return (
        f"决策：EXACT_MATCH（{decision.rationale}）\n"
        "当前候选精确满足所有硬条件与偏好，按常规完成组合，不需要放宽任何条件。"
    )


def build_extension_agent1_prompt(
    *,
    request: str,
    context_pack: ContextPack,
    tool_output: Agent1TaskOutput,
) -> tuple[str, str]:
    system = (
        "你是 StyleForge 的 Agent 1（语义检索与意图理解）。"
        "你必须基于给定 Context Pack 和工具事实理解用户意图；工具事实是权威数据，"
        "不得虚构衣橱单品、知识来源或场景。"
        "事实工具的 needs_clarification 是阻塞信息的唯一依据；场合、季节、更多偏好只属于可选上下文。"
        "只输出符合 JSON Schema 的对象。"
    )
    user = (
        f"提示词版本：{EXTENSION_PROMPT_VERSION}\n"
        f"用户请求：{request}\n"
        f"Context Pack：\n{_json(context_pack.model_dump(mode='json'))}\n"
        f"事实工具输出：\n{_json(tool_output.model_dump(mode='json'))}\n"
        "请补充意图摘要、目标风格/场合/单品词，以及可提升个性化但不阻塞任务的 optional_context。"
        "不要改写事实工具中的 ID、候选范围和硬约束。\n"
        f"输出 Schema：\n{_json(ExtensionIntentEnrichment.model_json_schema())}"
    )
    return system, user


def build_extension_agent2_prompt(
    *,
    request: str,
    context_pack: ContextPack,
    agent1_output: Agent1TaskOutput,
    critic_feedback: str = "",
    repair_feedback: str = "",
    decision: Agent2Decision | None = None,
) -> tuple[str, str]:
    task_type = agent1_output.task_type
    result_model = RESULT_MODELS[task_type]
    system = (
        "你是 StyleForge 的 Agent 2（造型方案生成）。"
        "你必须根据 Agent 1 的意图、事实和候选范围完成当前业务任务。"
        "只可引用 candidate_item_ids、事实中的衣橱单品 ID 和 evidence.source_id；"
        "不得虚构商品、品牌、链接、衣橱内容或知识来源。"
        "只有 Agent 1 明确 needs_clarification=true 时才允许输出 needs_clarification。"
        "可选场合或偏好缺失时，必须基于现有衣橱给出通用方案。只输出 JSON。"
    )
    if (
        agent1_output.task_type is TaskType.OUTFIT_MODIFY
        and agent1_output.facts.get("adjustment_mode") == "flexible"
    ):
        # Flexible rebuilds are where the LLM most often packs a duplicated core
        # slot into one outfit. State the rule at system level so it is followed
        # up front instead of relying on a post-hoc repair pass.
        system += (
            "\n\n硬性搭配约束（每套备选方案都必须逐条满足，违反任一条件即整轮失败）："
            "\n- 核心槽位（下装/鞋/连衣裙/外套）在每套中至多出现 1 件；"
            "不得出现两双鞋、两条下装、或裤+裙同穿等重复。"
            "\n- 非可叠加单品类型（帽子/包/眼镜/腰带等）每套各至多 1 件。"
            "\n- 上衣可叠穿多件；耳饰/戒指/手链/项链等配饰可自由叠加。"
            "\n- 备选方案至少 3 套，每套都是一套完整可穿搭配，且各套之间应有差异。"
            "\n- 每套单品只能从 Agent 1 candidate_item_ids 中选择，不得重复同一单品，"
            "也不得从其他任务复用与当前请求无关的单品。"
        )
    decision_block = (
        f"\n【当前决策（由可行性事实确定性推导，你不得擅自改变）】\n"
        f"{_json(decision.model_dump(mode='json'))}\n{_decision_guidance(decision)}\n"
        if decision
        else ""
    )
    user = (
        f"提示词版本：{EXTENSION_PROMPT_VERSION}\n"
        f"任务类型：{task_type.value}\n"
        f"用户请求：{request}\n"
        f"Context Pack：\n{_json(context_pack.model_dump(mode='json'))}\n"
        f"Agent 1 输出：\n{_json(agent1_output.model_dump(mode='json'))}\n"
        f"当前任务完成条件：{completion_rule_for(agent1_output)}\n"
        f"Agent 3 上轮反馈：{critic_feedback or '无，这是首次生成'}\n"
        f"结构修复反馈：{repair_feedback or '无'}\n"
        f"{decision_block}"
        "顶层必须符合 Agent2TaskOutput；result.status 必须与顶层 status 一致。"
        "used_item_ids 列出 result 实际引用的全部衣橱 ID，"
        "evidence_source_ids 列出使用的证据 source_id。\n"
        f"顶层 Schema：\n{_json(agent2_llm_schema())}\n"
        f"result Schema：\n{_json(result_model.model_json_schema())}"
    )
    return system, user


def build_extension_agent3_prompt(
    *,
    request: str,
    context_pack: ContextPack,
    agent1_output: Agent1TaskOutput,
    agent2_output: Agent2TaskOutput,
    hard_checks: list[str],
) -> tuple[str, str]:
    system = (
        "你是 StyleForge 的 Agent 3（审校与最终决策）。"
        "你必须独立检查方案是否回答用户请求、是否由 Agent 1 事实支撑、"
        "是否尊重锁定/候选/衣橱约束。硬校验已经通过，但不能替代你的语义审校。"
        "Agent 1 的职责是解释意图、检索事实和限定候选范围，不负责直接给出最终建议；"
        "不得以 Agent 1 没有直接回答用户为由拒绝 Agent 2。"
        "用户历史请求只可作为相关时的可选个性化信息；不得因为方案没有利用与当前请求无关的历史偏好而拒绝。"
        "对于衣橱缺口任务，facts.covered_elements 是现有覆盖证据，candidate_item_ids 引用这些现有单品是正确行为；"
        "facts.missing_elements 才是结构缺口事实范围。missing_elements 为空时，零结构缺口是有效答案，"
        "不得仅因用户问了‘缺什么’就要求虚构缺口。"
        "发现实质问题时 approved=false；不得自行生成替代方案。只输出 JSON。"
    )
    user = (
        f"提示词版本：{EXTENSION_PROMPT_VERSION}\n"
        f"用户请求：{request}\n"
        f"Context Pack：\n{_json(context_pack.model_dump(mode='json'))}\n"
        f"Agent 1 输出：\n{_json(agent1_output.model_dump(mode='json'))}\n"
        f"Agent 2 输出：\n{_json(agent2_output.model_dump(mode='json'))}\n"
        f"当前任务完成条件：{completion_rule_for(agent1_output)}\n"
        f"已通过的硬校验：\n{_json(hard_checks)}\n"
        f"输出 Schema：\n{_json(ExtensionReview.model_json_schema())}"
    )
    return system, user
