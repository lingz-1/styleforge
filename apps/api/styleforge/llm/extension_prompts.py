"""Completion rules consumed by the extension graph."""

from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.orchestration.task_router import TaskType

EXTENSION_PROMPT_VERSION = "extension-graph-v1"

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
