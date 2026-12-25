"""Local tools registered into the current CapabilityRegistry.

Each tool is a thin adapter: pydantic input model → Environment method (or
KnowledgeRetriever) → normalized ``ToolCallResult`` observation. The exact
same facts flow through the bounded agent gate chain.

Stateful tools:
    modify_outfit  reads ``state["working_draft"]`` via ToolContext and returns
                   the new draft in ``state_updates``; the graph node persists
                   it. It never touches real session state and keeps no state
                   in the registry.

Tool registrations are *stable*: agents / requires / precondition are fixed at
harness construction. Runtime deployment is Layer 2 (``runtime_available``),
so the ``tools=`` payload changes only with real capability availability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from styleforge.agentic.observations import (
    MAX_OBSERVATION_CHARS,
    outfit_text,
    skill_observation,
    weather_observation,
    web_search_observation,
)
from styleforge.agentic.runtime.capability_registry import (
    CapabilityRegistry,
    ToolAccess,
    ToolCapability,
)
from styleforge.agentic.runtime.tool_runtime import (
    STATUS_ERROR,
    STATUS_PRECONDITION_FAILED,
    ToolCallResult,
    ToolContext,
)
from styleforge.models.agentic_contract import ModifyOp, ModifyPlan, UserIntent
from styleforge.agentic.intent_constraints import explicit_modify_target_slots
from styleforge.agentic.task_spec import intent_update
from styleforge.core.categories import OUTFIT_SLOTS, OutfitSlot, infer_slot
from styleforge.common.errors import ErrorCode

# Agent names the local tools are catalogued under.
AGENT_RESEARCH = "research"
AGENT_STYLIST = "stylist"
AGENT_STYLIST_BATCH = "stylist_batch"
AGENT_EXTENSION = "extension"
AGENT_CRITIC = "critic"
AGENT_CRITIC_BATCH = "critic_batch"
AGENT_RESEARCH_SYNTHESIZER = "research_synthesizer"

# Capability keys the Harness reports as deployed (Layer 2).
CAP_WEB_SEARCH = "web_search"
CAP_WEATHER = "weather"
CAP_KNOWLEDGE = "knowledge"
CAP_SKILLS = "skills"

_SINGLE_ITEM_SLOTS = frozenset({
    "top", "bottom", "one_piece", "footwear", "outerwear", "bag",
})


# ── input models ──────────────────────────────────────────────────────────


class InspectOutfitInput(BaseModel):
    outfit_id: str = Field(
        default="active",
        max_length=128,
        description="搭配 id；active 表示当前正在编辑的搭配",
    )


class SearchWardrobeInput(BaseModel):
    query: str = Field(min_length=1, max_length=200, description="关键词，中英文均可尝试")
    limit: int | None = Field(default=None, description="返回数量上限")
    slot: OutfitSlot | None = Field(default=None, description="只搜索指定搭配槽位")
    anchor_item_ids: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="需要与之搭配的衣橱单品 id",
    )
    exclude_item_ids: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="本次检索不得返回的单品 id",
    )

    @field_validator("slot", mode="before")
    @classmethod
    def normalize_slot(cls, value: Any) -> Any:
        normalized = str(value or "").strip().casefold()
        aliases = {
            "": None,
            "shoes": "footwear",
            "shoe": "footwear",
            "dress": "one_piece",
            "skirt": "bottom",
            "pants": "bottom",
            "trousers": "bottom",
            "jacket": "outerwear",
            "coat": "outerwear",
        }
        return aliases.get(normalized, normalized)

    @field_validator("anchor_item_ids", "exclude_item_ids", mode="before")
    @classmethod
    def normalize_item_ids(cls, value: Any) -> Any:
        if value is None or value == "":
            return []
        if isinstance(value, str):
            return [value]
        return value


class SearchWebInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=200,
        description="外部事实查询（活动/演出/展会/天气等）",
    )


class GetWeatherInput(BaseModel):
    location: str = Field(min_length=1, max_length=120, description="地点名称")
    date_expression: str = Field(
        default="",
        max_length=32,
        description="ISO 日期；空则默认近 3 天",
    )


class SearchKnowledgeInput(BaseModel):
    query: str = Field(min_length=1, max_length=200, description="知识库检索词")
    kind: Literal["style", "item"] = Field(default="style", description="知识类别")


class LoadSkillInput(BaseModel):
    skill_name: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_./-]+$",
        description="任务类型技能名，如 event_outfit_planning、fan_support_outfit",
    )


class ModifyOutfitInput(BaseModel):
    # Production uses the router-owned TaskSpec. Intent is compatibility-only
    # for direct callers without that snapshot, not another parsing stage.

    intent: UserIntent | None = Field(
        default=None,
        description="仅没有上游语义快照的兼容调用需填写；不能覆盖已确认的用户意图",
    )
    plan: ModifyPlan = Field(description="修改计划（add/remove/replace）")


# ── precondition (Layer 3) ────────────────────────────────────────────────


def _working_draft_present(state: dict[str, Any]) -> str | None:
    if state.get("working_draft") is None:
        return "当前没有正在编辑的搭配（working_draft 为空），无法执行 modify_outfit"
    return None


# ── handlers ──────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class _Wrappers:
    """Environment bound into closures; kept as one small object."""

    inspect: Any
    search_wardrobe: Any
    search_web: Any
    get_weather: Any
    load_skill: Any
    modify_outfit: Any
    knowledge: Any | None


def _fast_modify_preserve_slots(ctx: ToolContext) -> set[str]:
    """Read router-owned preservation constraints without reparsing them."""
    raw = ctx.get("semantic_preserve_slots") or []
    task_spec = ctx.get("task_spec")
    if not raw and isinstance(task_spec, dict):
        raw = task_spec.get("preserve_slots") or []
    return {str(slot) for slot in raw if str(slot) in OUTFIT_SLOTS}


def _normalize_fast_modify_plan(
    env: Any,
    draft: Any,
    plan: ModifyPlan,
    ctx: ToolContext,
) -> tuple[ModifyPlan, list[str], bool]:
    """Make a local-edit plan target-safe and idempotent.

    The semantic router remains authoritative. This guard only repairs three
    mechanically unambiguous mistakes: stale operations outside the latest
    explicitly targeted slot, add-on-single-slot expressed instead of replace,
    and replay of an operation whose desired result is already present.
    """
    request = str(ctx.get("request") or "")
    task_spec = ctx.get("task_spec")
    if not request and isinstance(task_spec, dict):
        request = str(task_spec.get("request") or "")
    target_slots = {
        str(slot)
        for slot in ctx.get("semantic_target_slots") or []
        if str(slot) in OUTFIT_SLOTS
    }
    if not target_slots:
        target_slots = set(explicit_modify_target_slots(request))
    if not target_slots:
        raw_required = ctx.get("semantic_required_slots") or []
        if not raw_required and isinstance(task_spec, dict):
            raw_required = task_spec.get("required_slots") or []
        target_slots = {
            str(slot) for slot in raw_required if str(slot) in OUTFIT_SLOTS
        }
    preserve_slots = _fast_modify_preserve_slots(ctx)

    referenced_ids = {
        str(item_id)
        for op in plan.ops
        for item_id in (op.item_id, op.replacement_item_id)
        if item_id
    }
    slot_by_id = {
        str(item.item_id): infer_slot(str(item.item_type))
        for item in draft.outfit.items
    }
    for item in env.wardrobe_items_for(sorted(referenced_ids)):
        slot_by_id[str(item.item_id)] = infer_slot(str(item.item_type))

    projected_ids = list(draft.outfit.item_ids)
    normalized_ops: list[ModifyOp] = []
    notes: list[str] = []
    target_already_satisfied = False

    def occupants(slot: str) -> list[str]:
        return [item_id for item_id in projected_ids if slot_by_id.get(item_id) == slot]

    for original in plan.ops:
        op = original
        target_id = str(op.item_id or "")
        replacement_id = str(op.replacement_item_id or "")
        result_id = replacement_id if op.action == "replace" else target_id
        slot = slot_by_id.get(result_id) or slot_by_id.get(target_id) or ""

        if slot in preserve_slots or (target_slots and slot in OUTFIT_SLOTS and slot not in target_slots):
            notes.append(f"忽略非本轮目标槽位操作：{slot or 'unknown'}")
            continue

        if op.action == "add":
            if target_id in projected_ids:
                target_already_satisfied = True
                notes.append(f"跳过已应用的 add：{target_id}")
                continue
            same_slot = occupants(slot)
            if slot in _SINGLE_ITEM_SLOTS and len(same_slot) == 1:
                op = ModifyOp(
                    action="replace",
                    item_id=same_slot[0],
                    replacement_item_id=target_id,
                    placement=op.placement,
                    reason=op.reason,
                )
                notes.append(f"将 {slot} 的 add 归一化为 replace")
                projected_ids = [
                    target_id if item_id == same_slot[0] else item_id
                    for item_id in projected_ids
                ]
            else:
                projected_ids.append(target_id)
        elif op.action == "remove":
            if target_id not in projected_ids:
                target_already_satisfied = True
                notes.append(f"跳过已应用的 remove：{target_id}")
                continue
            projected_ids = [item_id for item_id in projected_ids if item_id != target_id]
        elif op.action == "replace":
            if target_id == replacement_id or (
                target_id not in projected_ids and replacement_id in projected_ids
            ):
                target_already_satisfied = True
                notes.append(f"跳过已应用的 replace：{replacement_id}")
                continue
            target_slot = slot_by_id.get(target_id) or ""
            target_is_stale_or_wrong_slot = (
                target_id not in projected_ids
                or (target_slot and slot and target_slot != slot)
            )
            if target_is_stale_or_wrong_slot and slot in target_slots:
                same_slot = occupants(slot)
                if len(same_slot) == 1:
                    target_id = same_slot[0]
                    op = op.model_copy(update={"item_id": target_id})
                    notes.append(f"将错误或过期的 {slot} 目标重绑定到当前草稿")
            if target_id in projected_ids:
                projected_ids = [
                    replacement_id if item_id == target_id else item_id
                    for item_id in projected_ids
                ]
        normalized_ops.append(op)

    return plan.model_copy(update={"ops": normalized_ops}), notes, target_already_satisfied


def _make_handlers(env: Any, knowledge_retriever: Any | None) -> _Wrappers:
    def inspect(inp: InspectOutfitInput, ctx: ToolContext) -> ToolCallResult:
        outfit_id = (inp.outfit_id or "").strip()
        if outfit_id in ("", "active"):
            draft = ctx.get("working_draft")
            if draft is None:
                return ToolCallResult(observation="当前没有正在编辑的搭配")
            return ToolCallResult(observation=f"当前正在编辑的搭配：{outfit_text(draft.outfit)}")
        snapshot = env.inspect_outfit(outfit_id)
        if snapshot is None:
            return ToolCallResult(observation=f"未找到搭配 {outfit_id}")
        return ToolCallResult(observation=f"搭配 {snapshot.outfit_id}：{outfit_text(snapshot)}")

    def search_wardrobe(inp: SearchWardrobeInput, ctx: ToolContext) -> ToolCallResult:
        result = env.search_wardrobe(
            inp.query or "",
            inp.limit,
            slot=inp.slot or "",
            anchor_item_ids=inp.anchor_item_ids,
            exclude_item_ids=inp.exclude_item_ids,
        )
        items = [f"{item.item_id}({item.item_type}/{item.color})" for item in result.results]
        mode_label = {
            "hybrid": "语义+关键词",
            "semantic": "语义",
            "keyword": "关键词",
        }.get(result.retrieval_mode, "关键词")
        if items:
            return ToolCallResult(
                observation=(
                    f"通过{mode_label}检索找到 {result.matched} 件"
                    f"（展示前 {len(items)} 件）：" + "、".join(items)
                )
            )
        if result.diagnostics.get("pool_count") == 0:
            retry_hint = "当前衣橱没有该品类的可检索单品。"
        elif result.semantic_available:
            retry_hint = "建议换更具体的品类、颜色或风格描述重试。"
        else:
            retry_hint = "语义索引当前不可用，建议换具体关键词或英文同义词重试。"
        return ToolCallResult(
            observation=(
                f"通过{mode_label}检索未找到匹配单品（共检索 {result.matched} 件）。{retry_hint}"
            )
        )

    def search_web(inp: SearchWebInput, ctx: ToolContext) -> ToolCallResult:
        return ToolCallResult(observation=web_search_observation(env.search_web(inp.query or "")))

    def get_weather(inp: GetWeatherInput, ctx: ToolContext) -> ToolCallResult:
        return ToolCallResult(
            observation=weather_observation(
                env.get_weather(inp.location or "", inp.date_expression or "")
            )
        )

    def search_knowledge(inp: SearchKnowledgeInput, ctx: ToolContext) -> ToolCallResult:
        if knowledge_retriever is None:
            return ToolCallResult(observation="知识库未配置。可改用 search_web 或自行判断。")
        evidence, _ = knowledge_retriever.search(inp.query or "", kind=inp.kind, limit=4)
        if not evidence:
            return ToolCallResult(
                observation="知识库未找到相关条目。可改用 search_web 或自行判断。"
            )
        lines = [f"{e.section}：{e.content}" for e in evidence]
        text = "知识库检索结果（仅供知识参考）：\n" + "\n".join(lines)
        return ToolCallResult(observation=text[: MAX_OBSERVATION_CHARS * 2])

    def load_skill(inp: LoadSkillInput, ctx: ToolContext) -> ToolCallResult:
        return ToolCallResult(observation=skill_observation(env.load_skill(inp.skill_name or "")))

    def modify_outfit(inp: ModifyOutfitInput, ctx: ToolContext) -> ToolCallResult:
        batch_mode = bool(ctx.get("batch_candidate_mode"))
        draft = ctx.get("base_draft") if batch_mode else ctx.get("working_draft")
        if draft is None:
            return ToolCallResult(
                observation="当前没有正在编辑的搭配（working_draft 为空），无法执行 modify_outfit",
                status=STATUS_PRECONDITION_FAILED,
            )
        auto_submit = bool(ctx.get("auto_submit_after_modify"))
        if auto_submit and inp.intent is None and ctx.get("task_spec") is None:
            return ToolCallResult(
                observation=(
                    "普通修改任务必须在 modify_outfit.intent 中同时给出对用户消息的"
                    "语义理解（message/goal/requirements），然后再执行修改。"
                ),
                status=STATUS_ERROR, error_code=ErrorCode.TOOL_INPUT_INVALID.value,
            )
        if auto_submit and not inp.plan.ops:
            return ToolCallResult(observation="修改计划不能为空，至少需要一个 add/remove/replace 操作。",
                                  status=STATUS_ERROR, error_code=ErrorCode.TOOL_INPUT_INVALID.value)
        plan = inp.plan
        normalization_notes: list[str] = []
        target_already_satisfied = False
        if (auto_submit and not batch_mode and ctx.get("task_type") == "outfit_recommend"
                and all(op.action == "add" for op in plan.ops)):
            # A model may resend its partial draft along with the missing pieces.
            # Keep layer changes and mixed mutation plans under normal validation.
            present = {item.item_id: item for item in draft.outfit.items}
            fresh = []
            seen = set()
            for op in plan.ops:
                item = present.get(op.item_id)
                location = op.placement
                region = location.region if location else None
                layer = location.layer if location else None
                identity = (op.item_id, region, layer)
                if item and (region is None or region == getattr(item.structure, "allowed_region", None)) and (
                    layer is None or layer == draft.layers.get(item.item_id)
                ):
                    continue
                if identity not in seen:
                    fresh.append(op)
                    seen.add(identity)
            if fresh and len(fresh) < len(plan.ops):
                normalization_notes.append("已保留草稿中的单品，仅添加其余单品")
                plan = plan.model_copy(update={"ops": fresh})
        # Auto-submit is shared with recommendations. Only local edits may
        # treat the requested slots as an exclusive list of allowed changes.
        if auto_submit and not batch_mode and ctx.get("task_type", "outfit_modify") == "outfit_modify":
            plan, normalization_notes, target_already_satisfied = _normalize_fast_modify_plan(
                env, draft, plan, ctx,
            )
            if not plan.ops and not target_already_satisfied:
                return ToolCallResult(
                    observation="修改计划没有作用于本轮允许修改的目标槽位，请按最新用户要求重新规划。",
                    status=STATUS_ERROR,
                    error_code=ErrorCode.TOOL_INPUT_INVALID.value,
                )
        next_draft, issues = env.modify_outfit(draft, plan)
        if issues:
            return ToolCallResult(observation="修改未通过物理校验：" + "；".join(issues),
                                  status=STATUS_ERROR, error_code=ErrorCode.TOOL_INPUT_INVALID.value)
        if batch_mode:
            batch_drafts = list(ctx.get("batch_drafts") or [])
            batch_drafts.append(next_draft)
            state_updates: dict[str, Any] = {"batch_drafts": batch_drafts}
        else:
            state_updates = {"working_draft": next_draft}
        state_updates.update(intent_update(ctx, inp.intent))
        observation = (
            f"已生成批量候选 {len(batch_drafts)}：{outfit_text(next_draft.outfit)}。"
            if batch_mode
            else (
                f"已应用修改，新搭配：{outfit_text(next_draft.outfit)}。"
                + (("运行时归一化：" + "；".join(normalization_notes) + "。")
                   if normalization_notes else "")
                + "若此修改已满足用户目标，请直接提交，不要在已改好的单品上继续更换。"
            )
        )
        return ToolCallResult(
            observation=observation,
            state_updates=state_updates,
        )

    return _Wrappers(
        inspect=inspect,
        search_wardrobe=search_wardrobe,
        search_web=search_web,
        get_weather=get_weather,
        load_skill=load_skill,
        modify_outfit=modify_outfit,
        knowledge=search_knowledge,
    )


# ── registration ──────────────────────────────────────────────────────────


def register_local_tools(
    registry: CapabilityRegistry,
    environment: Any,
    *,
    knowledge_retriever: Any | None = None,
) -> None:
    """Register the 8 local tools in deterministic order (frozen plan list).

    ``agents`` and ``requires`` are fixed here; runtime deployment is Layer 2.
    ``environment`` and ``knowledge_retriever`` are Runtime Dependencies
    captured in handler closures — never in the serializable Execution State.
    """
    h = _make_handlers(environment, knowledge_retriever)
    tools: list[ToolCapability] = [
        ToolCapability(
            name="inspect_outfit",
            description="查看某套搭配的详情；outfit_id 不填或填 active 表示当前正在编辑的搭配",
            input_model=InspectOutfitInput,
            handler=h.inspect,
            access=ToolAccess.LOCAL_READ,
            agents=frozenset({AGENT_STYLIST, AGENT_EXTENSION}),
        ),
        ToolCapability(
            name="search_wardrobe",
            description=(
                "在用户衣橱中搜索单品；可指定搭配槽位、锚点单品和排除项，"
                "中英文查询均可，结果有数量上限"
            ),
            input_model=SearchWardrobeInput,
            handler=h.search_wardrobe,
            access=ToolAccess.LOCAL_READ,
            agents=frozenset({AGENT_STYLIST, AGENT_EXTENSION}),
        ),
        ToolCapability(
            name="search_web",
            description="联网查询实时外部事实（活动/演出/展会/天气等），服务于穿搭决策",
            input_model=SearchWebInput,
            handler=h.search_web,
            requires=frozenset({CAP_WEB_SEARCH}),
            access=ToolAccess.EXTERNAL_READ,
            egress_fields=("query",),
            agents=frozenset({AGENT_RESEARCH, AGENT_STYLIST, AGENT_EXTENSION}),
        ),
        ToolCapability(
            name="get_weather",
            description="按地点查当地天气，date_expression 可空（默认近 3 天）",
            input_model=GetWeatherInput,
            handler=h.get_weather,
            requires=frozenset({CAP_WEATHER}),
            access=ToolAccess.EXTERNAL_READ,
            egress_fields=("location", "date_expression"),
            agents=frozenset({AGENT_RESEARCH, AGENT_STYLIST}),
        ),
        ToolCapability(
            name="search_knowledge",
            description="检索本地知识库中的风格/单品知识条目",
            input_model=SearchKnowledgeInput,
            handler=h.knowledge,
            requires=frozenset({CAP_KNOWLEDGE}),
            access=ToolAccess.LOCAL_READ,
            agents=frozenset({AGENT_RESEARCH, AGENT_STYLIST, AGENT_EXTENSION}),
        ),
        ToolCapability(
            name="load_skill",
            description="加载某类任务的流程知识（如 event_outfit_planning、fan_support_outfit）",
            input_model=LoadSkillInput,
            handler=h.load_skill,
            requires=frozenset({CAP_SKILLS}),
            access=ToolAccess.LOCAL_READ,
            agents=frozenset({AGENT_RESEARCH, AGENT_STYLIST}),
        ),
        ToolCapability(
            name="modify_outfit",
            description=(
                "修改当前正在编辑的搭配（add/remove/replace，可一次多操作）；"
                "遵循上游已确认目标和约束；有语义快照时只需提交 plan，不重复解析用户需求"
            ),
            input_model=ModifyOutfitInput,
            handler=h.modify_outfit,
            access=ToolAccess.LOCAL_STATE_WRITE,
            agents=frozenset({AGENT_STYLIST, AGENT_STYLIST_BATCH}),
            precondition=_working_draft_present,
        ),
    ]
    for tool in tools:
        registry.register_tool(tool)
