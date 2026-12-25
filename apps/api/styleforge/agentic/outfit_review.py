"""Shared grounded outfit review protocol for recommendation and item styling."""

from __future__ import annotations

import re
from styleforge.agentic.event_guidance import event_guidance
from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError

from styleforge.agentic.review_policy import review_assessment
from styleforge.agentic.review_scope import decision_trace, review_scope
from styleforge.agentic.runtime.agent_runtime import AgentRuntime, ContextLimitError
from styleforge.agentic.task_spec import task_spec_state
from styleforge.agentic.tools.local_tools import AGENT_CRITIC_BATCH
from styleforge.core.categories import infer_slot
from styleforge.core.rubric import dimension_keys, normalize_weights, rubric_text
from styleforge.llm.client import LlmInvalidJson, LlmSchemaViolation, LlmUnavailable
from styleforge.models.agentic_contract import (
    ReviewDimensionScores,
    ReviewResult,
    RevisionDirective,
)
from styleforge.orchestration.semantic_constraints import normalize_evidence, slot_choice_issues
from styleforge.services.requirement_evidence import (
    CandidateEvidenceMatrix,
    build_candidate_evidence_matrix,
)
from styleforge.services.outfit_delivery import review_text_has_functional_caveat


def _required_sources(goals):
    for goal in goals:
        data = goal if isinstance(goal, dict) else goal.model_dump() if hasattr(goal, "model_dump") else {}
        if data.get("priority") == "required":
            yield data.get("slot"), str(data.get("source_text") or "")


def _unresolved_function(texts, goals):
    comfort = any(re.search(r"舒服|舒适|久站|久走", source) for _, source in _required_sources(goals))
    for text in texts:
        if re.search(
            r"(?<!不)(?<!并非)难(?:以)?腾(?:出)?(?:双)?手|腾手(?:性|能力)?(?:不足|受限)|"
            r"(?:久站|行走|久走|活动)(?:舒适性|安全性)?(?:有风险|受限)", text,
        ):
            return True
        if comfort and re.search(
            r"(?:舒适[度性]?|舒服)(?:仍|尚|还)?(?:未知|未确认|无法确认|不能确认|不确定|有风险|证据不足)", text,
        ):
            return True
    return False


def _layer_gap(goals, items):
    """A removable layer needs an underlying garment or explicit convertible construction."""
    if not any(slot == "outfit" and re.fullmatch(r"(?:能|可|方便|便于)?(?:层叠|分层|叠穿)穿脱", source)
               for slot, source in _required_sources(goals)):
        return False
    layers = [i for i in items if infer_slot(i.item_type) in {"top", "one_piece", "outerwear"}]
    if len({i.item_id for i in layers}) >= 2:
        return False
    return not any(re.search(
        r"两件套|二件套|可拆卸内胆|可拆内胆|三合一|removable lin(?:er|ing)|3.in.1|two.piece",
        f"{i.name} {getattr(i, 'description', '')}", re.I,
    ) for i in layers)


class ReviewFactCheck(BaseModel):
    """A verifiable inventory, not a model-authored source of item facts."""

    model_config = ConfigDict(extra="forbid")
    item_ids: list[str]
    missing_required_slots: list[str]


class IntentEvidenceCheck(BaseModel):
    """Link each interpreted requirement to concrete item evidence."""

    model_config = ConfigDict(extra="forbid")
    requirement_index: int = Field(ge=0)
    status: Literal["supported", "contradicted", "unknown"]
    item_ids: list[str]
    evidence: str = Field(min_length=1)


ItemPosition = Annotated[int, Field(strict=True, ge=1)]


class CompactReviewFactCheck(BaseModel):
    """Wire-only positions in the displayed candidate, never global IDs."""

    model_config = ConfigDict(extra="forbid")
    item_indices: list[ItemPosition]
    missing_required_slots: list[str]


class CompactIntentEvidenceCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    requirement_index: int = Field(strict=True, ge=0)
    status: Literal["supported", "contradicted", "unknown"]
    item_indices: list[ItemPosition]
    evidence: str = Field(min_length=1)


EvidenceStatus = Literal["supported", "contradicted", "unknown"]
EvidenceIndex = Annotated[int, Field(strict=True, ge=0)]
EvidenceNote = Annotated[str, Field(min_length=1, max_length=60)]
DimensionScore = Annotated[int, Field(strict=True, ge=1, le=10)]


class CompactIntentEvidenceRow(RootModel[tuple[EvidenceIndex, EvidenceStatus, list[ItemPosition], EvidenceNote]]):
    """A fixed wire row, expanded to the existing named storage fields."""

    model_config = ConfigDict(str_strip_whitespace=True)


class CompactDimensionScores(RootModel[tuple[DimensionScore, DimensionScore, DimensionScore,
                                           DimensionScore, DimensionScore]]):
    """Scores in the canonical rubric order, without repeated wire keys."""


def _visible_comfort_indices(state, requirements):
    """Allow a disclosed comfort caveat only for isolated visual-fit excerpts."""
    blocked = set()
    eligible = set()
    for key in ("semantic_fit_goals", "semantic_item_constraints", "semantic_slot_choices"):
        for raw in state.get(key) or []:
            goal = raw if isinstance(raw, dict) else raw.model_dump()
            source = str(goal.get("source_text") or "").strip()
            if (key == "semantic_fit_goals" and goal.get("evidence_basis") == "visible_assessment"
                    and goal.get("slot") in ("footwear", "outfit", "bottom", "one_piece")
                    and re.fullmatch(
                        r"(?:我|明天|后面|之后|还|得|要|需要|会|可能|比较|适合|长时间|一直|得去){0,8}"
                        r"(?:久[站坐走]|站着(?:讲|聊)?|站立|站|坐着?|走很多路|走|(?:鞋子?|脚感)?(?:舒适|舒服)点?)"
                        r"(?:[一二三四五六七八九十两半\d]+个?(?:小时|分钟)|挺久|很久)?[。！!]?", source)):
                eligible.add(source)
            else:
                blocked.add(source)
    return {i for i, text in enumerate(requirements) if i and text in eligible - blocked}


def review_requirements(state: dict[str, Any], intent: Any = None) -> list[str]:
    """Review the original request and grounded semantic excerpts, not plans."""
    assignments = state.get("candidate_scenario_assignments") or []
    if assignments:
        mapping = "；".join(
            f"候选{index}→{scenario}" for index, scenario in enumerate(assignments, 1)
        )
        return [
            "逐套仅评估 candidate_scenario_assignments 中分配给该候选的场景；"
            f"映射为 {mapping}；整体场景覆盖由集合层检查，不要求单套同时满足全部场景，"
            "不得因未覆盖其他候选的场景而扣分或拒绝。"
        ]
    request = str(state.get("request") or getattr(intent, "message", ""))
    # Cross-outfit similarity cannot be established from a single candidate.
    single = re.sub(
        r"(?:^|[，,；;。])\s*(?:这)?(?:几|三|两|[23])套(?:搭配)?(?:别都像同一身|不要太像|别太像|要有区别|尽量不同)\s*(?=[，,；;。！？!?]|$)",
        "", request,
    )
    request = single if single.strip(" ，,；;。！？!?") else "提供一套完整搭配"
    requirements = [request]
    from styleforge.orchestration.scenario_stages import consecutive_stages
    requirements.extend(stage for stage in consecutive_stages(request) if stage != request)
    normalized_request = normalize_evidence(request)
    conditional = {slot for choice in state.get("semantic_slot_choices") or [] for slot in choice["slots"]}
    conditional.difference_update(state.get("semantic_required_slots") or [])
    for constraint in [*(state.get("semantic_item_constraints") or []), *(state.get("semantic_fit_goals") or []),
                       *(state.get("semantic_slot_choices") or [])][:20]:
        if isinstance(constraint, dict) and constraint.get("slot") in conditional:
            # The original request and full OR excerpt cover conditional
            # attributes without requiring an unchosen option in each outfit.
            continue
        source = str(constraint.get("source_text", "") if isinstance(constraint, dict)
                     else getattr(constraint, "source_text", "")).strip()
        if source and normalize_evidence(source) in normalized_request and source not in requirements:
            requirements.append(source)
    rule = event_guidance(state).review_rule()
    if rule:
        requirements.append(rule)
    return requirements


def _scenario_scope_error(
    review: BatchReview,
    *,
    assigned_scenario: str,
    requested_scenarios: list[str],
) -> str:
    """Detect Critic penalties that belong to another candidate's scenario."""
    if not assigned_scenario:
        return ""
    text = " ".join([
        review.feedback,
        review.evidence_summary,
        *review.issues,
    ])
    negative_markers = (
        "未覆盖", "未体现", "不适合", "缺少", "无法", "不能", "场景覆盖窄",
        "does not cover", "not suitable", "missing", "cannot",
    )
    if not any(marker in text for marker in negative_markers):
        return ""
    unrelated = [
        scenario for scenario in requested_scenarios
        if scenario != assigned_scenario and scenario and scenario in text
    ]
    if not unrelated:
        return ""
    return (
        f"候选只应评估分配场景“{assigned_scenario}”，不得因未覆盖其他场景"
        f"（{'、'.join(unrelated)}）而扣分"
    )


class BatchReview(BaseModel):
    """One indexed review returned by the Batch Critic."""

    model_config = ConfigDict(extra="forbid")

    candidate_index: int = Field(strict=True, ge=1)
    approved: bool
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""
    evidence_summary: str = ""
    dimension_scores: ReviewDimensionScores
    # Legacy stored responses remain readable but are explicitly unverified.
    fact_check: ReviewFactCheck | None = None
    intent_checks: list[IntentEvidenceCheck] | None = None
    revision_directive: RevisionDirective | None = None

    def as_review_result(self) -> ReviewResult:
        unverified = self.fact_check is None or not self.intent_checks
        unsupported = [check for check in self.intent_checks or [] if check.status != "supported"]
        return ReviewResult(
            approved=self.approved and not unsupported and not unverified,
            issues=[*self.issues, *["需求证据未确认：" + check.evidence for check in unsupported],
                    *(["缺少单品事实或需求证据审校，不能标记为已批准"] if unverified else [])],
            feedback=self.feedback or self.evidence_summary,
            dimension_scores=self.dimension_scores,
            revision_directive=self.revision_directive,
        )


_COLORS = {"white": "白", "black": "黑", "red": "红", "blue": "蓝", "green": "绿",
           "grey": "灰", "gray": "灰", "pink": "粉", "yellow": "黄", "purple": "紫",
           "orange": "橙", "brown": "棕"}
_GARMENTS = {"运动鞋": "footwear", "高跟鞋": "footwear", "皮鞋": "footwear", "鞋": "footwear",
             "靴": "footwear", "包": "bag", "手袋": "bag", "上衣": "top", "衬衫": "top",
             "外套": "outerwear", "长裤": "bottom", "裤": "bottom", "半裙": "bottom",
             "连衣裙": "one_piece"}
_COLOR_CLAIM = re.compile(
    r"(?:^|[，、。；：\s与和配搭及用穿])(?P<color>[白黑红蓝绿灰粉黄紫橙棕])色?(?:的)?"
    r"(?P<garment>" + "|".join(_GARMENTS) + r")(?!带|底|跟|扣|边|面)"
)


def _ground_review_colors(review: BatchReview, items: list[Any]) -> tuple[BatchReview, list[str]]:
    """Remove contradicted color claims without inventing a new aesthetic judgment."""
    slots: dict[str, list[str]] = {}
    for item in items:
        color = str(item.color or "").strip().lower().removesuffix("色")
        slots.setdefault(infer_slot(item.item_type), []).append(_COLORS.get(color, color))
    conflicts = []

    def clean(text: str) -> str:
        def replace(match: re.Match) -> str:
            garment = match["garment"]
            colors = slots.get(_GARMENTS[garment], [])
            if len(colors) != 1 or colors[0] not in _COLORS.values() or colors[0] == match["color"]:
                return match[0]
            prefix = match[0][:match.start("color") - match.start()]
            conflicts.append(match[0][len(prefix):])
            return prefix + garment
        return _COLOR_CLAIM.sub(replace, text)

    updates = {"evidence_summary": clean(review.evidence_summary), "feedback": clean(review.feedback),
               "issues": [clean(issue) for issue in review.issues]}
    return review.model_copy(update=updates), list(dict.fromkeys(conflicts))


class BatchReviewEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviews: list[BatchReview]
    preference_order: list[int] = Field(default_factory=list)


class DirectiveRepair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_index: int = Field(strict=True, ge=1)
    action: Literal["revise", "blocked"]
    revision_directive: RevisionDirective
    reason: str = Field(min_length=1, max_length=160)


class DirectiveRepairEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repairs: list[DirectiveRepair]


_SLOT_VALUES = ["top", "bottom", "one_piece", "footwear", "outerwear", "bag", "accessory"]
_REVISION_DIRECTIVE_WIRE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "preserve_slots": {
            "type": "array", "maxItems": 7, "uniqueItems": True,
            "items": {"type": "string", "enum": _SLOT_VALUES},
        },
        "replace_slots": {
            "type": "array", "maxItems": 3, "uniqueItems": True,
            "items": {"type": "string", "enum": _SLOT_VALUES},
        },
        "replacement_goals": {
            "type": "array", "maxItems": 3,
            "items": {"type": "string", "maxLength": 80},
        },
    },
    "required": ["preserve_slots", "replace_slots", "replacement_goals"],
    "additionalProperties": False,
}


_BATCH_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "candidate_index": {"type": "integer", "minimum": 1},
                    "intent_checks": {
                        "type": "array", "minItems": 1,
                        "items": CompactIntentEvidenceRow.model_json_schema(),
                    },
                    "evidence_summary": {"type": "string", "maxLength": 100},
                    "dimension_scores": CompactDimensionScores.model_json_schema(),
                    "approved": {"type": "boolean"},
                    "issues": {"type": "array", "maxItems": 3,
                               "items": {"type": "string", "maxLength": 100}},
                    "feedback": {"type": "string", "maxLength": 160},
                    "revision_directive": _REVISION_DIRECTIVE_WIRE_SCHEMA,
                },
                "required": [
                    "candidate_index", "intent_checks", "evidence_summary",
                    "dimension_scores", "approved", "issues", "feedback",
                    "revision_directive",
                ],
                "additionalProperties": False,
            },
        },
        "preference_order": {"type": "array", "items": {"type": "integer", "minimum": 1}},
    },
    "required": ["reviews", "preference_order"],
    "additionalProperties": False,
}

# Keep the normalized/storage contract stable; compact only the provider wire.
_REVIEW_WIRE_FIELDS = (
    "candidate_index", "intent_checks", "evidence_summary", "dimension_scores",
    "approved", "issues", "feedback", "revision_directive",
)


def _bounded_batch_critic_schema(
    candidate_count: int, requirement_count: int, *, positional: bool = False,
) -> dict[str, Any]:
    """Bind the provider contract to this exact review cohort."""
    if candidate_count < 1 or requirement_count < 1:
        raise ValueError("Batch review requires candidates and intent requirements")
    schema = deepcopy(_BATCH_CRITIC_SCHEMA)
    reviews = schema["properties"]["reviews"]
    reviews["minItems"] = reviews["maxItems"] = candidate_count
    review_items = reviews["items"]
    candidate_indices = list(range(1, candidate_count + 1))
    review_items["properties"]["candidate_index"] = {
        "type": "integer", "enum": candidate_indices,
    }
    checks = review_items["properties"]["intent_checks"]
    checks["minItems"] = checks["maxItems"] = requirement_count
    checks["items"]["prefixItems"][0] = {
        "type": "integer", "enum": list(range(requirement_count)),
    }
    preference = schema["properties"]["preference_order"]
    preference["minItems"] = preference["maxItems"] = candidate_count
    preference["uniqueItems"] = True
    preference["items"] = {"type": "integer", "enum": candidate_indices}
    if positional:
        # Match the ordered rows specified in critic_batch.md without changing
        # any leaf constraints, validation or the normalized storage format.
        fields = review_items["properties"]
        directive = fields["revision_directive"]["properties"]
        fields["revision_directive"] = {
            "type": "array", "minItems": 3, "maxItems": 3, "items": False,
            "prefixItems": [directive[key] for key in (
                "preserve_slots", "replace_slots", "replacement_goals",
            )],
        }
        reviews["items"] = {
            "type": "array", "minItems": 8, "maxItems": 8, "items": False,
            "prefixItems": [fields[key] for key in _REVIEW_WIRE_FIELDS],
        }
    return schema


def _intent_check_index(check: Any) -> int | None:
    if isinstance(check, list) and check and type(check[0]) is int:
        return check[0]
    if isinstance(check, dict) and type(check.get("requirement_index")) is int:
        return check["requirement_index"]
    return None


def _review_rows(payload: dict[str, Any]) -> list:
    rows = payload.get("reviews", [])
    if not isinstance(rows, list) or any(not isinstance(r, (dict, list)) for r in rows):
        raise ValueError("Critic reviews must be an array of objects or ordered rows")
    return rows


def normalize_compact_reviews(
    payload: dict[str, Any], candidates: list[dict[str, Any]], *, requirement_count: int | None = None,
    wire_repairs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve checked positions before applying the existing ID validators."""
    normalized = dict(payload)
    reviews = []
    for raw in _review_rows(payload):
        if isinstance(raw, list):
            # Some providers flatten the final three-array directive. Only
            # regroup an unambiguous, fully typed tail; never infer missing data.
            if (len(raw) == 10 and type(raw[0]) is int and isinstance(raw[6], str)
                    and all(isinstance(v, list) for v in raw[7:])
                    and all(isinstance(s, str) and s in _SLOT_VALUES for s in raw[7]+raw[8])
                    and len(raw[7]) <= 7 and len(raw[8]) == len(raw[9]) <= 3
                    and all(isinstance(s, str) and s.strip() for s in raw[9])):
                if wire_repairs is not None:
                    wire_repairs.append({"candidate_index": raw[0], "field": "revision_directive",
                                         "repair": "regroup_flat_directive"})
                raw = [*raw[:7], raw[7:]]
            if len(raw) != len(_REVIEW_WIRE_FIELDS):
                type_signature = ",".join(type(value).__name__ for value in raw)
                raise ValueError(
                    "Critic review row must contain exactly eight fields; "
                    f"got {len(raw)}; types={type_signature}"
                )
            review = dict(zip(_REVIEW_WIRE_FIELDS, raw, strict=True))
        else:
            review = dict(raw)
        directive = review.get("revision_directive")
        if isinstance(directive, list):
            if len(directive) != 3:
                raise ValueError("Critic revision directive must contain exactly three fields")
            review["revision_directive"] = dict(zip(
                ("preserve_slots", "replace_slots", "replacement_goals"), directive, strict=True,
            ))
            directive = review["revision_directive"]
        if isinstance(directive, dict):
            preserve_slots = directive.get("preserve_slots")
            replace_slots = directive.get("replace_slots")
            replacement_goals = directive.get("replacement_goals")
            oversized = (
                isinstance(preserve_slots, list) and len(preserve_slots) > 7
                or isinstance(replace_slots, list) and len(replace_slots) > 3
                or isinstance(replacement_goals, list) and len(replacement_goals) > 3
            )
            if oversized:
                # Revision actions are optional downstream guidance. A malformed
                # action must not discard otherwise valid scores and evidence.
                review["revision_directive"] = None
                directive = None
                if wire_repairs is not None:
                    wire_repairs.append({
                        "candidate_index": review.get("candidate_index"),
                        "field": "revision_directive",
                        "repair": "drop_oversized_optional_directive",
                    })
        index = review.get("candidate_index")
        if type(index) is not int or not 1 <= index <= len(candidates):
            reviews.append(review)
            continue
        entry = candidates[index - 1]
        outfit = entry.get("outfit")
        items = list(getattr(outfit, "items", None) or [])
        ids = list(getattr(outfit, "item_ids", None) or entry.get("item_ids") or [])
        if isinstance(review.get("dimension_scores"), list):
            vector = CompactDimensionScores.model_validate(review["dimension_scores"]).root
            review["dimension_scores"] = dict(zip(dimension_keys(), vector, strict=True))

        def resolve(positions: list[int]) -> list[str]:
            if any(position > len(ids) for position in positions):
                raise ValueError("Critic evidence position is outside the current candidate")
            return [ids[position - 1] for position in positions]

        directive = review.get("revision_directive")
        if isinstance(directive, dict):
            for field in ("preserve_slots", "replace_slots"):
                values = directive.get(field)
                if not isinstance(values, list) or not any(
                    type(value) is int
                    or (isinstance(value, str) and (value != value.strip() or not value.strip()))
                    for value in values
                ):
                    continue
                if any(type(value) is int for value in values) and (not items or len(items) != len(ids)):
                    raise ValueError("Critic slot positions require the current candidate item facts")
                normalized_slots: list[Any] = []
                repaired_value_count = 0
                for value in values:
                    if type(value) is int:
                        if not 1 <= value <= len(items):
                            raise ValueError("Critic slot position is outside the current candidate")
                        value = infer_slot(str(items[value - 1].item_type))
                        repaired_value_count += 1
                    elif isinstance(value, str):
                        stripped = value.strip()
                        if not stripped:
                            repaired_value_count += 1
                            continue
                        if stripped != value:
                            repaired_value_count += 1
                            value = stripped
                    if value not in normalized_slots:
                        normalized_slots.append(value)
                directive[field] = normalized_slots
                if wire_repairs is not None:
                    wire_repairs.append({
                        "candidate_index": index,
                        "field": f"revision_directive.{field}",
                        "repair": "normalize_slot_wire_values",
                        "repaired_value_count": repaired_value_count,
                    })

        fact = review.get("fact_check")
        if isinstance(fact, dict) and "item_indices" in fact:
            checked = CompactReviewFactCheck.model_validate(fact)
            review["fact_check"] = {"item_ids": resolve(checked.item_indices),
                                    "missing_required_slots": checked.missing_required_slots}
        if review.get("intent_checks") is not None:
            checks = []
            for check in review["intent_checks"]:
                requirement_index = _intent_check_index(check)
                if (requirement_count is not None and requirement_index is not None
                        and not 0 <= requirement_index < requirement_count):
                    # The authoritative requirement list is assembled by the
                    # system. A Critic may assess it, but cannot append goals.
                    continue
                if isinstance(check, list):
                    requirement_index, status, positions, evidence = CompactIntentEvidenceRow.model_validate(check).root
                    checks.append({"requirement_index": requirement_index, "status": status,
                                   "item_ids": resolve(positions), "evidence": evidence})
                elif isinstance(check, dict) and "item_indices" in check:
                    checked = CompactIntentEvidenceCheck.model_validate(check)
                    checks.append({"requirement_index": checked.requirement_index,
                                   "status": checked.status, "item_ids": resolve(checked.item_indices),
                                   "evidence": checked.evidence})
                else:
                    checks.append(check)
            review["intent_checks"] = checks
        reviews.append(review)
    normalized["reviews"] = reviews
    return normalized


class BatchOutfitReviewer:
    """Shared bounded semantic review for already grounded outfit slates."""

    def __init__(
        self, runtime: AgentRuntime, diagnostics: list[dict[str, Any]] | None = None,
        *, agent: str = AGENT_CRITIC_BATCH,
    ) -> None:
        self.runtime = runtime
        self.agent = agent
        self.review_diagnostics = diagnostics if diagnostics is not None else []

    def repair_directives(self, state, candidates, intent) -> dict[str, Any]:
        """Fill actions only; preserve all reviewed facts, scores and cohorts."""
        diagnostic: dict[str, Any] = {"status": "started", "candidate_count": len(candidates)}
        if not self.runtime.can_afford_calls(1, agents=(self.agent,), call_scales=(0.4,)):
            return {**diagnostic, "status": "budget_skipped"}
        schema = DirectiveRepairEnvelope.model_json_schema()
        schema["properties"]["repairs"].update(minItems=len(candidates), maxItems=len(candidates))
        schema["$defs"]["DirectiveRepair"]["properties"]["candidate_index"] = {
            "type": "integer", "enum": list(range(1, len(candidates) + 1)),
        }
        feedback = [
            f"候选{index}已被拒绝；原问题={entry['review'].get('issues', [])}；"
            f"原反馈={entry['review'].get('feedback', '')}；"
            f"原维度分={entry['review'].get('dimension_scores', {})}"
            for index, entry in enumerate(candidates, 1)
        ]
        compact = getattr(getattr(self.runtime, "structured_context", None), "mode", "") == "repair_only"
        allowed = []
        if compact:
            fixed = set(state.get("fixed_item_ids") or [])
            for i, entry in enumerate(candidates):
                items = entry["outfit"].items
                protected = {infer_slot(item.item_type) for item in items if item.item_id in fixed}
                protected.update(state.get("semantic_preserve_slots") or [])
                slots = {infer_slot(item.item_type) for item in items} - protected
                allowed.append(slots)
                feedback[i] += "；该候选可替换清单=" + ",".join(sorted(slots))
        repair_state = {**state, "user_intent": intent, "batch_candidates": candidates,
                        "batch_review_context": {
                            "phase": "directive_repair", "intent_requirements": review_requirements(state, intent),
                            "protocol_feedback": feedback,
                        },
                        "goal": "只补全已拒绝候选的最小可执行修订指令，不复评、不改分、不改批准结果。"}
        bundle = self.runtime.assemble_bundle(self.agent, repair_state, tools=[], output_schema=schema)
        guarded = self.runtime.guard.check(bundle)
        if guarded.bundle is None:
            return {**diagnostic, "status": "context_limit"}
        try:
            with self.runtime.llm_scope(self.agent):
                payload, _ = self.runtime.llm.chat_json(
                    system=guarded.bundle.system_text + "\n本次仅执行 directive_repair 协议，输出 repairs；"
                    "不要输出 reviews、分数或批准结果。action=revise 时给出具体替换槽位与一一对应目标，"
                    "与保留槽位不重叠，不替换固定单品；未提及的槽位默认保留。"
                    "无法给出可执行修改时用 blocked，并解释原因，不猜测指令。",
                    user=guarded.bundle.model_user_message, json_schema=schema,
                )
            repaired = DirectiveRepairEnvelope.model_validate(payload)
            indexed = {r.candidate_index: r for r in repaired.repairs}
            if len(repaired.repairs) != len(candidates) or set(indexed) != set(range(1, len(candidates) + 1)):
                raise ValueError("Directive repair indices must cover this batch exactly")
            for index, entry in enumerate(candidates, 1):
                row = indexed[index]
                directive = row.revision_directive
                slots = directive.replace_slots
                fixed = set(state.get("fixed_item_ids") or [])
                fixed_slots = {infer_slot(item.item_type) for item in entry["outfit"].items if item.item_id in fixed}
                if row.action == "revise" and (
                    not slots or len(slots) != len(set(slots))
                    or (compact and not set(slots) <= allowed[index - 1])
                    or len(slots) != len(directive.replacement_goals)
                    or any(not goal.strip() for goal in directive.replacement_goals)
                    or set(slots).intersection([*directive.preserve_slots, *fixed_slots,
                                                *(state.get("semantic_preserve_slots") or [])])
                ):
                    raise ValueError("Directive repair has no safe executable action")
                if row.action == "blocked" and slots:
                    raise ValueError("Blocked directive cannot contain replacements")
            # Atomic commit: a malformed response cannot partly modify entries.
            for index, entry in enumerate(candidates, 1):
                row = indexed[index]
                if row.action == "revise":
                    entry["review"] = {**entry["review"], "revision_directive": row.revision_directive.model_dump()}
                entry["_directive_repair_status"] = row.action
            return {**diagnostic, "status": "completed", "repairs": [r.model_dump() for r in repaired.repairs]}
        except (ValueError, LlmUnavailable, ContextLimitError) as error:
            return {**diagnostic, "status": "failed_preserved_original", "error_type": type(error).__name__}

    @staticmethod
    def _neutral_degraded_review(reason: str) -> ReviewResult:
        """Keep grounded candidates when optional batch review cannot close."""
        return ReviewResult(
            approved=False,
            issues=[reason],
            feedback="批量审校未完成，保留通过结构和约束校验的候选。",
            dimension_scores=ReviewDimensionScores(
                request_relevance=5,
                request_specificity=5,
                outfit_coordination=5,
                wearability=5,
                freshness=5,
            ),
        )

    def review(
        self, state: dict[str, Any], candidates: list[dict[str, Any]], intent: Any,
        *, phase: str = "candidate_pool", retained=None, previous=None,
        allow_protocol_repair: bool = True,
    ) -> list[ReviewResult] | None:
        """Repair review protocol once without regenerating any outfits.

        Commit a fully verified repair as one cohort, or keep the complete
        first pass. Never combine numeric scores from separate model calls.
        Transport failures are not quality failures.
        """
        canonical = task_spec_state(state.get("task_spec"))
        state = {**state, **canonical}
        if canonical:
            intent = canonical["user_intent"]
        kwargs = dict(phase=phase, retained=retained, previous=previous)
        diagnostic_start = len(self.review_diagnostics)
        try:
            reviews = self._review_once(state, candidates, intent, **kwargs)
        except (ValueError, LlmInvalidJson, LlmSchemaViolation) as error:
            reviews = None
            if len(self.review_diagnostics) == diagnostic_start:
                self.review_diagnostics.append({"candidate_count": len(candidates)})
            if isinstance(error, ValidationError) and error.title == CompactIntentEvidenceRow.__name__:
                if any(e["type"] == "string_too_long" and e["loc"] == (3,) for e in error.errors()):
                    self.review_diagnostics[-1]["evidence_too_long"] = True
            self.review_diagnostics[-1].update(
                status="schema_invalid",
                error_type=type(error).__name__,
                error=str(error)[:1200],
            )
        first_diagnostic = dict(self.review_diagnostics[-1])
        valid = {i for i, entry in enumerate(candidates)
                 if reviews is not None and entry.get("_review_fact_status") == "verified"}
        if len(valid) == len(candidates):
            return reviews
        if not allow_protocol_repair:
            return None
        if not self.runtime.can_afford_calls(1, agents=(self.agent,)):
            self.review_diagnostics[-1]["protocol_repair"] = "budget_skipped"
            return reviews
        original_metadata = [deepcopy({key: value for key, value in entry.items()
                              if key.startswith(("_review_", "_critic_", "_only_", "_constraint_veto"))}) for entry in candidates]
        errors = [error for row in first_diagnostic.get("reviews", [])
                  for error in row.get("fact_check", {}).get("errors", [])]
        if first_diagnostic.get("evidence_too_long"):
            errors.append("intent_checks 第 4 列证据超长。每条压缩至 60 字以内，保留事实、风险和单品引用。")
        if first_diagnostic.get("status") == "invalid_candidate_indices":
            errors.append(f"上次编号 {first_diagnostic.get('returned_indices')} 无效。reviews 只能有 "
                          f"{len(candidates)} 行，编号依次为 {list(range(1, len(candidates)+1))}。"
                          "原始搭配与历史方案仅作参照，不得单独输出审校行。")
        repair_state = {**state, "review_protocol_feedback": list(dict.fromkeys(errors)) or [
            "审校 JSON 或候选索引不符合协议；逐套核对本轮索引、字段和证据引用。",
        ]}
        try:
            repaired = self._review_once(repair_state, candidates, intent, **kwargs)
        except (
            ValueError,
            LlmInvalidJson,
            LlmSchemaViolation,
            LlmUnavailable,
            ContextLimitError,
        ) as error:
            repaired = None
            self.review_diagnostics[-1].update(status="repair_failed", error_type=type(error).__name__)
        complete = (repaired is not None and len(repaired) == len(candidates)
                    and all(entry.get("_review_fact_status") == "verified" for entry in candidates))
        if complete:
            self.review_diagnostics[-1].update(protocol_repair="completed", protocol_attempts=2,
                                               score_cohort_policy="atomic_replacement")
            return repaired
        for index in range(len(candidates)):
            entry = candidates[index]
            for key in list(entry):
                if key.startswith(("_review_", "_critic_", "_only_", "_constraint_veto")):
                    entry.pop(key)
            entry.update(original_metadata[index])
        final = dict(self.review_diagnostics[-1])
        # Keep failed-attempt diagnostics as evidence, but identify the exact
        # rows and preference order actually returned to the selector.
        final.update(protocol_repair="failed_preserved_original", protocol_attempts=2,
                     score_cohort_policy="preserved_first_pass",
                     effective_reviews=deepcopy(first_diagnostic.get("reviews", [])),
                     effective_preference_order=list(first_diagnostic.get("preference_order") or []))
        self.review_diagnostics[-1] = final
        return reviews

    def _review_once(
        self,
        state: dict[str, Any],
        candidates: list[dict[str, Any]],
        intent: Any,
        *,
        phase: str = "candidate_pool",
        retained: list[dict[str, Any]] | None = None,
        previous: list[dict[str, Any]] | None = None,
    ) -> list[ReviewResult] | None:
        scored_sets = {tuple(sorted(entry.get("item_ids") or [])) for entry in candidates}
        seen = set(scored_sets)

        def reference_sets(entries: list[dict[str, Any]] | None) -> list[list[str]]:
            result = []
            for entry in entries or []:
                outfit = entry.get("outfit")
                ids = list(getattr(outfit, "item_ids", None) or entry.get("item_ids") or [])
                signature = tuple(sorted(ids))
                if not ids or signature in seen:
                    continue
                seen.add(signature)
                result.append(ids)
                if len(result) >= 6:
                    break
            return result

        assignments = list(state.get("candidate_scenario_assignments") or [])
        requested_scenarios = list(state.get("requested_scenarios") or [])
        review_context = {
            "phase": phase, "target_count": state.get("batch_target_count", 3),
            "retained_item_sets": reference_sets(retained),
            "previous_item_sets": reference_sets(previous),
            "intent_requirements": review_requirements(state, intent),
        }
        if phase == "style_advice" and state.get("style_brief"):
            review_context["style_brief"] = state["style_brief"]
        if assignments:
            review_context["candidate_scenario_assignments"] = assignments

        def candidate_fit_goals(index: int) -> list[Any]:
            goals = list(state.get("semantic_fit_goals") or [])
            if not assignments or index > len(assignments):
                return goals
            assigned = normalize_evidence(str(assignments[index - 1]))
            known = [normalize_evidence(str(scene)) for scene in requested_scenarios]
            selected = []
            for goal in goals:
                source = str(goal.get("source_text", "") if isinstance(goal, dict)
                             else getattr(goal, "source_text", ""))
                normalized = normalize_evidence(source)
                mentioned = [scene for scene in known if scene and scene in normalized]
                if not mentioned or assigned in mentioned:
                    selected.append(goal)
            return selected

        evidence_matrices = [
            build_candidate_evidence_matrix(
                candidate_index=index,
                items=list(getattr(entry.get("outfit"), "items", None) or []),
                fit_goals=candidate_fit_goals(index),
                requirements=review_context["intent_requirements"],
            )
            for index, entry in enumerate(candidates, 1)
        ]
        if any(matrix.rows for matrix in evidence_matrices):
            review_context["evidence_matrices"] = [
                matrix.model_dump(mode="json") for matrix in evidence_matrices
            ]
        if state.get("fixed_item_ids"):
            review_context["fixed_item_ids"] = list(state["fixed_item_ids"])
        if state.get("task_type") == "outfit_modify" and state.get("base_draft") is not None:
            original = state["base_draft"].outfit
            # Preserve the router's scope even when there are no product evidence rows.
            scope = []
            for goal in state.get("semantic_fit_goals") or []:
                row = goal if isinstance(goal, dict) else goal.model_dump()
                if row.get("slot") and row.get("evidence_basis"):
                    scope.append({key: row.get(key) for key in (
                        "source_text", "slot", "goal", "priority", "evidence_basis",
                    )})
            if scope:
                review_context["modify_fit_goals"] = scope
            review_context["original_items"] = [item.model_dump(mode="json") for item in original.items]
            review_context["preserved_item_ids"] = [item.item_id for item in original.items
                                                    if infer_slot(item.item_type) in (state.get("semantic_preserve_slots") or [])]
        if state.get("review_protocol_feedback"):
            review_context["protocol_feedback"] = state["review_protocol_feedback"]
        diagnostic: dict[str, Any] = {
            "candidate_count": len(candidates), "status": "started",
            "review_context": review_context,
        }
        self.review_diagnostics.append(diagnostic)
        review_state = dict(state)
        stable = self.agent == AGENT_CRITIC_BATCH and getattr(
            getattr(self.runtime, "structured_context", None), "stable_review", False
        )
        gaps = [
            i for i, entry in enumerate(candidates, 1)
            if stable and _layer_gap(candidate_fit_goals(i), getattr(entry.get("outfit"), "items", None) or [])
        ]
        if stable and getattr(self.runtime.structured_context, "review_scope", False) and not assignments:
            scope = review_scope(str(state.get("request") or ""), candidates, gaps,
                                 state.get("semantic_fit_goals") or [])
            if scope:
                review_context["decision_scope"] = scope
        traces = {}
        if stable and getattr(self.runtime.structured_context, "mode", "") == "review_source":
            # Keep the formatting option out of persisted business diagnostics.
            review_context = {**review_context, "label_research": True}
        review_state.update(
            {
                "user_intent": intent,
                "batch_candidates": candidates,
                "batch_review_context": review_context,
                "goal": (
                    "逐套按事实评分，再判断是否批准；不得为了凑齐套数提高分数。\n"
                    "单套只评自身质量；套数、跨套复用由最终集合检查，不因只审一套而扣分。\n"
                    "区分可核实的商品事实、用户明确条件和推测。不要自行假定场地、气温、"
                    "衣长、开合结构或覆盖范围；资料没有说明的属性保持未知，不能把猜测写成优点或缺陷。"
                    "局部替换要比较原件和新件的商品证据。若用户必要功能缺乏证据，仍须如实标明并拒绝无依据承诺。\n"
                    + event_guidance(state).review_hint()
                    + ("candidate_scenario_assignments 已为每套分配唯一目标场景；只按对应场景审校，"
                       "不得因未满足其他候选的场景而拒绝。\n" if assignments else "")
                    + f"本轮有 {len(candidates)} 套，必须逐套返回审校；candidate_index 只能使用 "
                    + ",".join(str(index) for index in range(1, len(candidates) + 1))
                    + "，每个序号恰好出现一次。\n"
                    + rubric_text(normalize_weights(state.get("evaluation_weights")))
                ),
            }
        )
        review_schema = _bounded_batch_critic_schema(
            len(candidates), len(review_context["intent_requirements"]),
            positional=(self.agent == AGENT_CRITIC_BATCH and
                        getattr(getattr(self.runtime, "structured_context", None), "mode", "")
                        in {"review_rows", "review_compact"}),
        )
        bundle = self.runtime.assemble_bundle(self.agent, review_state, tools=[],
                                              output_schema=review_schema)
        guarded = self.runtime.guard.check(bundle)
        if guarded.bundle is None:
            raise ContextLimitError(
                f"context guard: {guarded.status}: {'；'.join(guarded.warnings)}"
            )
        with self.runtime.llm_scope(self.agent):
            payload, _ = self.runtime.llm.chat_json(
                system=guarded.bundle.system_text,
                user=guarded.bundle.model_user_message,
                json_schema=review_schema,
                **({"temperature": 0.0} if stable else {}),
            )
        requirement_count = len(review_context["intent_requirements"])
        dropped_checks = 0
        for raw in _review_rows(payload):
            checks = (
                raw.get("intent_checks") if isinstance(raw, dict)
                else raw[1] if isinstance(raw, list) and len(raw) > 1
                else None
            )
            if not isinstance(checks, list):
                continue
            dropped_checks += sum(
                1 for check in checks
                if (index := _intent_check_index(check)) is not None
                and not 0 <= index < requirement_count
            )
        if dropped_checks:
            diagnostic["dropped_unrequested_intent_checks"] = dropped_checks
        wire_repairs: list[dict[str, Any]] = []
        normalized_payload = normalize_compact_reviews(
            payload, candidates, requirement_count=requirement_count, wire_repairs=wire_repairs,
        )
        if wire_repairs:
            diagnostic["wire_repairs"] = wire_repairs
        envelope = BatchReviewEnvelope.model_validate(normalized_payload)
        indexed = {review.candidate_index: review for review in envelope.reviews}
        diagnostic["returned_indices"] = [review.candidate_index for review in envelope.reviews]
        if len(envelope.reviews) != len(candidates) or set(indexed) != set(range(1, len(candidates) + 1)):
            diagnostic["status"] = "invalid_candidate_indices"
            return None
        diagnostic["status"] = "completed"
        result_reviews: list[ReviewResult] = []
        fact_diagnostics: dict[int, dict[str, Any]] = {}
        for index, entry in enumerate(candidates, 1):
            entry["_critic_review_cohort"] = len(self.review_diagnostics)
            review = indexed[index]
            evidence_matrix: CandidateEvidenceMatrix = evidence_matrices[index - 1]
            objective_overrides: list[dict[str, Any]] = []
            if review.intent_checks is not None and evidence_matrix.rows:
                checks = {check.requirement_index: check for check in review.intent_checks}
                for row in evidence_matrix.rows:
                    previous = checks.get(row.requirement_index)
                    if previous is not None and (
                        previous.status != row.status
                        or tuple(previous.item_ids) != row.item_ids
                    ):
                        objective_overrides.append({
                            "requirement_index": row.requirement_index,
                            "reported_status": previous.status,
                            "frozen_status": row.status,
                            "reported_item_ids": list(previous.item_ids),
                            "frozen_item_ids": list(row.item_ids),
                        })
                    checks[row.requirement_index] = IntentEvidenceCheck(
                        requirement_index=row.requirement_index,
                        status=row.status,
                        item_ids=list(row.item_ids),
                        evidence=row.evidence_note(),
                    )
                review = review.model_copy(update={
                    "intent_checks": [checks[key] for key in sorted(checks)]
                })
                indexed[index] = review
            outfit = entry.get("outfit")
            items = list(getattr(outfit, "items", None) or [])
            review, color_conflicts = _ground_review_colors(review, items)
            actual_ids = list(getattr(outfit, "item_ids", None) or entry.get("item_ids") or [])
            present_slots = {infer_slot(str(item.item_type)) for item in items}
            missing_slots = sorted(set(state.get("semantic_required_slots") or []) - present_slots)
            # Item membership and required-slot gaps are deterministic runtime
            # facts. Do not ask the model to echo them and then treat its copy
            # as an authority; inject the verified snapshot into the stable
            # internal review contract instead.
            fact_check = ReviewFactCheck(
                item_ids=actual_ids,
                missing_required_slots=missing_slots,
            )
            review = review.model_copy(update={"fact_check": fact_check})
            indexed[index] = review
            errors: list[str] = []
            fact_status = "verified"
            constraint_errors = slot_choice_issues(present_slots, state.get("semantic_slot_choices"))
            if index in gaps:
                constraint_errors.append("明确要求层叠穿脱，但本套缺少可单独脱下并保留内搭的层次")
            if missing_slots:
                constraint_errors.append("缺少明确必需类别：" + "、".join(missing_slots))
            entry["_review_fact_status"] = fact_status
            if review.intent_checks is None:
                errors.append("在线审校缺少需求证据检查")
            else:
                check_indices = [check.requirement_index for check in review.intent_checks]
                if (len(check_indices) != len(review_context["intent_requirements"])
                        or set(check_indices) != set(range(len(review_context["intent_requirements"])))):
                    expected = list(range(len(review_context["intent_requirements"])))
                    errors.append(
                        f"审校需求清单必须完整返回 requirement_index={expected}，当前为 {check_indices}"
                    )
                if any(not set(check.item_ids) <= set(actual_ids) for check in review.intent_checks):
                    errors.append("审校需求证据引用了本套以外的单品")
                if any(check.status == "supported" and not check.item_ids for check in review.intent_checks):
                    errors.append("审校已满足的需求没有引用本套单品证据")
            if assignments and index <= len(assignments):
                scenario_error = _scenario_scope_error(
                    review,
                    assigned_scenario=str(assignments[index - 1]),
                    requested_scenarios=[str(scene) for scene in requested_scenarios],
                )
                if scenario_error:
                    errors.append(scenario_error)
            if errors:
                fact_status = "invalid"
                entry["_review_fact_status"] = fact_status
            fact_diagnostics[index] = {
                "removed_color_claims": color_conflicts,
                "status": fact_status, "errors": errors,
                "reported": fact_check.model_dump() if fact_check else None,
                "source": "deterministic_candidate_snapshot",
                "actual_item_ids": actual_ids, "actual_missing_required_slots": missing_slots,
                "objective_evidence": evidence_matrix.model_dump(mode="json"),
                "objective_overrides": objective_overrides,
            }
            result = self._neutral_degraded_review("；".join(errors)) if errors else review.as_review_result()
            if constraint_errors:
                result = result.model_copy(update={"approved": False, "issues": [*result.issues, *constraint_errors]})
            texts = [review.feedback, review.evidence_summary, *review.issues]
            caveat = review_text_has_functional_caveat(texts)
            if stable:
                caveat = caveat or _unresolved_function(
                    [*texts, *(c.evidence for c in review.intent_checks or [])], candidate_fit_goals(index)
                )
            caveat_veto = result.approved and caveat
            if caveat_veto:
                result = result.model_copy(update={
                    "approved": False,
                    "issues": [
                        *result.issues,
                        "审校反馈指出功能或证据风险，不能标记为严格通过",
                    ],
                })
            unknown_indices = {c.requirement_index for c in review.intent_checks or [] if c.status == "unknown"}
            product_unknowns = {row.requirement_index for row in evidence_matrix.rows
                                if row.status == "unknown" and row.evidence_basis == "product_verification"}
            entry["_only_product_evidence_missing"] = bool(unknown_indices) and unknown_indices <= product_unknowns
            entry["_only_visible_comfort_unknown"] = (
                bool(unknown_indices) and not errors and not constraint_errors
                and all(c.status != "contradicted" for c in review.intent_checks or [])
                and unknown_indices <= _visible_comfort_indices(
                    state, review_context["intent_requirements"])
            )
            entry["_review_assessment"] = review_assessment(
                result, protocol_valid=not errors,
                contradicted=bool(constraint_errors) or any(check.status == "contradicted" for check in review.intent_checks or []),
                unknown=(stable and caveat_veto) or any(check.status == "unknown" for check in review.intent_checks or []),
            ).model_dump()
            entry["_constraint_veto"] = review.approved and not result.approved and not errors
            if stable:
                traces[index] = decision_trace(review, errors, constraint_errors, caveat, result)
            entry["_review_evidence_summary"] = review.evidence_summary if not errors else ""
            result_reviews.append(result)
        diagnostic["reviews"] = [
            {
                "candidate_index": review.candidate_index,
                "approved": result_reviews[review.candidate_index - 1].approved,
                "reported_approved": review.approved,
                **({"decision_trace": traces[review.candidate_index]} if stable else {}),
                "constraint_veto": candidates[review.candidate_index - 1]["_constraint_veto"],
                "dimension_scores": review.dimension_scores.model_dump(),
                "evidence_summary": review.evidence_summary[:500],
                "issues": list(result_reviews[review.candidate_index - 1].issues),
                "feedback": result_reviews[review.candidate_index - 1].feedback[:500],
                "intent_checks": [check.model_dump() for check in review.intent_checks] if review.intent_checks is not None else None,
                "fact_check": fact_diagnostics[review.candidate_index],
                "assessment": candidates[review.candidate_index - 1]["_review_assessment"],
                "revision_directive": (
                    review.revision_directive.model_dump(mode="json")
                    if review.revision_directive is not None else None
                ),
                "revision_directive_status": (
                    "not_needed" if result_reviews[review.candidate_index - 1].approved
                    else "actionable" if review.revision_directive and review.revision_directive.replace_slots
                    else "missing_action"
                ),
            }
            for review in (indexed[index] for index in sorted(indexed))
        ]
        order = envelope.preference_order
        if order:
            valid_order = len(order) == len(candidates) and set(order) == set(indexed)
            diagnostic["preference_status"] = "completed" if valid_order else "invalid_ignored"
            diagnostic["preference_order"] = order
            if valid_order:
                for rank, index in enumerate(order, 1):
                    candidates[index - 1]["_critic_preference_rank"] = rank
                    candidates[index - 1]["_critic_review_cohort"] = len(self.review_diagnostics)
        else:
            diagnostic["preference_status"] = "missing"
        return result_reviews
