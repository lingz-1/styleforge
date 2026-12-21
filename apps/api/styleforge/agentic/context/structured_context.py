"""Reversible item references, opt-in batch projections and pre-guard accounting."""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable
from functools import lru_cache
import json
import os
import re
from typing import Any

from styleforge.agentic.context.assembler import PromptContext
from styleforge.agentic.context.batch_projection import project_stylist
from styleforge.agentic.context.prompt_assembler import PromptBundle
from styleforge.agentic.context.prompt_security import secure_prompt_payload
from styleforge.services.item_evidence import item_fact_fields, render_item_fields
from styleforge.services.revision_evidence import category_guidance, render_links, revision_links

_UUID = re.compile(
    r"(?<![a-zA-Z0-9_-])[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}(?![a-zA-Z0-9_-])"
)
_ALIAS = re.compile(r"SFID[0-9]+")
_UNITS = re.compile(r"[a-zA-Z]{1,4}|[0-9]{1,3}|[^\s]|\n")
_MIN_GAIN = 0.15

# Only abbreviate labels on candidate fact lines. Preserve provenance and warnings.
_LABELS = {
    "allowed_layers=": "层=",
    "color_source=": "色源=",
    "color_confidence=": "色信=",
    "catalog_features=": "目录=",
    "visual_features=": "视觉=",
    "visual_hints(非功能证据)=": "图示=",
    "visual_description(图像推断，非功能保证)=": "图述=",
}


def _compact_labels(text: str) -> str:
    lines = text.split("\n")
    indices = [i for i, line in enumerate(lines) if re.match(r"^- SFID\d+ \| ", line)]
    if len(indices) < 6:
        return text
    used = {}
    for key, short in _LABELS.items():
        if short in text or sum(key in lines[i] for i in indices) < 4:
            continue
        for i in indices:
            lines[i] = lines[i].replace(key, short)
        used[short] = key
    if not used:
        return text
    compact = "\n".join(lines)
    check = compact
    for short, key in used.items():
        check = check.replace(short, key)
    if check != text:
        return text
    legend = "单品字段：" + "；".join(k[:-1] + "→" + v[:-1] for k, v in used.items())
    return legend + "\n" + compact


@lru_cache(maxsize=2)
def _local_tokenizer(path: str):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


_CARD_HEADER = "【本轮预取候选】\n"
_TABLE_HEADER = (
    "每行一件，空列为未提供。ID|类别|名称|颜色|允许层|色源|颜色冲突|颜色置信度|"
    "目录特征|视觉特征|视觉提示(非功能证据)|描述|图像推断(非功能保证)\n"
)
_TABLE_END = "\n【候选表结束】"
_LAYER_REMINDER = (
    "本轮明确要求层叠穿脱，每套须同时选入可脱外层与脱下后仍能穿着的内层，按允许层核对。"
)


def _requires_layers(context):
    if re.search(
        r"(?:不想|不要|不用|不必|无需|不需要|不要求|禁止).{0,5}(?:层叠|分层|叠穿)",
        context.user_request,
    ):
        return False
    return any(
        goal.get("priority") == "required"
        and goal.get("slot") == "outfit"
        and re.fullmatch(r"(?:能|可|方便|便于)?(?:层叠|分层|叠穿)穿脱", source)
        and source in context.user_request
        for goal in context.semantic_fit_goals
        if isinstance(goal, dict)
        for source in [str(goal.get("source_text") or "")]
    )


def _expand_table(text: str) -> str:
    start, marker, tail = text.partition(_CARD_HEADER + _TABLE_HEADER)
    if not marker:
        return text
    rows, end, rest = tail.partition(_TABLE_END)
    if not end:
        raise ValueError("missing table boundary")
    cards = ["- " + render_item_fields(tuple(row.split("|"))) for row in rows.split("\n")]
    return start + _CARD_HEADER + "\n".join(cards) + rest


def _catalog_table(context, text: str, forward: dict[str, str]) -> str | None:
    # Rebuild only the host-defined catalog. Never parse user text as item data.
    items = context.environment_facts.request_candidates
    if (
        len(items) != len(forward)
        or text.count(_CARD_HEADER) != 1
        or _TABLE_HEADER in text
        or _TABLE_END in text
    ):
        return None
    cards, rows = [], []
    for item in items:
        fields = item_fact_fields(item, description_limit=160)
        if any(c in value for value in fields for c in ("|", "\r", "\n")):
            return None
        fields = (forward[fields[0]], *fields[1:])
        cards.append("- " + render_item_fields(fields))
        rows.append("|".join(fields))
    block = _CARD_HEADER + "\n".join(cards)
    if block not in text:
        return None
    table = _CARD_HEADER + _TABLE_HEADER + "\n".join(rows) + _TABLE_END
    result = text.replace(block, table, 1)
    return result if _expand_table(result) == text else None


def expand_card_references(bundle: PromptBundle) -> str:
    """Restore fact lines for existing prompt-card coverage diagnostics."""
    text = bundle.model_user_message
    aliases = getattr(bundle, "item_aliases", None)
    if not aliases:
        return text
    header = bundle.runtime_context.split("\n", 2)[1]
    if getattr(bundle, "catalog_table", False):
        text = _expand_table(text)
    if header.startswith("单品字段："):
        for key, short in _LABELS.items():
            if short[:-1] + "→" + key[:-1] in header:
                text = text.replace(short, key)
    return _ALIAS.sub(lambda m: aliases.get(m[0], m[0]), text)


def measure(bundle: PromptBundle, path: str = "") -> dict[str, int]:
    """Component estimates overlap. Only system, secured user and tools form total."""

    def count(value: str) -> int:
        if path:
            return len(_local_tokenizer(path).encode(value, add_special_tokens=False).ids)
        return sum(1 for _ in _UNITS.finditer(value))

    tools = (
        json.dumps(
            [t.to_openai_dict() for t in bundle.tools], ensure_ascii=False, separators=(",", ":")
        )
        if bundle.tools
        else ""
    )
    result = {
        "system": count(bundle.system_text),
        "secured_user": count(bundle.model_user_message),
        "tools": count(tools),
        "instructions": count(bundle.stable_system),
        "capabilities_and_schema": count(bundle.capability_context),
        "runtime": count(bundle.runtime_context),
        "turn": count(bundle.user_message),
    }
    result["total"] = result["system"] + result["secured_user"] + result["tools"]
    return result


def _item_ids(agent: str, context: PromptContext) -> list[str]:
    if agent == "critic_batch":
        items = [
            item
            for entry in context.batch_candidates
            for item in getattr(entry.get("outfit"), "items", [])
        ]
    elif agent == "stylist_batch":
        items = getattr(context.environment_facts, "request_candidates", None) or []
    else:
        return []
    return list(
        dict.fromkeys(str(item.item_id) for item in items if _UUID.fullmatch(str(item.item_id)))
    )


def encode_batch(agent: str, context: PromptContext, original: PromptBundle, *, table=False):
    ids = _item_ids(agent, context)
    if not ids:
        return None, "no_candidate_uuid"
    if original.security_report.signal_count:
        return None, "security_signal"
    if _ALIAS.search(original.model_user_message) or _ALIAS.search(original.system_text):
        return None, "alias_collision"
    known = set(ids)
    # The turn also contains host-generated review feedback. Encode its references
    # with the same mapping, without modifying any user-provided request or goal.
    turn = original.user_message
    feedback = context.gate_feedback
    if (
        agent == "stylist_batch"
        and context.batch_revision_context
        and feedback
        and turn.endswith("【上一轮审校反馈】" + feedback)
    ):
        turn = turn[: -len(feedback)]
    else:
        feedback = ""
    if any(uid in turn or uid in original.system_text for uid in ids):
        return None, "external_reference"
    # Use only host-listed IDs. A UUID in user-supplied text never grants access.
    forward = {uid: f"SFID{i}" for i, uid in enumerate(ids, 1)}
    encoded = _UUID.sub(lambda m: forward.get(m[0], m[0]), original.runtime_context)
    encoded_turn = turn + _UUID.sub(lambda m: forward.get(m[0], m[0]), feedback)
    if any(uid in encoded or uid in encoded_turn for uid in known):
        return None, "partial_reference"
    seen = set(_ALIAS.findall(encoded))
    reverse = {ref: uid for uid, ref in forward.items() if ref in seen}
    if (
        not reverse
        or _ALIAS.sub(lambda m: reverse[m[0]], encoded) != original.runtime_context
        or _ALIAS.sub(lambda m: reverse.get(m[0], m[0]), encoded_turn) != original.user_message
    ):
        return None, "round_trip_failed"
    hint = (
        "本轮 SFID 数字编号是单品 ID，修改操作直接用该编号，禁止跨轮引用。"
        if agent == "stylist_batch"
        else "本轮 SFID 数字编号是单品 ID；证据仍按每套原顺序返回从 1 开始的位置。"
    )
    if table:
        if _requires_layers(context):
            hint += _LAYER_REMINDER
        encoded = _catalog_table(context, encoded, forward)
        if encoded is None:
            return None, "catalog_mismatch"
    else:
        encoded = _compact_labels(encoded)
    runtime = hint + "\n" + encoded
    secured, report = secure_prompt_payload(runtime, encoded_turn)
    if report != original.security_report:
        return None, "security_changed"
    stats = original.context_stats.model_copy(
        update={
            "dynamic_chars": len(secured),
            "total_chars": original.context_stats.stable_chars + len(secured),
        }
    )
    result = original.model_copy(
        update={
            "runtime_context": runtime,
            "user_message": encoded_turn,
            "secured_user_message": secured,
            "security_report": report,
            "context_stats": stats,
            "item_aliases": reverse,
            "catalog_table": table,
        }
    )
    if (
        table
        and expand_card_references(result).replace(hint + "\n", "", 1)
        != original.model_user_message
    ):
        return None, "secured_round_trip_failed"
    return result, "encoded"


def restore_tool_ids(blocks, aliases: dict[str, str]):
    """Decode declared ID fields only. Keep provider arg_json for observability."""

    def decode(value: Any):
        if isinstance(value, list):
            return [decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            if key in {"item_id", "replacement_item_id"} and isinstance(item, str):
                if _ALIAS.fullmatch(item) and item not in aliases:
                    raise ValueError("unknown item reference")
                result[key] = aliases.get(item, item)
            else:
                result[key] = decode(item)
        return result

    return [
        replace(b, arguments=decode(b.arguments)) if b.name == "modify_outfit" else b
        for b in blocks
    ]


class StructuredContext:
    """One instance per runtime. Never retain prompt text or reverse maps."""

    def __init__(self):
        self.mode = os.getenv("STYLEFORGE_STRUCTURED_CONTEXT", "off").lower()
        self.stable_review = os.getenv("STYLEFORGE_STABLE_REVIEW", "").lower() == "true"
        self.review_scope = (
            self.stable_review and os.getenv("STYLEFORGE_REVIEW_SCOPE", "").lower() == "true"
        )
        self.weather_allowed: Callable[[str], bool] | None = None
        self.path = os.getenv("STYLEFORGE_CONTEXT_TOKENIZER", "")
        self.evidence = os.getenv("STYLEFORGE_VISIBLE_EVIDENCE", "").lower() == "true"
        self.revision = os.getenv("STYLEFORGE_REVISION_FOCUS", "").lower() == "true"
        self.activity = (
            self.mode == "apply" and os.getenv("STYLEFORGE_CONTEXT_ACTIVITY", "").lower() == "true"
        )
        self.cold_fill = (
            self.mode == "apply" and os.getenv("STYLEFORGE_COLD_FILL", "").lower() == "true"
        )
        self.layering = (
            self.mode == "apply" and os.getenv("STYLEFORGE_LAYERING", "").lower() == "true"
        )
        self.rows: list[dict[str, Any]] = []

    def _eligible(self, before, after, bundle, candidate, budget, research=False):
        limit = before["total"] * (1 if research else 1 - _MIN_GAIN)
        if (
            after["total"] > limit
            or after["total"] >= before["total"]
            or len(candidate.model_user_message) >= len(bundle.model_user_message)
        ):
            return "low_gain"
        if len(candidate.system_text) + len(candidate.model_user_message) > budget:
            return "over_budget"
        return None

    def _stylist_projection(self, context, state, bundle, rebuild, row, budget):
        table_revision = self.mode == "catalog_revision"
        if table_revision:
            revision = context.batch_revision_context or {}
            targets = revision.get("targets") or []
            if not targets or revision.get("needed_count") != len(targets):
                return None
        if (
            self.mode == "dry_weather"
            or not (table_revision or self.evidence or self.revision)
            or bundle.security_report.signal_count
        ):
            return None
        projected, changes = project_stylist(
            context,
            state,
            bundle.model_user_message,
            evidence=self.evidence and not table_revision,
            revision=self.revision or table_revision,
            conservative=table_revision,
        )
        row.update(changes)
        if projected is context:
            return None
        revised = rebuild(projected)
        if revised.security_report != bundle.security_report:
            row["projection_fallback"] = "security_changed"
            return None
        compact, reason = encode_batch("stylist_batch", projected, revised, table=table_revision)
        if compact is None and (table_revision or reason != "no_candidate_uuid"):
            row["projection_fallback"] = reason
            return None
        alternative = compact if compact is not None else revised
        after = measure(alternative, self.path)
        rejected = self._eligible(row["before"], after, bundle, alternative, budget)
        if rejected:
            row["projection_fallback"] = rejected
            return None
        return alternative, after

    def select(
        self,
        agent: str,
        context: PromptContext,
        bundle: PromptBundle,
        budget: int,
        *,
        research: PromptBundle | None = None,
        state: dict[str, Any] | None = None,
        rebuild: Callable[[PromptContext], PromptBundle] | None = None,
    ) -> PromptBundle:
        if self.mode in {"review_compact", "review_named"} and (
            agent != "critic_batch"
            or (context.batch_review_context or {}).get("phase") == "directive_repair"
        ):
            return bundle
        indexed = self.mode in {"revision_evidence", "revision_evidence_table"}
        table = self.mode in {"catalog_table", "catalog_revision"} or indexed
        if table and agent != "stylist_batch":
            return bundle
        if self.mode == "catalog_revision" or indexed:
            revision = context.batch_revision_context or {}
            if not revision.get("targets") or revision.get("phase") not in (None, "revision"):
                return bundle
        if self.mode not in {
            "apply",
            "shadow",
            "dry_weather",
            "review_compact",
            "review_named",
            "catalog_table",
            "catalog_revision",
            "revision_evidence",
            "revision_evidence_table",
        }:
            return bundle
        row = {
            "agent": agent,
            "mode": self.mode,
            "applied": False,
            "unit": "local_tokens" if self.path else "estimated_units",
        }
        self.rows.append(row)
        try:
            if indexed:
                if not rebuild or bundle.security_report.signal_count:
                    row["reason"] = "index_bypass"
                    return bundle
                items = context.environment_facts.request_candidates
                links = revision_links(revision["targets"], items)
                index = render_links(links)
                goals = [
                    tuple((r.get("slot"), r.get("goal")) for r in t["replacements"])
                    for t in revision["targets"]
                ]
                if len(set(goals)) < len(goals):
                    index += f"\n不同原组合即使修改要求相同也不能合并，须按序调用 {len(goals)} 次 modify_outfit。"
                context = replace(
                    context,
                    revision_evidence_index=index,
                    revision_category_notes=category_guidance(revision["targets"], links, items),
                )
                enriched = rebuild(context)
                if (
                    enriched.security_report != bundle.security_report
                    or index not in enriched.runtime_context
                ):
                    row["reason"] = "unsafe_index"
                    return bundle
                row.update(aspects=len(links), linked=sum(bool(x.references) for x in links))
                if len(enriched.system_text) + len(enriched.model_user_message) <= budget:
                    bundle = enriched
                elif self.mode == "revision_evidence_table":
                    compact, reason = encode_batch(agent, context, enriched, table=True)
                    if (
                        compact
                        and len(compact.system_text) + len(compact.model_user_message) <= budget
                    ):
                        row.update(reason="indexed_within_budget", applied=True)
                        return compact
                    row["reason"] = reason if compact is None else "index_over_budget"
                    return bundle
                else:
                    row["reason"] = "index_over_budget"
                    return bundle
                if self.mode == "revision_evidence":
                    row.update(reason="indexed", applied=True)
                    return bundle
            if self.mode == "dry_weather" and (
                agent not in {"stylist_batch", "critic_batch"}
                or not self.weather_allowed
                or not self.weather_allowed(str((state or {}).get("request") or ""))
            ):
                row["reason"] = "weather_bypass"
                return bundle
            before = measure(bundle, self.path)
            row["before"] = before
            after = None
            if research is not None:
                if research.security_report != bundle.security_report:
                    row["reason"] = "security_changed"
                    return bundle
                candidate, reason = research, "tool_free"
            else:
                candidate, reason = encode_batch(agent, context, bundle, table=table)
                if (
                    agent == "stylist_batch"
                    and rebuild is not None
                    and (not table or (self.mode == "catalog_revision" and candidate is not None))
                ):
                    projection = self._stylist_projection(
                        context, state or {}, bundle, rebuild, row, budget
                    )
                    if projection is not None and (
                        not table or projection[1]["total"] < measure(candidate, self.path)["total"]
                    ):
                        row["projection_selected"] = True
                        candidate, after = projection
            row["reason"] = reason
            if candidate is None:
                return bundle
            after = after or measure(candidate, self.path)
            gain = 1 - after["total"] / max(1, before["total"])
            row.update(after=after, gain=round(gain, 6), aliases=len(candidate.item_aliases))
            # Removing unavailable recovery instructions needs no minimum percentage.
            rejected = self._eligible(
                before, after, bundle, candidate, budget, research is not None
            )
            if rejected:
                row["reason"] = rejected
            elif self.mode in {
                "apply",
                "dry_weather",
                "review_compact",
                "review_named",
                "catalog_table",
                "catalog_revision",
                "revision_evidence_table",
            }:
                row.update(reason="selected", applied=True)
                return candidate
            else:
                row["reason"] = "shadow"
        except Exception as error:
            row.update(reason="fallback", error=type(error).__name__)
        return bundle
