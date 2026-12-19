"""Deterministic, section-aware compaction for the dynamic context layer.

``CompactNode`` is the deterministic *fallback* behind ``ContextGuard``. The
primary compression path is ``RollingContextCompactor`` (an LLM-backed rolling
summary with a recent verbatim window) which runs in ``AgentRuntime`` before
the guard. This node still does not call another model: when the summarizer is
unavailable, returns invalid output, or there is not enough room to summarize,
the guard must remain predictable, cheap, and must never lose the task contract
because a summarizer decided it was unimportant.

The runtime context is assembled as ``"\\n\\n"``-separated blocks, most of them
starting with a ``【label】`` heading. Compaction works on those blocks:

1. Classify each block into a priority tier (see ``_priority_for``).
2. Reserve room for separators and one compaction notice.
3. Allocate the remaining character budget tier by tier. A tier that fits is
   kept whole; the first tier that does not is water-filled across its blocks;
   lower tiers are omitted. This lets a late, high-value block such as
   ``【环境定位】`` survive while a huge early evidence dump is trimmed.
4. A trimmed block keeps complete sentences, lines, or JSON members. A block
   that cannot be trimmed without cutting semantic units is omitted intact.
   Structured blocks stay valid JSON with an explicit omission envelope.

The stable prefix (A+B) and the current request (D) are outside this module's
scope; ``ContextGuard`` never passes them in.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

__all__ = ["CompactNode", "CompactionResult"]

# Priority tiers used by the allocator. Lower numbers are kept first.
_TIER_CORE = 0
_TIER_FACTS = 1
_TIER_SOFT = 2
_TIER_WORKING = 3

# These blocks carry the task contract, user constraints, the active plan, the
# objects being reviewed/edited, or candidates the model must not lose.
_CORE_PREFIXES = (
    "不可变任务契约",
    "权威任务路由",
    "上下文权威顺序",
    "本轮生成指令",
    "同一套的连续活动",
    "多场景核对",
    "用户明确必需类别",
    "用户必选类别组",
    "修改中原样保留的类别",
    "本轮唯一允许修改的类别",
    "用户明确单品与功能约束",
    "用户适配目标",
    "程序验证的产品证据候选",
    "候选生成快速路径",
    "当前衣柜的明确要求证据缺口",
    "任务计划",
    "候选校验修复",
    "修订组合边界",
    "批量审校范围",
    "审校协议修复",
    "修改前原始搭配事实",
    "冻结商品证据矩阵",
    "风格一致性审核",
    "统一语义理解",
    "本轮预取候选",
    "已产出的候选搭配",
    "待批量审校的候选搭配",
)

# Supporting facts: useful for grounding, but cheaper to drop than the contract.
_FACT_PREFIXES = (
    "环境定位",
    "环境事实",
    "研究证据",
    "确定性分析事实",
    "历史上下文摘要（LLM滚动压缩）",
    "近期上下文（原文保留）",
)

# Personalization and conversation texture: relevant, never authoritative.
_SOFT_PREFIXES = (
    "偏好上下文",
    "相关记忆",
    "短期偏好",
    "场景偏好",
    "长期偏好",
    "避免",
    "对话上下文",
)

# Working material that is the first to go under pressure.
_WORKING_PREFIXES = (
    "研究原始证据",
    "上下文压缩说明",
)

_HEADING_OPEN = "【"
_HEADING_CLOSE = "】"

# Kept short on purpose: every compaction pays for this notice once.
_COMPACTION_NOTICE = (
    "【上下文压缩说明】为控制长度，已按优先级省略 {dropped} 个区块、精简 "
    "{trimmed} 个区块；被省略或精简的内容仍可能存在，不能据此断言用户没有相关要求或事实。"
)
_SECTION_OMISSION = "\n…[本段已压缩，省略中间部分]…\n"
_JSON_NOTE = "原 JSON 超出预算，已省略部分完整字段或条目；不能据此断言省略内容为空。"
_HEADING_LABEL_LIMIT = 80


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of one ``CompactNode.compact`` call."""

    text: str
    original_chars: int
    dropped_sections: tuple[str, ...] = ()
    trimmed_sections: tuple[str, ...] = ()

    @property
    def compacted_chars(self) -> int:
        return len(self.text)

    @property
    def reclaimed_chars(self) -> int:
        return max(0, self.original_chars - len(self.text))

    @property
    def changed(self) -> bool:
        return self.compacted_chars != self.original_chars


@dataclass(frozen=True)
class _Section:
    text: str
    label: str
    priority: int


class CompactNode:
    """Section-aware character-budget compaction with no model calls."""

    def compact(self, text: str, max_chars: int) -> CompactionResult:
        """Fit ``text`` into at most ``max_chars`` characters.

        ``max_chars`` is a hard cap for the returned text, including separators
        and the compaction notice. If the input already fits it is returned
        unchanged. Blocks are never cut in the middle of a sentence, JSON
        member, or word to meet the cap: when no complete unit fits, that block
        is omitted and the caller still gets a bounded string.
        """

        original_chars = len(text)
        if original_chars <= max_chars:
            return CompactionResult(text=text, original_chars=original_chars)
        if max_chars <= 0:
            return CompactionResult(
                text="",
                original_chars=original_chars,
                trimmed_sections=("runtime_context",),
            )

        sections = _parse_sections(text)
        if not sections:
            return CompactionResult(
                text="",
                original_chars=original_chars,
                trimmed_sections=("runtime_context",),
            )

        section_count = len(sections)
        separator_reserve = 2 * (section_count - 1)
        marker_template = _notice(section_count, section_count)
        # Two extra characters are the separator before the trailing notice.
        with_marker_reserve = len(marker_template) + 2

        if max_chars >= separator_reserve + with_marker_reserve + 2:
            marker_reserve = with_marker_reserve
        else:
            marker_reserve = 0
        content_budget = max_chars - separator_reserve - marker_reserve
        if content_budget <= 1:
            return CompactionResult(
                text="",
                original_chars=original_chars,
                trimmed_sections=("runtime_context",),
            )

        budgets = _allocate_budgets(sections, content_budget)

        pieces: list[str] = []
        dropped: list[str] = []
        trimmed: list[str] = []
        for section, limit in zip(sections, budgets):
            if limit <= 0:
                dropped.append(section.label)
                continue
            if limit < len(section.text):
                piece = _trim_section(section.text, limit)
                if not piece:
                    dropped.append(section.label)
                    continue
                trimmed.append(section.label)
            else:
                piece = section.text
            pieces.append(piece)

        marker = (
            _notice(len(dropped), len(trimmed)) if marker_reserve and (dropped or trimmed) else ""
        )
        if marker:
            # Recompute in case the actual counts have more digits than n/n.
            parts = [*pieces, marker]
        else:
            parts = pieces
        compacted = "\n\n".join(parts)
        if len(compacted) > max_chars:
            # The arithmetic above reserves the worst case. If a future change
            # breaks that invariant, omit everything rather than truncate an
            # opaque prefix in the middle of a statement.
            compacted = ""
            dropped = [section.label for section in sections]
            trimmed = []

        return CompactionResult(
            text=compacted,
            original_chars=original_chars,
            dropped_sections=tuple(dropped),
            trimmed_sections=tuple(trimmed),
        )


def _parse_sections(text: str) -> list[_Section]:
    """Split on blank lines without altering any non-empty block's text."""

    sections: list[_Section] = []
    for chunk in text.split("\n\n"):
        if not chunk:
            continue
        sections.append(
            _Section(
                text=chunk,
                label=_section_label(chunk),
                priority=_priority_for(chunk),
            )
        )
    return sections


def _section_label(text: str) -> str:
    first_line = text.lstrip().split("\n", 1)[0].strip()
    if first_line.startswith(_HEADING_OPEN):
        end = first_line.find(_HEADING_CLOSE, 1)
        if end > 1:
            return first_line[1:end].strip()
    if not first_line:
        return "未命名区块"
    if len(first_line) > _HEADING_LABEL_LIMIT:
        return first_line[: _HEADING_LABEL_LIMIT - 1] + "…"
    return first_line


def _priority_for(text: str) -> int:
    first_line = text.lstrip().split("\n", 1)[0].strip()
    # _format_drafts produces "当前搭配：…" (or "当前搭配：（空）…") without
    # brackets, and it is the object the agent is currently revising.
    if first_line.startswith("当前搭配："):
        return _TIER_CORE
    label = _section_label(text)
    if label.startswith(_CORE_PREFIXES):
        return _TIER_CORE
    if label.startswith(_WORKING_PREFIXES):
        return _TIER_WORKING
    if label.startswith(_SOFT_PREFIXES):
        return _TIER_SOFT
    if label.startswith(_FACT_PREFIXES):
        return _TIER_FACTS
    # Unknown/new blocks are supporting material, not part of the contract.
    return _TIER_FACTS


def _allocate_budgets(sections: list[_Section], content_budget: int) -> list[int]:
    budgets = [0] * len(sections)
    remaining = content_budget
    tiers: dict[int, list[int]] = {}
    for index, section in enumerate(sections):
        tiers.setdefault(section.priority, []).append(index)

    for priority in sorted(tiers):
        indices = tiers[priority]
        lengths = [len(sections[i].text) for i in indices]
        total = sum(lengths)
        if total <= remaining:
            for i, length in zip(indices, lengths):
                budgets[i] = length
            remaining -= total
            continue
        shares = _water_fill(lengths, remaining)
        for i, share in zip(indices, shares):
            budgets[i] = share
        remaining = 0
        break
    return budgets


def _water_fill(lengths: list[int], total: int) -> list[int]:
    """Split ``total`` across blocks, filling smaller ones before equal shares."""

    allocations = [0] * len(lengths)
    active = list(range(len(lengths)))
    remaining = max(0, total)
    while active and remaining > 0:
        share = remaining // len(active)
        if share <= 0:
            for index in active[:remaining]:
                allocations[index] += 1
            break
        small = [i for i in active if lengths[i] <= share]
        if not small:
            extra = remaining - share * len(active)
            for position, index in enumerate(active):
                allocations[index] = share + (1 if position < extra else 0)
            break
        for index in small:
            allocations[index] = lengths[index]
            remaining -= lengths[index]
            active.remove(index)
    return allocations


def _trim_section(text: str, limit: int) -> str:
    """Keep complete semantic units from a section within ``limit`` characters.

    JSON blocks keep whole fields, or whole array items, inside an explicit
    omission envelope. Plain text keeps complete sentences/lines. No fallback
    slices a word, a field, or a sentence to fill the budget.
    """

    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            pass
        else:
            return _trim_json_value(parsed, limit)
    # Assembled blocks normally wrap a JSON payload in a 【label】 prefix on
    # its own line, without a closing fence. Detect that exact layout so the
    # heading survives while the payload is represented by valid JSON.
    leading = text[: len(text) - len(stripped)]
    if stripped.startswith(_HEADING_OPEN):
        heading_end = stripped.find(_HEADING_CLOSE, 1)
        if heading_end > 1:
            tail = stripped[heading_end + 1 :]
            body = tail.lstrip()
            if body.startswith("{") or body.startswith("["):
                try:
                    parsed = json.loads(body)
                except (TypeError, ValueError):
                    pass
                else:
                    prefix = leading + stripped[: heading_end + 1] + tail[: len(tail) - len(body)]
                    rendered = _trim_json_value(parsed, limit - len(prefix))
                    return prefix + rendered if rendered else ""
    return _trim_sentences(text, limit)


def _json_dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _trim_json_value(value: object, limit: int) -> str:
    serialized = _json_dumps(value)
    if len(serialized) <= limit:
        return serialized
    if isinstance(value, dict):
        kept: list[str] = []
        envelope: dict[str, object] = {
            "_compacted": True,
            "kept_fields": {},
            "omitted_fields": len(value),
            "note": _JSON_NOTE,
        }
        base = _json_dumps(envelope)
        added = 0
        for key, item in value.items():
            pair = _json_dumps(str(key)) + ":" + _json_dumps(item)
            extra = len(pair) + (1 if kept else 0)
            if len(base) + added + extra > limit:
                continue
            kept.append(pair)
            added += extra
        if not kept:
            return base if len(base) <= limit else ""
        envelope["omitted_fields"] = len(value) - len(kept)
        base = _json_dumps(envelope)
        rendered = base.replace('"kept_fields":{}', '"kept_fields":{' + ",".join(kept) + "}", 1)
        return rendered if len(rendered) <= limit else ""
    if isinstance(value, list):
        kept_items: list[str] = []
        envelope = {
            "_compacted": True,
            "kept_items": [],
            "omitted_items": len(value),
            "note": _JSON_NOTE,
        }
        base = _json_dumps(envelope)
        added = 0
        for item in value:
            rendered_item = _json_dumps(item)
            extra = len(rendered_item) + (1 if kept_items else 0)
            if len(base) + added + extra > limit:
                continue
            kept_items.append(rendered_item)
            added += extra
        if not kept_items:
            return base if len(base) <= limit else ""
        envelope["omitted_items"] = len(value) - len(kept_items)
        base = _json_dumps(envelope)
        rendered = base.replace('"kept_items":[]', '"kept_items":[' + ",".join(kept_items) + "]", 1)
        return rendered if len(rendered) <= limit else ""
    # A long scalar (including a JSON string) has no smaller meaningful unit.
    return ""


def _sentence_units(text: str) -> list[str]:
    return [unit for unit in re.split(r"(?<=[。！？!?；;])|(?<=[.!?])(?=\s)|(?<=\n)", text) if unit]


def _fit_sentences(text: str, limit: int) -> str:
    """Return the longest complete-sentence prefix within ``limit``."""

    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    used = 0
    kept: list[str] = []
    for unit in _sentence_units(text):
        if used + len(unit) > limit:
            break
        kept.append(unit)
        used += len(unit)
    return "".join(kept).strip()


def _trim_sentences(text: str, limit: int) -> str:
    if limit <= len(_SECTION_OMISSION):
        return ""
    units = _sentence_units(text)
    if len(units) <= 1:
        return ""
    inner = limit - len(_SECTION_OMISSION)
    head_target = max(1, (inner * 3) // 5)
    used = 0
    head_end = 0
    while head_end < len(units):
        unit = units[head_end]
        if used + len(unit) > head_target or used + len(unit) > inner:
            break
        used += len(unit)
        head_end += 1
    tail_start = len(units)
    while tail_start > head_end:
        unit = units[tail_start - 1]
        if used + len(unit) > inner:
            break
        used += len(unit)
        tail_start -= 1
    while head_end < tail_start:
        unit = units[head_end]
        if used + len(unit) > inner:
            break
        used += len(unit)
        head_end += 1
    if head_end == 0 and tail_start == len(units):
        return ""
    result = "".join(units[:head_end]) + _SECTION_OMISSION + "".join(units[tail_start:])
    return result if len(result) <= limit else ""


def _notice(dropped: int, trimmed: int) -> str:
    return _COMPACTION_NOTICE.format(dropped=dropped, trimmed=trimmed)
