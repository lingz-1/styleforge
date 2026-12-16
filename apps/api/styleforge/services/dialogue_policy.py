"""Deterministic conversation routing policy shared by workflow and tests.

The LLM owns semantic understanding. This module only handles explicit control
phrases whose business meaning is stable (new slate, targeted edit, or resume).
"""
from __future__ import annotations

import re
from typing import Any

from styleforge.orchestration.task_router import TaskType


def _compact_request(request: str) -> str:
    return re.sub(r"[\s，。！？、,.!?;；]+", "", (request or "").strip().casefold())


def is_regenerate_outfit_request(request: str) -> bool:
    """Return true for generic requests for another slate, without an item.

    These commands start a fresh recommendation turn. They must not replay a
    completed task or inherit the previous item anchor.
    """
    text = _compact_request(request)
    if not text:
        return False
    count = r"(?:几套|[一二两三四五六七八九十\d]+套)"
    first = (
        r"(?:请|那就|好的?|嗯)?(?:继续|接着)(?:帮我)?"
        r"(?:搭配|搭|推荐|生成|来|给)?(?:换一批|" + count + r")?"
        r"(?:吧|就行|一下)?"
    )
    second = (
        r"(?:请|那就|好的?|嗯)?(?:再|重新)(?:来|给|推荐|生成|搭|做)?"
        r"(?:换一批|" + count + r")(?:吧|就行|一下)?"
    )
    return bool(re.fullmatch(f"(?:{first}|{second}|换一批)", text))


def explicit_outfit_count(request: str) -> int | None:
    """Read an explicit 1-10 look count without treating dates as counts."""
    match = re.search(
        r"(?:给我|生成|完成|返回|做|要|那)?\s*"
        r"(?P<count>10|[1-9]|一|二|两|三|四|五|六|七|八|九|十)\s*套",
        request,
    )
    if match is None:
        return None
    value = match.group("count")
    chinese = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
               "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    return chinese.get(value, int(value) if value.isdigit() else None)


def is_explicit_task_resume(request: str) -> bool:
    """Return true only for an explicit continuation without a new task switch."""
    text = _compact_request(request)
    if not text:
        return False
    continuation = any(marker in text for marker in (
        "继续刚才", "继续上次", "接着刚才", "接着上次", "继续完成",
        "接着完成", "沿用刚才", "按照刚才", "按刚才", "继续这个任务",
        "接着来", "继续看", "接着看", "继续改", "接着改",
        "继续分析", "接着分析", "继续搭", "接着搭",
        "continuetheprevious", "continuewhereweleftoff",
    ))
    task_switch = bool(re.search(r"(?:改成|换成|另起|改为|转而|换一个任务)", text))
    return continuation and not task_switch


def is_contextual_task_resume(request: str) -> bool:
    """Recognize anaphoric continuations that refer to prior work."""
    text = _compact_request(request)
    if not text or len(text) > 160:
        return False
    explicit_switch = bool(re.search(
        r"(?:不用了|不做了|取消(?:这个|刚才)?任务|换个话题|另起(?:一个)?任务|"
        r"重新开始|另外帮我|改做|转而|先不管(?:这个|刚才)|换一个任务)",
        text,
    ))
    fresh_task = bool(re.search(
        r"(?:帮我|给我|重新)(?:搭|推荐|分析|看看).*(?:一套|穿搭|衣橱|缺口)|"
        r"(?:想买|准备买|值不值得买|适合我的衣橱|衣柜里还缺什么)",
        text,
    ))
    if explicit_switch or fresh_task:
        return False
    return any(marker in text for marker in (
        "那几", "那些", "这些", "这个结果", "刚才说的", "前面说的",
        "你刚才", "你前面", "先按", "就按", "照刚才", "按看得出来",
        "按现有信息", "先这样算", "先这么算",
    ))


_MODIFICATION_MARKERS = (
    "换", "改", "替换", "别用", "不要这", "保留", "别动", "不喜欢",
    "加件", "加一个", "去掉", "删掉", "更正式", "更休闲", "再正式", "再休闲",
)


_CHANGE_AS_BURDEN = re.compile(
    r"(?:不想|不要|别|不必|不用|不希望|省得|懒得)"
    r"(?:老|总是|经常|一直|反复|来回|再)?"
    r"(?:换|更换|替换)(?:衣服|装|穿|穿搭|搭配|造型(?:[一二两三四五六七八九十\d]+套)?|套)?"
)


def _strip_change_preferences(text: str) -> str:
    """Remove wishes not to change outfits before looking for edit verbs.

    The verb "换" inside "不想老换衣服" expresses a preference, not an
    instruction to edit an existing look. Removing only the complete
    preference phrase preserves a real edit in a mixed request such as
    "不想换鞋，只想换上衣".
    """
    return _CHANGE_AS_BURDEN.sub("", text)


def is_anchor_keep_instruction(request: str) -> bool:
    """Recognize confirmation of the current anchor, not a request to edit it.

    In particular, the negative form "别换掉" contains the edit marker "换".
    Matching the complete intent prevents that substring from switching an
    active item-advice task into an outfit redesign.
    """
    text = _compact_request(request)
    if not text or len(text) > 48:
        return False
    subject = r"(?:这|那)(?:件|双|条|个|款)"
    keep = (
        rf"(?:(?:就|还是|只|只要)?(?:保留|留着|留下|用|选|围绕){subject}|"
        rf"{subject}(?:就|还是)?(?:保留|留着|留下|用|选|"
        rf"(?:别|不要|不用)(?:换掉?|替换|改掉?)|不动|不改))"
        rf"(?:就行|就好|就可以|可以|吧|了)*"
    )
    return bool(re.fullmatch(keep, text))


def is_targeted_outfit_modification(request: str) -> bool:
    """Whether the user is asking to edit an existing outfit rather than redraw."""
    text = _compact_request(request)
    if not text or is_regenerate_outfit_request(request):
        return False
    if is_explicit_task_resume(request) or is_anchor_keep_instruction(request):
        return False
    if re.search(r"(?:重新开始|另起(?:一个)?任务|换一个任务|换个话题)", text):
        return False
    edit_text = _strip_change_preferences(text)
    return any(marker in edit_text for marker in _MODIFICATION_MARKERS)


def is_active_task_continuation(
    request: str,
    active_task_type: str,
    *,
    has_session_outfit: bool = False,
) -> bool:
    """Keep a short conversational reply inside the active task when appropriate."""
    text = _compact_request(request)
    if not text or len(text) > 240 or is_regenerate_outfit_request(request):
        return False
    if re.search(
        r"(?:不用了|不做了|取消(?:这个|刚才)?任务|换个话题|另起(?:一个)?任务|"
        r"重新开始|另外帮我|改做|转而|先不管(?:这个|刚才)|换一个任务)",
        text,
    ):
        return False
    if has_session_outfit and is_targeted_outfit_modification(request):
        return False
    explicit_fresh_task = bool(re.search(
        r"(?:帮我|给我|重新)(?:搭|推荐|分析|看看).*(?:一套|穿搭|衣橱|缺口)|"
        r"(?:明天|后天|下周|周末).*(?:穿什么|怎么搭)|"
        r"(?:想买|准备买|值不值得买|适合我的衣橱|衣柜里还缺什么)",
        text,
    ))
    continuation_marker = any(marker in text for marker in (
        "继续", "接着", "再", "还是", "也", "别", "先", "那", "这些",
        "这个", "每双", "页面", "室内", "主要", "大概", "有一点",
        "不是", "刚才", "前面", "按", "就",
    ))
    return not explicit_fresh_task or continuation_marker


def is_locked_outfit_slot_adjustment(request: str) -> bool:
    """Whether the user keeps the outfit and asks to resolve one slot."""
    text = _compact_request(request)
    if not text or len(text) > 200:
        return False
    keeps_rest = any(marker in text for marker in (
        "其他衣服都定了", "其他都定了", "其余衣服都定了", "其余都定了",
        "其他都不变", "其余都不变", "其他别动", "其余别动",
    ))
    names_slot = any(marker in text for marker in (
        "鞋", "上衣", "衬衫", "裤", "裙", "外套", "包", "配饰",
    ))
    asks_resolution = any(marker in text for marker in (
        "怎么办", "怎么改", "怎么换", "换成", "改成", "替换",
    ))
    return keeps_rest and names_slot and asks_resolution


def is_clarification_answer(request: str) -> bool:
    """Whether a turn can answer the active task's pending clarification."""
    text = _compact_request(request)
    if not text or len(text) > 300:
        return False
    task_switch = bool(re.search(
        r"(?:不用了|不做了|取消(?:这个|刚才)?任务|换个话题|另起(?:一个)?任务|"
        r"重新开始|另外帮我|改做|转而|先不管(?:这个|刚才)|换一个任务)",
        text,
    ))
    return not task_switch


def targets_all_current_candidates(request: str) -> bool:
    text = _compact_request(request)
    return bool(re.search(
        r"(?:这|那|刚才)?(?:几|两|三)?套(?:都|全部|一起)|"
        r"(?:全部|都)(?:换|改|调整|重搭)|每套",
        text,
    ))


def reset_outfit_bindings(
    session_context: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Clear outfit/item bindings for a fresh slate while keeping dialogue context."""
    if session_context is None:
        return None
    cleaned = dict(session_context)
    previous = cleaned.get("active_task_state")
    retained_task = None
    if isinstance(previous, dict) and previous.get("task_type") == TaskType.OUTFIT_RECOMMEND.value:
        retained_task = dict(previous)
        retained_task.update(
            phase="ready",
            status="ready",
            current_outfit_id="",
            current_item_ids=[],
            current_candidates=[],
            anchor_item_ids=[],
            recent_item_looks=[],
            pending_question="",
            pending_field="",
        )
    for key in (
        "current_outfit_id", "current_item_ids", "current_candidates",
        "selected_item_ids", "selected_item_id", "active_task_state",
        "active_task_type", "active_task_spec", "active_task_extracted",
        "active_task_max_results", "active_task_pending_clarification",
        "active_task_clarification_question",
    ):
        cleaned.pop(key, None)
    if retained_task is not None:
        cleaned["active_task_state"] = retained_task
    return cleaned
