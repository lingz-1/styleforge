"""Bounded event signals for candidate recall and review."""
from dataclasses import dataclass
import re

from styleforge.core.categories import infer_slot


COLORS = dict(银色="silver", 粉色="pink", 金色="gold", 红色="red", 蓝色="blue",
              绿色="green", 紫色="purple", 黄色="yellow", 黑色="black", 白色="white")
BLACK_TIE = re.compile(r"black[ -]tie", re.I)


@dataclass(frozen=True)
class EventGuidance:
    colors: tuple[str, ...] = ()
    avoid: tuple[str, ...] = ()
    black_tie: bool = False
    kilt_option: bool = False

    def review_hint(self):
        if not self.colors:
            return ""
        return (
            "活动配色参考（非必选）：" + "、".join(self.colors) + "。"
            "用户要求活动辨识度时，结合已核实主题与单品配色、廓形、材质或图案判断，"
            "说明具体呼应点。仅有普通同色不自动达标，亦不得擅自要求专属标识、周边或全套主题色。"
            "保留用户明确要求、禁用项及已核实的强制着装规则。\n"
        )

    def rank(self, item):
        color = str(item.color or "").casefold().strip()
        color = COLORS.get(color, color)
        if getattr(item, "color_conflict", False):
            color = ""
        return (int(color not in self.avoid), self.formal_rank(item), int(color in self.colors))

    def formal_rank(self, item):
        if not self.black_tie:
            return 0
        slot = infer_slot(item.item_type)
        facts = " ".join([item.name or "", getattr(item, "description", "") or "",
                          getattr(item, "visual_description", "") or "", *(getattr(item,"features", ()) or ())]).lower()
        if slot in {"one_piece","top","bottom","outerwear"}:
            if self.kilt_option and re.search(r"\bkilt\b|苏格兰裙", facts):
                return 3
            if re.search(r"gown|evening dress|tuxedo|礼服|燕尾服", facts):
                return 3
            if slot == "one_piece" and re.search(r"floor.length|及地|maxi dress", facts):
                return 2
        if slot in {"footwear", "bag"} and re.search(r"pump|oxford|clutch|手拿包|晚宴包", facts):
            return 1
        return 0

    def review_rule(self):
        if not self.black_tie:
            return ""
        return ("遵循活动着装要求：Black Tie 正式晚装" +
                ("或苏格兰裙，任选其一" if self.kilt_option else "") +
                "。普通通勤服或格纹裙不能仅凭配色判为符合；若只能近似，说明具体差距。")

    def outfit_advice(self, request):
        if not self.black_tie or not re.search(r"通勤|上班|见客户|商务装|工作服", request):
            return ""
        if not re.search(r"能穿|能不能穿|合适吗|可以吗|能去吗|行吗|可以穿|够正式", request):
            return ""
        rule = "苏格兰裙或 Black Tie 正式晚装" if self.kilt_option else "Black Tie 正式晚装"
        return f"这场活动要求{rule}。如果是普通商务装，建议换成晚礼服。仅凭日常用途还不能确定原来那套是否合适。"


def event_guidance(state):
    evidence = state.get("research_evidence")
    if not evidence:
        return EventGuidance()
    data = evidence if isinstance(evidence, dict) else evidence.model_dump(mode="json")
    request = state.get("request") or ""
    # A dress code is not a request for a monochrome palette.
    theme = BLACK_TIE.sub("", " ".join(data.get("theme_elements") or [])).casefold()
    avoid = tuple(en for zh, en in COLORS.items()
                  if re.search(r"(?:不太想|不想|不要|不穿|拒绝|避免|别用|不喜欢)(?:穿|用|戴|选)?"+zh, request))
    colors = tuple(en for zh,en in COLORS.items() if en not in avoid and
                   (zh in theme or re.search(r"\b"+en+r"\b", theme)))
    # Only treat a restriction as binding when its source corroborates it.
    rules = " ".join(r for r in data.get("restrictions") or [] if BLACK_TIE.search(r)
                     and not re.search(r"可选穿|非强制|自愿|不要求|无需|建议|未确认|optional|not required",r,re.I))
    sources = [s.get("snippet") or "" for s in data.get("sources") or [] if s.get("kind")=="web"]
    required = bool(rules and any(BLACK_TIE.search(s) and not re.search(
        r"非强制|自愿|不要求|无需|optional|not required",s,re.I) for s in sources))
    return EventGuidance(colors, avoid, required, bool(required and re.search(r"苏格兰裙|\bkilt",rules,re.I)))
