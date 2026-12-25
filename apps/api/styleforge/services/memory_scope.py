"""Shared, deterministic scope vocabulary for language evidence and recall."""

from __future__ import annotations

import re

_SEASONS = {
    "spring": ("春", "春季", "春天", "spring"),
    "summer": ("夏", "夏季", "夏天", "summer"),
    "autumn": ("秋", "秋季", "秋天", "autumn", "fall"),
    "winter": ("冬", "冬季", "冬天", "winter"),
}
_SEASON_KEYS = {word: key for key, words in _SEASONS.items() for word in words}
OCCASIONS = (
    "通勤", "上班", "面试", "约会", "聚会", "婚礼", "晚宴", "旅游", "旅行", "健身",
    "逛街", "度假", "海边", "音乐会", "演唱会", "出差", "年会", "周末", "居家", "校园",
    "运动", "跑步", "会议", "下雨天", "上课", "上学", "职场", "见客户", "户外",
)
_ALIASES = {
    "通勤": ("上班", "通勤", "commute"),
    "正式": ("正式", "formal"),
    "休闲": ("休闲", "casual"),
    "商务": ("商务", "business"),
    "简约": ("简约", "minimal"),
    **_SEASONS,
}
_GROUPS = {alias: words for words in _ALIASES.values() for alias in words}
_NEGATED = re.compile(r"(?:不要|无需|别|非|不是|不去|不想|避免|不适合|排除|除去|不在|不用|不)[在去穿选的\s]*$")

# Only unambiguous, explicit garment modifiers can be added to a model claim.
# Values outside this vocabulary still require a verbatim span from the model.
GARMENT_TERMS = {
    "category": re.compile(
        r"阔腿裤|牛仔裤|西装裤|直筒裤|运动裤|短裤|长裤|裤子|连衣裙|半身裙|半裙|短裙|长裙|裙子|"
        r"上衣|大衣|衬衫|衬衣|毛衣|针织衫|卫衣|外套|西装|风衣|羽绒服|夹克|t恤|背心|吊带|"
        r"运动鞋|高跟鞋|皮鞋|凉鞋|马丁靴|靴子|帽子|围巾|包包"
    ),
    "color": re.compile(r"米白色?|深蓝色?|浅蓝色?|卡其色?|[红黄蓝绿紫黑白灰棕橙粉咖驼米金银褐]色"),
    "material": re.compile(r"毛绒|羊绒|羊毛|纯棉|真丝|亚麻|棉麻|皮革|牛仔布|灯芯绒|雪纺|丝绸"),
    "fit": re.compile(r"修身|宽松|紧身|高腰|低腰|合身|oversize"),
}


def season_key(word: str) -> str | None:
    return _SEASON_KEYS.get(word.strip().lower())


def mentions(text: str, tag: str) -> bool:
    """Match a positive context mention, including bilingual tags from behavior."""
    tag = tag.strip().lower()
    if not tag:
        return False
    for alias in _GROUPS.get(tag, (tag,)):
        pattern = re.escape(alias)
        if alias.isascii():
            pattern = rf"(?<![a-z]){pattern}(?![a-z])"
        elif alias in ("春", "夏", "秋", "冬"):
            pattern = rf"{alias}(?!节|裤|衣|至|令营|眠)"
        for match in re.finditer(pattern, text):
            if not _NEGATED.search(text[:match.start()]):
                return True
    return False


def seasons_in(text: str) -> list[str]:
    return sorted(key for key in _SEASONS if mentions(text, key))


def occasions_in(text: str) -> list[str]:
    text = text.replace("运动鞋", "").replace("运动裤", "")
    return sorted(word for word in OCCASIONS if word in text)


def conflicts_with_garment(
    text: str, attributes: dict[str, str], *, positive: bool
) -> bool:
    """A broad outfit query can recall a combination, a contradictory one cannot."""
    for attribute, value in attributes.items():
        if positive and value and value in text and not mentions(text, value):
            return True
        pattern = GARMENT_TERMS.get(attribute)
        if not pattern or not value:
            continue
        explicit = {word for word in pattern.findall(text) if mentions(text, word)}
        if explicit and not any(value in word or word in value for word in explicit):
            return True
    return False
