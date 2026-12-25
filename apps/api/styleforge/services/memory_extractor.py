"""Best-effort extraction of grounded, reusable clothing preferences.

The model proposes claims. Deterministic checks decide what can be passed to
the evidence pipeline. Neither source text nor rejected claims are persisted.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from styleforge.agentic.context.prompt_security import scan_prompt_injection
from styleforge.common.observability import observability
from styleforge.llm.memory_prompts import (
    MEMORY_PROMPT_VERSION,
    build_memory_extraction_prompt,
)
from styleforge.llm.memory_schema import (
    MEMORY_DIMENSIONS, EvidenceScope, MemoryEvidence, MemoryEvidenceList,
)
from styleforge.services.memory_scope import (
    GARMENT_TERMS,
    OCCASIONS,
    occasions_in,
    season_key,
    seasons_in,
)

# Reject sensitive/third-party messages before any extraction provider call.
_UNSAFE = re.compile(
    r"别记|不用记|不要记|不许记|不想.{0,4}记|不记住|不.{0,3}(?:保存|存储|记录)|忘掉|忘记|删除记忆|"
    r"隐私|电话|手机|邮箱|微信|身份证|住址|地址|银行卡|密码|姓名|生日|收入|工资|宗教|病史|诊断|"
    r"怀孕|过敏|身高|体重|三围|胸围|腰围|臀围|@\w|\d{5,}|"
    r"用户|朋友|同事|同学|家人|亲戚|室友|闺蜜|对象|男友|女友|老婆|老公|爸|妈|姐|妹|哥|弟|"
    r"儿子|女儿|小孩|孩子|别人|有人|对方|他们|她们|他|她|你|据说|转述|举例|假设|比如|"
    r"宠物|小猫|小狗|偶像|演员|明星|二次元|角色|粉丝|上班族|住在|搬家|出身|籍贯"
)
_TRANSIENT = re.compile(
    r"这次|这回|这趟|本次|这一回|这一次|这几天|今天|今晚|明天|明晚|后天|当下|现在|临时|"
    r"这周|本周|下周|这个月|下个月|暂时|仅限|试试|[这那](?:一)?[件条双款套个只顶]|"
    r"是否|是不是|会不会|能不能|可不可以|怎么|什么|哪[个款件种位]|为何|为什么|请问|"
    r"吗|么[？?]|[？?]|猜|听说|如果|假如|要是|可能|也许|不确定|好像|好奇|"
    r"不是.{0,4}喜欢|并非|不代表|以前|曾经"
)
_NEGATIVE = re.compile(
    r"不(?:太|怎么|是很|再|大)?(?:喜欢|爱|穿|碰|买|接受)|讨厌|反感|排斥|拒绝|穿不了|"
    r"不会穿|从不|不想再|不要再|别再|以后.{0,10}(?:别|不要|少)"
)
_POSITIVE = re.compile(
    r"喜欢|偏爱|偏好|爱穿|爱买|就爱|超爱|只穿|常穿|总穿|总是|习惯|经常|永远|"
    r"常年|一向|一直|回购|平时.{0,10}(?:穿|选|搭|买)|就穿|就走|能接受|穿着.{0,3}舒服"
)
_TERM = re.compile(r"[\w +\-·]{1,32}")
# Keep an open vocabulary for fashion terms without accepting arbitrary facts
# that the model mislabeled as clothing, such as a city, a pet or a person.
_DOMAIN = {
    "category": r"衣|衫|裙|裤|鞋|靴|袜|帽|包|套|服|装|背心|夹克|吊带|腰带|围巾|耳环|饰|t恤",
    "color": r"色|红|黄|蓝|绿|紫|黑|白|灰|棕|橙|粉|咖|驼|米|金|银|褐|卡其",
    "fit": r"版|腰|宽|松|身|紧|直筒|阔腿|短款|长款|剪裁|oversize",
    "material": r"毛|绒|丝|棉|麻|纱|皮|革|布|纤|呢|雪纺|针织|牛仔|蕾丝|缎|羊羔|羽绒",
    "style": r"风|系|简约|极简|简洁|休闲|复古|法式|甜美|街头|酷|优雅|小香|韩|日系|学院|运动|中性|商务|通勤|文艺|清新|帅气|森系|精致|低调|美式|新中式|干练|成熟|可爱|随性",
    "formality": r"正式|休闲|商务|正装",
    "detail": r"领|袖|扣|边|纹|花|点|显|腰|线|露|拼接|刺绣|开衩|印|褶|镂空|拉链|口袋|下摆|配饰|廓形",
}


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _clauses(request: str) -> list[str]:
    """Only forward explicit, habitual preferences, including omitted subjects."""
    if _UNSAFE.search(request):
        return []
    clauses = []
    for sentence in re.split(r"[。！!\n；;]", request):
        if _TRANSIENT.search(sentence):
            continue
        header = ""
        for text in re.split(r"[,，]|但是|不过|但(?=我?不)", sentence):
            text = text.strip()
            if not text:
                continue
            if _NEGATIVE.search(text) or _POSITIVE.search(text):
                clauses.append(header + text)
                header = ""
            elif seasons_in(text) or occasions_in(text):
                header = text
    return clauses


def _valid_term(attribute: str, value: str, phrase: str) -> bool:
    if not _TERM.fullmatch(value) or value not in phrase:
        return False
    if _POSITIVE.search(value) or _NEGATIVE.search(value) or value.startswith(("我", "在", "回", "去")):
        return False
    if attribute == "brand":
        # "在北京穿" is not evidence that 北京 is a clothing brand.
        brand = re.escape(value)
        return bool(re.search(
            rf"(?:品牌|牌子)(?:是|叫|为)?\s*{brand}|{brand}\s*(?:这个牌子|这个品牌|牌的|品牌)",
            phrase,
        ) or value in {"优衣库", "耐克", "阿迪达斯", "nike", "adidas", "zara", "maxmara"})
    if attribute == "occasion":
        return value in occasions_in(phrase)
    return bool(re.search(_DOMAIN[attribute], value) or (
        attribute == "style" and re.search(re.escape(value) + r"\s*风", phrase)
    ))


def _grounded_scope(item: MemoryEvidence, clause: str) -> dict[str, Any] | None:
    """Bind the full clause context and only modifiers of this garment."""
    value = _normalize(item.value)
    span = _normalize(item.source_span)
    if span and (span not in clause or value not in span):
        return None
    if not _valid_term(item.attribute, value, clause):
        return None
    if bool(_NEGATIVE.search(clause)) != (item.polarity == "negative"):
        return None
    scope = item.scope
    seasons = seasons_in(clause)
    if any(season_key(tag) not in seasons for tag in scope.seasons):
        return None
    occasions = set(occasions_in(clause))
    if not occasions.issuperset(scope.occasions):
        return None
    formality = scope.formality
    if formality and (formality not in clause or not re.fullmatch(_DOMAIN["formality"], formality)):
        return None

    # Never copy a modifier across a conjunction ("黄色上衣和阔腿裤").
    phrases = [part for part in re.split(r"以及|还有|搭配|配上|和|、|或者|与", clause) if value in part]
    if len(phrases) != 1:
        return None
    phrase = phrases[0]
    conditions = {key: _normalize(term) for key, term in scope.conditions.items()}
    if item.attribute in conditions or any(
        not _valid_term(key, term, phrase) for key, term in conditions.items()
    ):
        return None
    for key, pattern in GARMENT_TERMS.items():
        matches = set(pattern.findall(phrase))
        if not matches:
            continue
        if len(matches) != 1:
            return None
        term = matches.pop()
        if key == item.attribute:
            if term not in value and value not in term:
                return None
        elif key == "category":
            # A postposed fit ("裤子就爱宽松的") is a garment-specific
            # preference. Preposed modifiers belong to the category row.
            if phrase.index(term) > phrase.index(value):
                return None
            if conditions.get("category", term) != term:
                return None
            conditions["category"] = term
        elif item.attribute == "category":
            supplied = conditions.get(key, term)
            if term not in supplied and supplied not in term:
                return None
            conditions[key] = supplied
    scoped = bool(occasions or seasons or formality or conditions)
    if not scoped and scope.type == "contextual":
        return None
    return {
        "type": "contextual" if scoped else "global",
        "occasions": sorted(occasions),
        "formality": formality,
        "seasons": seasons,
        "conditions": dict(sorted(conditions.items())),
    }


_MANUAL_FIELDS = frozenset(_DOMAIN) | {
    "brand", "occasion", "silhouette", "length", "color_combination", "layering",
    "proportion", "budget", "price_range", "channel", "season",
}
_MANUAL_VALUE = re.compile(r"[\w .+\-·/￥¥元~至%]{1,64}")
_PERSONAL_FACT = re.compile(
    r"北京|上海|广州|深圳|居住|出生|住址|老家|宠物|养猫|养狗|上班族|职业|工作单位|"
    r"\d{1,2}月|(?:phone|address|password|email|passport|location|employer)\b", re.I
)


def validate_manual_preference(dimension: str, attribute: str, value: str) -> None:
    """Allow the wardrobe editor's controlled fields and short, explicit values."""
    if dimension not in MEMORY_DIMENSIONS or attribute not in _MANUAL_FIELDS:
        raise ValueError("仅支持穿搭偏好属性")
    if (
        not _MANUAL_VALUE.fullmatch(value) or _UNSAFE.search(value)
        or _PERSONAL_FACT.search(value)
        or scan_prompt_injection(value, source="manual_preference").signal_count
    ):
        raise ValueError("请仅填写简短的穿搭偏好，不要包含个人隐私")


def validate_event_scope(raw: dict[str, Any]) -> dict[str, Any]:
    try:
        scope = EvidenceScope.model_validate(raw)
    except ValidationError as exc:
        raise ValueError("无法识别偏好适用范围") from exc
    if (
        any(tag not in OCCASIONS for tag in scope.occasions)
        or any(not season_key(tag) for tag in scope.seasons)
        or scope.formality not in {"", "正式", "休闲", "商务", "正装", "formal", "casual", "business"}
    ):
        raise ValueError("请使用穿搭场景或季节作为适用范围")
    for field, term in scope.conditions.items():
        validate_manual_preference("garment", field, term)
    return {**scope.model_dump(), "seasons": [season_key(tag) for tag in scope.seasons]}


def extract_language_evidence(llm: Any, request: str) -> list[dict[str, Any]]:
    """Return validated preference evidence, or an empty list on provider failure."""
    if llm is None or not request.strip():
        return []
    security_report = scan_prompt_injection(request, source="memory_extraction")
    if security_report.signal_count:
        observability.record_operation(
            "prompt_security",
            success=True,
            degraded=True,
            component="memory_extractor",
            signal_count=security_report.signal_count,
        )
        return []
    clauses = _clauses(request)
    if not clauses:
        return []
    try:
        system, user = build_memory_extraction_prompt("\n".join(clauses))
        payload, _diagnostics = llm.chat_json(
            system=system,
            user=user,
            json_schema=MemoryEvidenceList.model_json_schema(),
        )
        raw_items = MemoryEvidenceList.model_validate(payload).evidence
    except Exception:
        return []

    evidence: list[dict[str, Any]] = []
    for raw in raw_items:
        try:
            item = MemoryEvidence.model_validate(raw)
        except ValidationError:
            continue
        value = _normalize(item.value)
        valid_scopes = [
            scope for clause in clauses
            if (scope := _grounded_scope(item, _normalize(clause))) is not None
        ]
        if len(valid_scopes) != 1:
            continue
        scope = valid_scopes[0]
        fields = [item.attribute, value, scope["formality"], *scope["occasions"], *scope["conditions"].values()]
        if scan_prompt_injection(" ".join(fields), source="memory_output").signal_count:
            continue
        claim = {
            "dimension": item.dimension,
            "attribute": item.attribute,
            "value": value,
            "polarity": item.polarity,
            "scope": scope,
        }
        if any(all(row[key] == val for key, val in claim.items()) for row in evidence):
            continue
        evidence.append({**claim, "strength": item.strength, "source": "llm_request"})
    return evidence


extract_memories = extract_language_evidence


__all__ = ["MEMORY_PROMPT_VERSION", "extract_language_evidence", "extract_memories"]
