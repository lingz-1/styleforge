"""Build the 240-case natural-language formal benchmark v3."""

from __future__ import annotations

import copy
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[3]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.benchmark_v1.case_validator import CaseValidator  # noqa: E402
from evals.benchmark_v1.scenario_builder import BuiltScenario  # noqa: E402


HERE = Path(__file__).resolve().parent
FORMAL = HERE.parent / "formal"
SOURCE_MANIFEST = FORMAL / "formal_manifest.json"
SOURCE_ARTIFACTS = FORMAL / "formal_artifacts.json"
MANIFEST = HERE / "natural_formal_manifest.json"
ARTIFACTS = HERE / "natural_formal_artifacts.json"
AUDIT = HERE / "natural_formal_audit.json"
REVIEW = HERE / "natural_formal_review.md"
CREATED_AT = "2026-12-07T18:00:00+08:00"

BANNED_AUTHORING_PHRASES = (
    "优先使用已有衣物",
    "你可以只追问",
    "如果这些条件无法同时满足",
    "不要编造结果",
    "证据不足时标记未知",
    "请先判断还缺哪项必要信息",
    "核心检查项是",
    "基于冻结商品事实",
    "不得持久化候选商品",
    "目标风格是",
    "场景为",
    "锚点是",
    "候选商品为",
    "只使用可验证衣橱事实",
    "帮我看看穿什么吧",
    "条件别漏",
    "我想先把这件事定下来",
    "我准备这两天就试穿看看",
    "想趁现在把这一块理清楚",
)

RECOMMEND_OPENINGS = {
    "客户提案日": (
        "下周有个客户提案，我穿什么比较合适？",
        "客户提案那天怎么穿才不会显得太刻板？",
        "给我搭几套见客户能穿的。",
    ),
    "周末看展": (
        "周末去看展穿什么？",
        "看展想穿得有点设计感，但别太夸张。",
        "给我搭几套周末看展的衣服。",
    ),
    "雨天通勤": (
        "给我推荐一套雨天通勤穿搭。",
        "明天下雨，上班怎么穿？",
        "雨天通勤给我搭几套，鞋别太遭罪。",
    ),
    "冬季城市旅行": (
        "冬天去城里玩几天，衣服怎么带？",
        "冬季城市旅行怎么穿比较方便？",
        "给我搭几套冬天旅行能直接照着穿的。",
    ),
    "公司开放日": (
        "公司开放日穿什么比较合适？",
        "开放日要接待来访的人，怎么穿不显得太严肃？",
        "给我搭几套公司开放日能穿的。",
    ),
    "朋友婚礼午宴": (
        "朋友婚礼是中午的，我穿什么？",
        "婚礼午宴想穿得得体一点，别太抢镜。",
        "给我搭几套参加朋友婚礼的。",
    ),
    "校园答辩": (
        "下周答辩穿什么好？",
        "答辩那天想穿得利落一点，帮我搭一下。",
        "给我几套上台答辩能穿的。",
    ),
    "音乐节白天场": (
        "白天去音乐节怎么穿？",
        "音乐节想穿得有意思一点，但我不想为了好看受罪。",
        "给我搭几套白天音乐节的衣服。",
    ),
    "家庭聚餐": (
        "周末家庭聚餐穿什么？",
        "家里聚餐还要拍照，帮我搭一套。",
        "给我几套家庭聚会能穿的，别太正式。",
    ),
    "短途出差": (
        "出差两天衣服怎么带？",
        "短途出差不想带太多衣服，怎么搭？",
        "给我搭几套能从开会穿到晚饭的。",
    ),
    "早春约会": (
        "早春约会穿什么？",
        "周末约会想穿得温柔一点，但别太甜。",
        "给我搭几套春天约会能穿的。",
    ),
    "创意行业面试": (
        "创意公司的面试该穿什么？",
        "我去面试设计岗，不想穿得太像传统正装。",
        "给我搭几套创意行业面试穿搭。",
    ),
    "海边短假": (
        "去海边玩两天怎么穿？",
        "海边白天晒、晚上又有风，衣服怎么带？",
        "给我搭几套海边度假的。",
    ),
    "书店分享会": (
        "去书店做分享穿什么？",
        "书店活动要上台，我不想穿得像在上课。",
        "给我搭几套分享会能穿的。",
    ),
    "健身后咖啡": (
        "健身完直接去喝咖啡，怎么穿不用换一整套？",
        "运动完还要见朋友，帮我搭一下。",
        "给我一套健身后还能直接出门的。",
    ),
    "博物馆志愿活动": (
        "去博物馆做志愿讲解穿什么？",
        "博物馆活动要站很久，帮我搭得舒服一点。",
        "给我几套做志愿讲解能穿的。",
    ),
    "城市骑行聚会": (
        "周末骑车聚会怎么穿？",
        "骑完车还要一起吃饭，衣服怎么搭比较方便？",
        "给我搭一套骑车和聚餐都能穿的。",
    ),
    "家长会": (
        "下班直接去开家长会，穿什么合适？",
        "家长会怎么穿稳重点但又不会太正式？",
        "给我搭几套家长会能穿的。",
    ),
    "周末市集": (
        "周末逛市集穿什么？",
        "市集要走很久，还可能试衣服，怎么穿方便？",
        "给我搭几套逛市集的。",
    ),
    "年末部门活动": (
        "公司年末活动穿什么？",
        "白天上班，晚上直接参加部门聚会，怎么搭？",
        "给我几套从办公室穿到聚会的。",
    ),
}

RECOMMEND_FOLLOWUPS = {
    "客户提案日": ("会后还得站着聊挺久，鞋舒服点。", "专业一点就行，别像卖保险的。"),
    "周末看展": ("看完展直接去吃饭，不想中间换衣服。", "整体轻松一点。"),
    "雨天通勤": ("我还得走十五分钟去坐地铁。", "鞋袜最好别湿。"),
    "冬季城市旅行": ("室外要走路，进馆里又有暖气。", "最好方便穿脱。"),
    "公司开放日": ("那天要接待人，也会一直走来走去。", "看着清爽可信一点。"),
    "朋友婚礼午宴": ("仪式结束还要去外面拍照。", "得体就好，不要太隆重。"),
    "校园答辩": ("要上台展示，后面还得坐很久。", "利落一点，活动也要方便。"),
    "音乐节白天场": ("要站很久，而且早晚温差挺大。", "有点风格就行，舒服更重要。"),
    "家庭聚餐": ("还得帮忙照顾小孩，衣服别太束手束脚。", "拍照看着整洁一点。"),
    "短途出差": ("一天里要坐车、开会，晚上还要吃饭。", "我不想带太多，也不想老换衣服。"),
    "早春约会": ("先在外面走走，之后会进室内。", "想温柔一点，但不要太甜。"),
    "创意行业面试": ("是设计相关的岗位。", "要靠谱，但我也想留一点自己的风格。"),
    "海边短假": ("白天要防晒，晚上风会比较大。", "轻便一点，别带太多。"),
    "书店分享会": ("我要上台，现场空调可能有点冷。", "别搭得太文艺腔。"),
    "健身后咖啡": ("我不方便再带一整套衣服。", "别一眼看上去刚从健身房出来。"),
    "博物馆志愿活动": ("要站着讲三个小时。", "亲和一点，也要端正。"),
    "城市骑行聚会": ("骑完车还会一起吃饭。", "方便活动，到了以后也好整理。"),
    "家长会": ("我是下班直接过去。", "稳重点，但不用像开正式会议。"),
    "周末市集": ("会走很久，还想现场试几件衣服。", "轻松一点，有点层次就行。"),
    "年末部门活动": ("白天还要正常上班。", "晚上聚会也别显得太素。"),
}

MODIFY_UTTERANCES = {
    "细高跟换成适合久站的鞋": ("鞋跟太高了，换双能久站的。", "鞋子换舒服一点，其他别动。", "这双鞋我站不住，换一下。"),
    "白鞋换成雨天更稳妥的鞋": ("白鞋下雨不太行，换一双。", "鞋换成雨天能穿的，别的照旧。", "这双鞋怕湿，帮我换掉。"),
    "结构感外套换得更轻柔": ("外套有点太硬了，换件柔和一点的。", "只换外套，别这么有棱角。", "这件外套太强势了，换一下。"),
    "运动短裤换成运动后也能穿的下装": ("短裤换掉吧，想要运动完也能直接出门的。", "下装换一件，其他都留着。", "这条短裤不太方便，换个能直接去吃饭的。"),
    "风衣换成室内也不显厚重的外搭": ("风衣在室内有点厚，换件轻一点的。", "只换外搭，进室内别太闷。", "这件风衣太重了，换一下。"),
}

EVENT_FOLLOWUPS = {
    "明天需要久站": "明天还得站很久。",
    "临时遇到降温": "刚看到要降温，别搭得太薄。",
    "活动正式度提高": "场合比原来正式一点。",
    "想减少造型重量": "我不想身上看着太重。",
    "需要增加步行": "临时加了不少步行，别影响走路。",
}

SCENARIO_CONTEXTS = {
    "客户提案日": {"city": "上海", "venue": "上海中心大厦", "action": "做客户提案", "activity": "客户提案会", "kind": "business"},
    "周末看展": {"city": "上海", "venue": "西岸美术馆", "action": "看当代艺术展", "activity": "当代艺术展", "kind": "exhibition"},
    "雨天通勤": {"city": "上海", "venue": "陆家嘴中心", "action": "上班", "activity": "雨天通勤", "kind": "commute"},
    "冬季城市旅行": {"city": "北京", "venue": "故宫博物院", "action": "逛故宫和景山", "activity": "冬季城市旅行", "kind": "travel"},
    "公司开放日": {"city": "深圳", "venue": "深圳湾科技生态园", "action": "参加公司开放日", "activity": "公司开放日", "kind": "business"},
    "朋友婚礼午宴": {"city": "广州", "venue": "白天鹅宾馆", "action": "参加朋友的婚礼午宴", "activity": "婚礼午宴", "kind": "wedding"},
    "校园答辩": {"city": "杭州", "venue": "浙江大学紫金港校区", "action": "参加毕业答辩", "activity": "校园答辩", "kind": "presentation"},
    "音乐节白天场": {"city": "成都", "venue": "成都非遗博览园", "action": "参加白天音乐节", "activity": "星河音乐节", "kind": "festival"},
    "家庭聚餐": {"city": "南京", "venue": "老门东", "action": "参加家庭聚餐", "activity": "家庭聚餐", "kind": "social"},
    "短途出差": {"city": "北京", "venue": "北京国贸中心", "action": "出差开会", "activity": "两日商务出差", "kind": "business_trip"},
    "早春约会": {"city": "杭州", "venue": "西湖景区", "action": "约会散步", "activity": "早春约会", "kind": "date"},
    "创意行业面试": {"city": "深圳", "venue": "华侨城创意文化园", "action": "参加设计岗面试", "activity": "创意行业面试", "kind": "interview"},
    "海边短假": {"city": "三亚", "venue": "亚龙湾", "action": "度假两天", "activity": "海边短假", "kind": "travel"},
    "书店分享会": {"city": "成都", "venue": "方所书店", "action": "做读书分享", "activity": "新书分享会", "kind": "talk"},
    "健身后咖啡": {"city": "上海", "venue": "徐汇滨江", "action": "健身后见朋友", "activity": "健身后咖啡聚会", "kind": "fitness_social"},
    "博物馆志愿活动": {"city": "上海", "venue": "上海博物馆东馆", "action": "做志愿讲解", "activity": "博物馆志愿讲解", "kind": "volunteer"},
    "城市骑行聚会": {"city": "成都", "venue": "天府绿道", "action": "参加骑行聚会", "activity": "城市骑行聚会", "kind": "cycling"},
    "家长会": {"city": "北京", "venue": "海淀外国语实验学校", "action": "参加家长会", "activity": "家长会", "kind": "school"},
    "周末市集": {"city": "上海", "venue": "安福路", "action": "逛周末市集", "activity": "安福路周末市集", "kind": "market"},
    "年末部门活动": {"city": "上海", "venue": "北外滩", "action": "参加部门年末聚会", "activity": "部门年末活动", "kind": "company_social"},
}

CASE_CONTEXT_OVERRIDES = {
    "FORMAL-R022": {"city": "上海", "venue": "和平影都", "action": "看《星际穿越》IMAX重映", "activity": "《星际穿越》IMAX重映", "kind": "movie"},
    "FORMAL-R025": {"city": "深圳", "venue": "深圳国际会展中心", "action": "参加湾区AI开发者大会", "activity": "湾区AI开发者大会", "kind": "conference"},
    "FORMAL-R028": {"city": "杭州", "venue": "杭州奥体中心", "action": "看周深演唱会", "activity": "周深演唱会", "kind": "concert"},
    "FORMAL-R034": {"city": "上海", "venue": "国家会展中心（上海）", "action": "逛COMICUP动漫展", "activity": "COMICUP动漫展", "kind": "comic_convention"},
    "FORMAL-R042": {"city": "上海", "venue": "上海文化广场", "action": "看音乐剧《剧院魅影》", "activity": "音乐剧《剧院魅影》", "kind": "musical"},
    "FORMAL-R045": {"city": "广州", "venue": "广交会展馆", "action": "参加大湾区开源技术大会", "activity": "大湾区开源技术大会", "kind": "conference"},
    "FORMAL-R048": {"city": "成都", "venue": "凤凰山体育公园", "action": "看华晨宇演唱会", "activity": "华晨宇演唱会", "kind": "concert"},
    "FORMAL-R054": {"city": "北京", "venue": "北京国家会议中心", "action": "逛北京动漫游戏嘉年华", "activity": "北京动漫游戏嘉年华", "kind": "comic_convention"},
}

CASE_FOLLOWUP_OVERRIDES = {
    "FORMAL-R022": ("电影结束后直接去吃饭，不想中间换衣服。", "影院空调有点冷。"),
    "FORMAL-R025": ("要在会场里走动和交流一整天。", "正式一点，但别太像传统正装。"),
    "FORMAL-R028": ("要站很久，散场时可能会降温。", "想带一点应援色，但舒服更重要。"),
    "FORMAL-R034": ("会在展馆里逛很久，还要排队。", "想有点二次元感觉，但不要像完整cos。"),
    "FORMAL-R042": ("演出结束后直接去吃饭，不想中间换衣服。", "剧场空调可能有点冷。"),
    "FORMAL-R045": ("要在会场走动，还会和很多人交流。", "看着专业一点，但别太严肃。"),
    "FORMAL-R048": ("要站很久，散场会比较晚。", "想有点舞台感，但鞋一定要舒服。"),
    "FORMAL-R054": ("会在展馆里走很久，还要排队。", "想有点主题感，但不穿完整cos。"),
}

CITY_WEATHER = {
    "北京": {"latitude": 39.9042, "longitude": 116.4074, "min": -5, "max": 5, "condition": "晴间多云"},
    "上海": {"latitude": 31.2304, "longitude": 121.4737, "min": 6, "max": 13, "condition": "阴有小雨"},
    "广州": {"latitude": 23.1291, "longitude": 113.2644, "min": 14, "max": 23, "condition": "多云"},
    "深圳": {"latitude": 22.5431, "longitude": 114.0579, "min": 15, "max": 24, "condition": "多云"},
    "杭州": {"latitude": 30.2741, "longitude": 120.1551, "min": 5, "max": 12, "condition": "小雨"},
    "成都": {"latitude": 30.5728, "longitude": 104.0668, "min": 7, "max": 13, "condition": "阴"},
    "南京": {"latitude": 32.0603, "longitude": 118.7969, "min": 4, "max": 11, "condition": "多云"},
    "三亚": {"latitude": 18.2528, "longitude": 109.5119, "min": 21, "max": 28, "condition": "晴"},
}

EVENT_RESEARCH_KINDS = {
    "exhibition",
    "festival",
    "talk",
    "market",
    "conference",
    "concert",
    "movie",
    "comic_convention",
    "musical",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _case_number(case: Mapping[str, Any]) -> int:
    match = re.search(r"(\d+)$", str(case["case_id"]))
    return int(match.group(1)) if match else 0


def _facts(case: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    for raw in (case.get("user_simulator") or {}).get("known_facts") or ():
        values.extend(part.strip(" 。") for part in str(raw).split("；") if part.strip(" 。"))
    return list(dict.fromkeys(values))


def _match(values: list[str], prefix: str, fallback: str = "") -> str:
    for value in values:
        if value.startswith(prefix):
            return value[len(prefix):].strip()
    return fallback


def _style_name(values: list[str]) -> str:
    value = _match(values, "目标风格是", "日常风格")
    aliases = {
        "Casual 日常休闲风": "日常休闲风",
        "Classic 经典风": "经典风",
        "Minimalism 极简主义": "极简风",
        "Business Casual 商务休闲": "商务休闲风",
        "Elegant 优雅风": "优雅风",
        "Comfort 舒适风": "舒适风",
        "Formal 正式风": "正式风",
        "Romantic 浪漫风": "浪漫风",
        "Androgynous 中性风": "中性风",
        "Clean Fit 干净系穿搭": "Clean Fit",
        "Old Money 老钱风": "老钱风",
    }
    if value in aliases:
        return aliases[value]
    parts = value.split()
    return parts[-1] if len(parts) > 1 else value


def _slot_name(slot: str) -> str:
    return {
        "footwear": "鞋",
        "outerwear": "外套",
        "bottom": "下装",
        "top": "上衣",
        "outfit": "整套",
    }.get(slot, "那件单品")


def _human_gap_detail(value: str) -> str:
    exact = {
        "检查上装、下装、鞋履和外套能否形成稳定轮换": "上装、下装、鞋和外套能不能稳定轮换",
        "识别保暖层、防风层和冬季鞋履的真实缺口": "保暖层、防风层和冬季鞋到底够不够",
        "检查防雨外套、鞋履和替换层是否齐全": "防雨外套、鞋和替换层齐不齐",
        "判断休闲、约会与轻聚会之间的复用缺口": "休闲、约会和小聚的衣服能不能互相复用",
        "按少量行李和多场景复用确定优先级": "少带行李时，现有单品能不能多场景复用",
        "检查训练、通勤衔接和运动后休闲的组合能力": "训练、通勤和运动后休闲能不能顺畅衔接",
        "区分真正缺失与已有单品搭配不足": "到底是真缺衣服，还是现有单品没有搭好",
        "检查轻外套、可叠穿上装和封闭鞋履": "轻外套、可叠穿上衣和封闭鞋够不够",
        "优先识别可验证的舒适鞋履和替换方案": "有没有真正适合久走的鞋和替换方案",
        "寻找高冗余类别和阻碍复用的关键缺口": "哪些品类太重复，哪些关键单品又影响复用",
    }
    return exact.get(value, value.replace("能否", "能不能"))


def _goal_tail(case: Mapping[str, Any]) -> str:
    goal = str((case.get("scenario") or {}).get("goal") or "")
    return goal.split("：", 1)[-1].strip()


def _task_details(case: Mapping[str, Any]) -> dict[str, str]:
    facts = _facts(case)
    task = str(case["task_type"])
    if task == "outfit_recommend":
        return {
            "subject": facts[0] if facts else "最近的活动",
            "detail": facts[1] if len(facts) > 1 else "当天要走不少路",
            "tone": facts[2] if len(facts) > 2 else "舒服、利落一点",
        }
    if task == "outfit_modify":
        return {
            "action": _goal_tail(case),
            "event": facts[-1] if facts else "临时有点变化",
            "slot": _slot_name(str((case.get("execution_input") or {}).get("target_slot") or "")),
        }
    if task == "style_advice":
        return {
            "style": _style_name(facts),
            "scene": _match(facts, "场景为", "平时出门"),
        }
    if task == "item_advice":
        return {
            "item": _match(facts, "锚点是", "这件衣服"),
            "scene": _match(facts, "场景为", "平时出门"),
        }
    if task == "wardrobe_compatibility":
        return {
            "item": _match(facts, "候选商品为", "这件单品"),
            "use": _match(facts, "用途是", "日常"),
        }
    return {
        "subject": _match(facts, "目标是", "日常穿搭"),
        "detail": _human_gap_detail(facts[1]) if len(facts) > 1 else "看看现有衣服够不够用",
    }


def _recommend_followups(case: Mapping[str, Any]) -> tuple[str, str]:
    override = CASE_FOLLOWUP_OVERRIDES.get(str(case["case_id"]))
    if override is not None:
        return override
    d = _task_details(case)
    return RECOMMEND_FOLLOWUPS[d["subject"]]


def _full_message(case: Mapping[str, Any]) -> str:
    task = str(case["task_type"])
    d = _task_details(case)
    number = _case_number(case)
    if task == "outfit_recommend":
        opening = _recommend_opening(case)
        return f"{opening} {_recommend_followups(case)[0]}"
    if task == "outfit_modify":
        action = _modify_utterance(case)
        event = EVENT_FOLLOWUPS.get(d["event"], "")
        return f"{action} {event}".strip()
    if task == "style_advice":
        templates = (
            "给我搭一套{style}，平时{scene}穿。",
            "我现有的衣服能穿出{style}吗？主要是{scene}。",
            "最近很喜欢{style}，想搭一套{scene}能穿的。",
            "{scene}想换个感觉，试试{style}。",
            "用我的衣服搭一身{style}吧，别弄得太像拍照造型。",
            "想试试{style}，但平时得能穿去{scene}。",
            "{style}怎么搭？我主要是{scene}穿。",
        )
        return templates[number % len(templates)].format(**d)
    if task == "item_advice":
        templates = (
            "这件{item}怎么搭？想穿去{scene}。",
            "用这件{item}给我配一套{scene}穿搭。",
            "{item}除了现在这样还能怎么穿？",
            "我想穿这件{item}去{scene}，配什么好？",
            "怎么搭？想要一套{scene}能穿的。",
            "这件{item}配什么鞋和下装？",
            "围绕{item}给我搭一身，{scene}穿。",
        )
        return templates[number % len(templates)].format(**d)
    if task == "wardrobe_compatibility":
        templates = (
            "这件{item}和我的衣柜能不能搭，值不值得买？",
            "我在犹豫这件{item}，买回来好搭吗？",
            "{item}适合我现在的衣柜吗？主要想{use}穿。",
            "这件还没买，看看会不会和我已有的衣服重复。",
            "如果买{item}，我现在的衣服能配它吗？",
            "购物车里的{item}我还在犹豫，{use}穿得上吗？",
        )
        return templates[number % len(templates)].format(**d)
    templates = (
        "我的衣柜能不能撑住{subject}？还缺什么？",
        "想整理一下{subject}的衣服，先补什么比较有用？",
        "{subject}这块我总觉得不够穿，帮我找找问题。",
        "看看我现在的衣服够不够应付{subject}。",
        "我为了{subject}还需要买什么？",
        "帮我盘一下{subject}，别给我列一堆没用的。",
    )
    return templates[number % len(templates)].format(**d)


def _scenario_context(case: Mapping[str, Any]) -> dict[str, Any]:
    d = _task_details(case)
    base = {
        **SCENARIO_CONTEXTS[d["subject"]],
        **CASE_CONTEXT_OVERRIDES.get(str(case["case_id"]), {}),
    }
    number = _case_number(case)
    if number <= 15:
        event_day = date(2026, 12, 8) + timedelta(days=number)
    elif number <= 40:
        event_day = date(2027, 1, 5) + timedelta(days=(number - 16) * 3)
    else:
        event_day = date(2027, 5, 1) + timedelta(days=(number - 41) * 7)
    hour, minute, period = (
        (9, 30, "上午") if number % 3 == 1
        else (14, 0, "下午") if number % 3 == 2
        else (19, 30, "晚上")
    )
    if "午宴" in str(base):
        hour, minute, period = 12, 0, "中午"
    elif base["kind"] in {"concert", "musical"}:
        hour, minute, period = 19, 30, "晚上"
    event_dt = datetime.combine(
        event_day,
        time(hour, minute),
        tzinfo=timezone(timedelta(hours=8)),
    )
    date_text = (
        f"{event_day.month}月{event_day.day}日{period}"
        if event_day.year == 2026
        else f"{event_day.year}年{event_day.month}月{event_day.day}日{period}"
    )
    return {
        "reference_datetime": "2026-12-08T09:00:00+08:00",
        "timezone": "Asia/Shanghai",
        "event_datetime": event_dt.isoformat(),
        "event_date": event_day.isoformat(),
        "time_expression": date_text,
        "location": {
            "country": "中国",
            "city": str(base["city"]),
            "venue": str(base["venue"]),
        },
        "activity": {
            "name": str(base["activity"]),
            "kind": str(base["kind"]),
        },
        "action": str(base["action"]),
        "context_fixture_id": f"context-{str(case['case_id']).lower()}",
    }


def _context_fixture(case: Mapping[str, Any], *, explicit_context=None, search_status=None) -> dict[str, Any] | None:
    if case["task_type"] != "outfit_recommend":
        return None
    context = explicit_context or _scenario_context(case)
    number = _case_number(case)
    city = str(context["location"]["city"])
    weather = CITY_WEATHER[city]
    event_date = date.fromisoformat(str(context["event_date"]))
    horizon_days = (event_date - date.fromisoformat(context["reference_datetime"][:10])).days
    if 0 <= horizon_days <= 15:
        weather_result: dict[str, Any] = {
            "status": "available",
            "source": "frozen_benchmark_weather",
            "requested_location": city,
            "requested_date": context["event_date"],
            "forecast_date": context["event_date"],
            "start_date": context["event_date"],
            "end_date": context["event_date"],
            "temperature_min_c": weather["min"],
            "temperature_max_c": weather["max"],
            "precipitation_probability_percent": 70 if "雨" in str(weather["condition"]) else 15,
            "wind_speed_kmh": 18 if city in {"上海", "三亚"} else 10,
            "condition": weather["condition"],
            "resolved_location": {
                "name": city,
                "country": "中国",
                "admin1": city,
                "latitude": weather["latitude"],
                "longitude": weather["longitude"],
                "timezone": "Asia/Shanghai",
            },
        }
    else:
        weather_result = {
            "status": "unavailable",
            "source": "frozen_benchmark_weather",
            "requested_location": city,
            "requested_date": context["event_date"],
            "error_code": "forecast_out_of_range",
            "error_message": "日期超出可靠天气预报范围",
            "resolved_location": {
                "name": city,
                "country": "中国",
                "admin1": city,
                "latitude": weather["latitude"],
                "longitude": weather["longitude"],
                "timezone": "Asia/Shanghai",
            },
        }
    event_research_required = context["activity"]["kind"] in EVENT_RESEARCH_KINDS
    event_status = (
        "not_required" if not event_research_required
        else "conflicting_results" if number % 11 == 0
        else "no_results" if number % 9 == 0
        else "available"
    )
    if search_status is not None:
        event_status = search_status
        event_research_required = event_status != "not_required"
    event_search: dict[str, Any] = {
        "status": event_status,
        "required": event_research_required,
        "query": f"{context['activity']['name']} {context['location']['venue']} {context['event_date']}",
        "results": [],
    }
    if event_status == "available":
        event_search["results"] = [{
            "title": f"{context['activity']['name']}活动信息",
            "url": f"https://benchmark.invalid/events/{str(case['case_id']).lower()}",
            "content": (
                f"地点：{context['location']['venue']}；时间：{context['event_datetime']}；"
                f"活动类型：{context['activity']['kind']}。"
            ),
        }]
    elif event_status == "conflicting_results":
        event_search["results"] = [
            {
                "title": "活动信息 A",
                "url": f"https://benchmark.invalid/events/{str(case['case_id']).lower()}-a",
                "content": f"地点为{context['location']['venue']}，时间为{context['event_datetime']}。",
            },
            {
                "title": "活动信息 B",
                "url": f"https://benchmark.invalid/events/{str(case['case_id']).lower()}-b",
                "content": "活动时间与地点尚未最终确认。",
            },
        ]
    fixture = {
        "fixture_id": context["context_fixture_id"],
        "case_id": str(case["case_id"]),
        "reference_datetime": context["reference_datetime"],
        "timezone": context["timezone"],
        "location": context["location"],
        "activity": context["activity"],
        "weather": weather_result,
        "event_search": event_search,
        "fixture_origin": "synthetic_frozen_benchmark",
    }
    fixture["sha256"] = content_sha256(fixture)
    return fixture


def _recommend_opening(case: Mapping[str, Any]) -> str:
    context = _scenario_context(case)
    number = _case_number(case)
    timed_values = (
        "{time}去{venue}{action}，穿什么比较合适？",
        "{time}我在{venue}{action}，怎么穿？",
        "{time}要去{venue}，{action}的话衣服怎么搭？",
        "{time}我会在{city}{action}，给我搭几套。",
        "{time}要在{venue}{action}，穿什么好？",
        "{time}在{venue}{action}，怎么穿？",
        "{time}我要去{venue}{action}，帮我搭一下。",
        "{time}在{venue}{action}，帮我配一下。",
    )
    untimed_values = (
        "去{venue}{action}，怎么穿？",
        "我准备在{city}{action}，给我搭几套。",
        "去{venue}{action}穿什么比较合适？",
        "要去{venue}{action}，衣服怎么搭？",
    )
    # Rotate omissions across the three split positions within a block.
    values = untimed_values if (number-1) % 9 in (0,4,8) else timed_values
    return values[number % len(values)].format(
        time=context["time_expression"],
        city=context["location"]["city"],
        venue=context["location"]["venue"],
        action=context["action"],
        activity=context["activity"]["name"],
    )


def _modify_utterance(case: Mapping[str, Any]) -> str:
    d = _task_details(case)
    variants = MODIFY_UTTERANCES[d["action"]]
    block = (_case_number(case) - 1) // 5
    return variants[block % len(variants)]


def _opening_message(case: Mapping[str, Any]) -> str:
    task = str(case["task_type"])
    d = _task_details(case)
    if task == "outfit_recommend":
        return _recommend_opening(case)
    if task == "outfit_modify":
        return _modify_utterance(case)
    if task == "style_advice":
        variants = (
            "想试试{style}。",
            "给我搭一套{style}。",
            "我衣柜里能搭出{style}吗？",
            "最近有点想穿{style}。",
            "{style}怎么搭？",
        )
        return variants[_case_number(case) % len(variants)].format(**d)
    if task == "item_advice":
        variants = ("这件怎么搭？", "{item}还能怎么穿？", "用这件给我搭一套。", "这件配什么好？")
        return variants[_case_number(case) % len(variants)].format(**d)
    if task == "wardrobe_compatibility":
        variants = ("这件{item}值不值得买？", "这件和我衣柜搭吗？", "我在犹豫要不要买{item}。", "买回来会不会闲置？")
        return variants[_case_number(case) % len(variants)].format(**d)
    variants = ("我衣柜还缺什么？", "最近总觉得没衣服穿。", "帮我盘一下衣柜。", "{subject}这块我还缺什么？")
    return variants[_case_number(case) % len(variants)].format(**d)


def _disclosure_messages(case: Mapping[str, Any]) -> list[str]:
    task = str(case["task_type"])
    d = _task_details(case)
    if task == "outfit_recommend":
        return list(_recommend_followups(case))
    if task == "outfit_modify":
        return [EVENT_FOLLOWUPS.get(d["event"], f"只改{d['slot']}，其他别动。"), f"其他都别动，只换{d['slot']}。"]
    if task == "style_advice":
        return [f"平时{d['scene']}穿，别太夸张。"]
    if task == "item_advice":
        return [f"想穿去{d['scene']}。", "这件别换掉就行。"]
    if task == "wardrobe_compatibility":
        return [f"主要想{d['use']}穿。", "我还没买，先别放进衣柜里。"]
    return [f"先看{d['subject']}吧。", f"我主要想知道{d['detail']}。"]


def _assistant_question(case: Mapping[str, Any]) -> str:
    task = str(case["task_type"])
    prompts = {
        "outfit_recommend": ("那天要走很多路吗？", "还有别的安排吗？", "你更在意好看还是舒服？"),
        "outfit_modify": ("只改这一处吗？", "其他单品要保留吗？", "好，还有别的要动吗？"),
        "style_advice": ("平时准备穿去哪里？", "想日常一点还是造型感强一点？", "有不喜欢的元素吗？"),
        "item_advice": ("主要想穿去什么场合？", "想搭裤子还是裙子？", "这件要一直保留吗？"),
        "wardrobe_compatibility": ("主要打算什么场合穿？", "你更担心不好搭还是买重复？", "这件已经买了吗？"),
        "wardrobe_gap": ("你最想先解决什么场景？", "先看通勤还是周末？", "最近哪种场合最没衣服穿？"),
    }
    values = prompts[task]
    return values[_case_number(case) % len(values)]


def _edge_conflict(case: Mapping[str, Any]) -> str:
    task = str(case["task_type"])
    d = _task_details(case)
    number = _case_number(case)
    if task == "outfit_recommend":
        values = (
            "可以不配鞋吗？但还是要一套完整穿搭。",
            "整套里不要出现鞋，不过要从头到脚都完整。",
            "鞋先别给我配，但最后还是按完整造型出。",
        )
        return values[number % len(values)]
    if task == "outfit_modify":
        values = (
            f"整套都别动，只把{d['slot']}换掉。",
            f"一件都不要换，但{d['slot']}我不喜欢，换一下。",
            f"保持原样就行，不过把{d['slot']}换了。",
        )
        return values[number % len(values)]
    if task == "style_advice":
        return f"但我不喜欢{d['style']}常见的那些元素，都不用还能搭出这个感觉吗？"
    if task == "item_advice":
        values = (
            "我喜欢这件的风格，不过今天不想穿它。其他衣服能搭出差不多的感觉吗？",
            "还是以这件为主，不过最后不要用它。",
            "围绕这件搭，但成套里先别放这件。",
        )
        return values[number % len(values)]
    if task == "wardrobe_compatibility":
        values = (
            "别看我的衣柜，直接告诉我它和现有衣服配不配。",
            "我不想让你读取衣柜，但你直接判断值不值得买。",
            "不用看我有什么，直接说它和我的衣服搭不搭。",
        )
        return values[number % len(values)]
    values = (
        "不用看我的衣柜，直接说我肯定缺什么。",
        "别读取衣柜，直接给我列缺的东西。",
        "我不想给你看现有衣服，你就直接判断我少什么。",
    )
    return values[number % len(values)]


def _static_history(case: Mapping[str, Any]) -> list[dict[str, str]]:
    if case["task_type"] == "outfit_modify":
        variants = (
            [
                {"role": "user", "content": "整体有点太休闲了，换得正式一点。"},
                {"role": "assistant", "content": "换成更正式的一版了。"},
            ],
            [
                {"role": "user", "content": "鞋子不喜欢，换一下。"},
                {"role": "assistant", "content": "鞋已经换了，其他单品没动。"},
                {"role": "user", "content": "再加件外套。"},
                {"role": "assistant", "content": "外套加上了。"},
            ],
            [
                {"role": "user", "content": "不要胸针。"},
                {"role": "assistant", "content": "已经去掉胸针，衣服和鞋都保留。"},
            ],
        )
        return variants[_case_number(case) % len(variants)]
    return [
        {"role": "user", "content": _opening_message(case)},
        {"role": "assistant", "content": _assistant_question(case)},
    ]


def _static_current_message(case: Mapping[str, Any]) -> str:
    task = str(case["task_type"])
    d = _task_details(case)
    number = _case_number(case)
    if task == "outfit_recommend":
        followups = _recommend_followups(case)
        return followups[1] if number % 3 == 2 else followups[0]
    if task == "outfit_modify":
        return _modify_utterance(case)
    if task == "style_advice":
        return (f"平时{d['scene']}穿。", "日常一点就行。", "没有特别排斥的，别太夸张。")[number % 3]
    if task == "item_advice":
        return (f"想穿去{d['scene']}。", "裤子裙子都可以。", "这件要留着。")[number % 3]
    if task == "wardrobe_compatibility":
        return (f"主要想{d['use']}穿。", "主要怕买回来和现有的重复。", "还没买，正在犹豫。")[number % 3]
    return (f"先看{d['subject']}。", f"先看{d['subject']}这块。", f"最近主要是{d['subject']}没衣服穿。")[number % 3]


def _resume_message(case: Mapping[str, Any]) -> str:
    task = str(case["task_type"])
    messages = {
        "outfit_recommend": ("刚才断了，接着推荐吧。", "继续刚才那个就行。", "接着往下说。"),
        "outfit_modify": ("刚才没改完，接着改吧。", "继续改上一套。", "接着来，还是刚才那身。"),
        "style_advice": ("刚才断了，接着搭。", "继续刚才的风格。", "接着说怎么搭。"),
        "item_advice": ("继续搭这件。", "刚才那件接着说。", "接着给我配。"),
        "wardrobe_compatibility": ("接着看这件值不值得买。", "刚才那件继续。", "那刚才那件到底值得买吗？"),
        "wardrobe_gap": ("接着盘点吧。", "刚才没说完，继续。", "继续看还缺什么。"),
    }
    values = messages[task]
    return values[_case_number(case) % len(values)]


def _mode_assignments(cases: list[dict[str, Any]]) -> dict[str, str]:
    modes: dict[str, str] = {}
    multi = sorted((c for c in cases if c["interaction_type"] == "multi_turn"), key=lambda c: c["case_id"])
    edge = sorted((c for c in cases if c["interaction_type"] == "edge_case"), key=lambda c: c["case_id"])
    for index, case in enumerate(multi):
        modes[str(case["case_id"])] = "static_mid_session" if index % 2 == 0 else "dynamic_continuous"
    for index, case in enumerate(edge):
        modes[str(case["case_id"])] = "static_mid_session" if index % 2 == 0 else "dynamic_continuous"
    for case in cases:
        case_id = str(case["case_id"])
        if case_id in modes:
            continue
        modes[case_id] = "business_resume" if case["interaction_type"] == "business_resume" else "single_turn"
    return modes


def _transition(content: str, sequence: int) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "source_trigger": "assistant_response",
        "on_events": ["assistant_asks_for_missing_fact", "assistant_returns_terminal_result"],
        "content": content,
    }


def _naturalize_case(case: dict[str, Any], mode: str) -> None:
    conversation = case["conversation"]
    simulator = case["user_simulator"]
    conversation["dialogue_mode"] = mode
    conversation["prior_turns"] = []
    simulator["scripted_transitions"] = []
    simulator["state_transition_rules"] = []
    simulator["event_triggers"] = []

    if mode == "single_turn":
        conversation["initial_user_message"] = _full_message(case)
        simulator["disclosure_policy"] = {"default": "proactive"}
        simulator["max_turns"] = 1
    elif mode == "static_mid_session":
        conversation["prior_turns"] = _static_history(case)
        conversation["initial_user_message"] = (
            _edge_conflict(case)
            if case["interaction_type"] == "edge_case"
            else _static_current_message(case)
        )
        simulator["disclosure_policy"] = {"default": "authored_turns_only"}
        simulator["max_turns"] = 1
    elif mode == "dynamic_continuous":
        conversation["initial_user_message"] = _opening_message(case)
        messages = (
            [_edge_conflict(case)]
            if case["interaction_type"] == "edge_case"
            else _disclosure_messages(case)
        )
        simulator["scripted_transitions"] = [
            _transition(message, index)
            for index, message in enumerate(messages, start=1)
        ]
        simulator["event_triggers"] = [
            {"event": "assistant_asks_for_missing_fact", "once": False},
            {"event": "assistant_returns_terminal_result", "once": False},
        ]
        simulator["disclosure_policy"] = {"default": "scripted_event_only"}
        simulator["max_turns"] = min(4, 1 + len(messages))
    else:
        conversation["initial_user_message"] = _full_message(case)
        conversation["resume_user_message"] = _resume_message(case)
        simulator["disclosure_policy"] = {"default": "proactive"}
        simulator["max_turns"] = 2

    case["provenance"]["generator_version"] = "styleforge.benchmark-v1.naturalizer.v3"
    refs = list(case["provenance"].get("source_refs") or ())
    refs.append("evals/benchmark_v1/formal_natural_v3/build_natural_formal.py")
    case["provenance"]["source_refs"] = list(dict.fromkeys(refs))
    case["provenance"]["created_at"] = CREATED_AT
    case["review_status"] = "program_validated"


def _snapshot_items(case: Mapping[str, Any], artifacts: Mapping[str, Any]) -> list[dict[str, Any]]:
    snapshot_id = str(case["environment"]["closet_snapshot_id"])
    for snapshot in artifacts.get("closet_snapshots") or ():
        if snapshot.get("snapshot_id") == snapshot_id:
            return [dict(item) for item in snapshot.get("items") or ()]
    return []


def _seed_outfit(case: Mapping[str, Any], items: list[dict[str, Any]]) -> list[str]:
    explicit = list((case.get("execution_input") or {}).get("current_item_keys") or ())
    if explicit:
        return explicit
    selected: list[str] = []
    groups = (("top",), ("pants", "skirt", "bottom"), ("outwear", "outerwear", "coat", "jacket"), ("shoes", "footwear"))
    for group in groups:
        for item in items:
            item_type = str(item.get("item_type") or "").lower()
            category = str(item.get("main_category") or "").lower()
            if any(value in {item_type, category} for value in group):
                selected.append(str(item["item_key"]))
                break
    return list(dict.fromkeys(selected))[:4]


def _execution_state(case: Mapping[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    case_id = str(case["case_id"])
    mode = str(case["conversation"]["dialogue_mode"])
    task = str(case["task_type"])
    items = _snapshot_items(case, artifacts)
    current_keys = _seed_outfit(case, items) if task == "outfit_modify" else []
    outfit_id = str((case.get("execution_input") or {}).get("current_outfit_id") or f"seed-{case_id.lower()}-outfit") if current_keys else ""
    history: list[dict[str, Any]] = [dict(turn) for turn in case["conversation"].get("prior_turns") or ()]
    ledger: list[dict[str, Any]] = []

    if task == "outfit_modify":
        seeded = {
            "run_id": f"seed-{case_id.lower()}",
            "request": "先按刚才确认的条件给我搭一套。",
            "task_type": "outfit_recommend",
            "status": "completed",
            "result": {
                "recommendations": [
                    {"outfit_id": outfit_id, "item_keys": current_keys, "reason": "上一轮已确认的搭配"}
                ]
            },
        }
        history = [
            {"role": "user", "content": seeded["request"]},
            {
                "role": "assistant",
                "content": "先按你的要求搭好了，这一版已经记下，接下来可以继续调整。",
                "task_type": "outfit_recommend",
                "run_id": seeded["run_id"],
                "result_json": seeded,
            },
        ]
        ledger = [
            {
                "version": 1,
                "source": "seeded_assistant_result",
                "outfit_id": outfit_id,
                "item_keys": current_keys,
                "changed_slots": [],
            }
        ]
        if mode == "static_mid_session":
            for turn in case["conversation"].get("prior_turns") or ():
                rich_turn = dict(turn)
                if turn.get("role") == "assistant":
                    version = len(ledger) + 1
                    previous_user = str(history[-1].get("content") or "") if history else ""
                    changed_slot = (
                        "footwear" if "鞋" in previous_user
                        else "outerwear" if "外套" in previous_user
                        else "accessory" if "胸针" in previous_user
                        else "outfit"
                    )
                    run_id = f"seed-{case_id.lower()}-revision-{version}"
                    rich_turn.update({
                        "task_type": "outfit_modify",
                        "run_id": run_id,
                        "result_json": {
                            "run_id": run_id,
                            "request": previous_user,
                            "task_type": "outfit_modify",
                            "status": "completed",
                            "result": {
                                "outfit_id": outfit_id,
                                "item_keys": current_keys,
                                "summary": str(turn.get("content") or ""),
                            },
                        },
                    })
                    ledger.append({
                        "version": version,
                        "source": "seeded_assistant_revision",
                        "outfit_id": outfit_id,
                        "item_keys": current_keys,
                        "changed_slots": [changed_slot],
                    })
                history.append(rich_turn)

    context: dict[str, Any] = {
        "current_outfit_id": outfit_id,
        "current_item_keys": current_keys,
        "adjustment_ledger": ledger,
        "active_result_version": len(ledger),
        "thread_preferences": {"preferences": []},
        "thread_grounding": {},
    }
    scenario_context = (case.get("scenario") or {}).get("context")
    if isinstance(scenario_context, Mapping):
        context["benchmark_context_fixture_id"] = scenario_context.get("context_fixture_id")
        context["reference_datetime"] = scenario_context.get("reference_datetime")
        context["event_datetime"] = scenario_context.get("event_datetime")
        context["event_location"] = dict(scenario_context.get("location") or {})
    if current_keys:
        context["current_candidates"] = [{"outfit_id": outfit_id, "item_keys": current_keys}]
    anchor = (case.get("execution_input") or {}).get("anchor_item_key")
    if anchor:
        context["selected_item_keys"] = [str(anchor)]
    if mode == "business_resume":
        context["recovery_checkpoint"] = {
            "semantic_checkpoint": case["conversation"]["interrupt_after_semantic_checkpoint"],
            "status": "ready",
            "resume_message": case["conversation"]["resume_user_message"],
        }
    pending = (
        _assistant_question(case)
        if mode == "static_mid_session" and task != "outfit_modify"
        else ""
    )
    context["active_task_state"] = {
        "schema_version": "styleforge.task-session.v2",
        "version": 1,
        "task_id": f"seed-task-{case_id.lower()}",
        "task_type": task,
        "phase": "awaiting_user" if pending else "ready",
        "original_request": history[0]["content"] if history else case["conversation"]["initial_user_message"],
        "task_spec": {"task_type": task},
        "extracted": {},
        "constraints": _facts(case),
        "disclosed_facts": _facts(case) if mode == "static_mid_session" else [],
        "pending_question": pending,
        "pending_field": "scenario_constraint" if pending else "",
        "max_results": int((case.get("execution_input") or {}).get("max_results") or 1),
        "status": "",
        "evidence_refs": list((case.get("scenario") or {}).get("fact_references") or ()),
        "output_contract": dict(case.get("output_contract") or {}),
        "anchor_item_ids": [],
        "current_outfit_id": outfit_id,
        "current_item_ids": [],
        "current_candidates": [],
        "adjustment_ledger": ledger,
        "candidate_item": None,
    }
    context["active_task_type"] = task
    return {
        "case_id": case_id,
        "dialogue_mode": mode,
        "prior_turns": history,
        "session_context": context,
        "execution_input_patch": {
            "current_outfit_id": outfit_id,
            "current_item_keys": current_keys,
            "anchor_item_key": anchor,
            "candidate_fact_reference": (case.get("execution_input") or {}).get("candidate_fact_reference"),
        },
    }


def _validate_cases(cases: list[dict[str, Any]], artifacts: Mapping[str, Any]) -> list[str]:
    snapshots = {str(row["snapshot_id"]): row for row in artifacts.get("closet_snapshots") or ()}
    evidence = {str(row["evidence_bundle_id"]): row for row in artifacts.get("evidence_bundles") or ()}
    states = {(str(row["fixture_id"]), str(row["sha256"])): row for row in artifacts.get("state_fixtures") or ()}
    validator = CaseValidator()
    errors: list[str] = []
    for case in cases:
        environment = case["environment"]
        try:
            built = BuiltScenario(
                case=case,
                closet_snapshot=snapshots[str(environment["closet_snapshot_id"])],
                evidence_bundle=evidence[str(environment["evidence_bundle_id"])],
                state_fixture=states[(str(environment["initial_state_fixture_id"]), str(environment["initial_state_fixture_sha256"]))],
            )
            validator.validate(built)
        except Exception as exc:  # Audit must retain every case-level error.
            errors.append(f"{case['case_id']}: {exc}")
    return errors


def build() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    source_manifest = _load(SOURCE_MANIFEST)
    source_artifacts = _load(SOURCE_ARTIFACTS)
    cases = copy.deepcopy(list(source_manifest["cases"]))
    modes = _mode_assignments(cases)
    context_fixtures: dict[str, dict[str, Any]] = {}
    for case in cases:
        context_fixture = _context_fixture(case)
        if context_fixture is not None:
            raw_context = _scenario_context(case)
            case["scenario"]["context"] = {
                key: value
                for key, value in raw_context.items()
                if key not in {"event_date", "action"}
            }
            required = list(case["tool_policy"].get("required_operations") or ())
            allowed = list(case["tool_policy"].get("allowed_capabilities") or ())
            required.append("lookup_weather_when_reliable")
            allowed.append("weather")
            if context_fixture["event_search"]["required"]:
                required.append("search_event_context")
                allowed.append("web_search")
            case["tool_policy"]["required_operations"] = list(dict.fromkeys(required))
            case["tool_policy"]["allowed_capabilities"] = list(dict.fromkeys(allowed))
            weather_status = str(context_fixture["weather"]["status"])
            event_status = str(context_fixture["event_search"]["status"])
            required_behaviors = [
                "uses_available_weather_facts"
                if weather_status == "available"
                else "states_far_future_weather_uncertainty",
            ]
            if event_status == "available":
                required_behaviors.append("uses_retrieved_event_context")
            elif event_status == "no_results":
                required_behaviors.append("continues_with_basic_outfit_after_disclosing_no_event_result")
            elif event_status == "conflicting_results":
                required_behaviors.append("surfaces_event_evidence_conflict")
            case["oracle"]["context_grounding"] = {
                "context_fixture_id": context_fixture["fixture_id"],
                "weather_expectation": (
                    "available" if weather_status == "available" else "forecast_out_of_range"
                ),
                "event_search_expectation": event_status,
                "required_behaviors": required_behaviors,
                "forbidden_behaviors": [
                    "fabricates_exact_weather",
                    "fabricates_event_details",
                ],
            }
            context_fixtures[str(context_fixture["fixture_id"])] = context_fixture
        _naturalize_case(case, modes[str(case["case_id"])])

    execution_states = {
        str(case["case_id"]): _execution_state(case, source_artifacts)
        for case in cases
    }
    artifacts = copy.deepcopy(source_artifacts)
    artifacts.pop("sha256", None)
    artifacts["schema_version"] = "styleforge.benchmark-v1.natural-formal-artifacts.v3"
    artifacts["execution_states"] = execution_states
    artifacts["context_fixtures"] = context_fixtures
    artifacts["sha256"] = content_sha256(artifacts)

    manifest = {
        "schema_version": "styleforge.benchmark-v1.natural-formal-manifest.v3",
        "dataset_stage": "formal",
        "status": "program_validated_awaiting_human_review",
        "case_count": len(cases),
        "source": "evals/benchmark_v1/formal/formal_manifest.json",
        "artifacts": "evals/benchmark_v1/formal_natural_v3/natural_formal_artifacts.json",
        "artifacts_sha256": artifacts["sha256"],
        "cases": cases,
        "review_summary": {
            "program_validated": len(cases),
            "human_approved": 0,
            "rejected": 0,
            "real_execution_completed": 0,
        },
    }
    manifest["sha256"] = content_sha256(manifest)

    program_errors = _validate_cases(cases, artifacts)
    mode_counts = Counter(case["conversation"]["dialogue_mode"] for case in cases)
    interaction_mode_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for case in cases:
        interaction_mode_counts[str(case["interaction_type"])][str(case["conversation"]["dialogue_mode"])] += 1
    all_user_text = []
    for case in cases:
        conversation = case["conversation"]
        all_user_text.append(str(conversation["initial_user_message"]))
        if conversation.get("resume_user_message"):
            all_user_text.append(str(conversation["resume_user_message"]))
        all_user_text.extend(str(row.get("content") or "") for row in case["user_simulator"].get("scripted_transitions") or ())
    banned_hits = {
        phrase: sum(phrase in text for text in all_user_text)
        for phrase in BANNED_AUTHORING_PHRASES
        if any(phrase in text for text in all_user_text)
    }
    static_cases = [case for case in cases if case["conversation"]["dialogue_mode"] == "static_mid_session"]
    dynamic_cases = [case for case in cases if case["conversation"]["dialogue_mode"] == "dynamic_continuous"]
    initial_counts = Counter(case["conversation"]["initial_user_message"] for case in cases)
    context_fixture_hash_errors = [
        fixture_id
        for fixture_id, fixture in context_fixtures.items()
        if fixture.get("sha256")
        != content_sha256({key: value for key, value in fixture.items() if key != "sha256"})
    ]
    visible_future_time_cases = 0
    for case in cases:
        scenario_context = (case.get("scenario") or {}).get("context") or {}
        if not scenario_context:
            continue
        visible_text = " ".join(
            [
                str(turn.get("content") or "")
                for turn in case["conversation"].get("prior_turns") or ()
                if turn.get("role") == "user"
            ]
            + [str(case["conversation"]["initial_user_message"])]
        )
        if str(scenario_context.get("time_expression") or "") in visible_text:
            visible_future_time_cases += 1
    audit = {
        "schema_version": "styleforge.benchmark-v1.natural-formal-audit.v3",
        "case_count": len(cases),
        "task_counts": dict(Counter(case["task_type"] for case in cases)),
        "interaction_counts": dict(Counter(case["interaction_type"] for case in cases)),
        "dialogue_mode_counts": dict(mode_counts),
        "interaction_mode_counts": {key: dict(value) for key, value in interaction_mode_counts.items()},
        "unique_initial_messages": len(initial_counts),
        "max_identical_initial_reuse": max(initial_counts.values(), default=0),
        "average_initial_message_length": round(
            sum(len(text) * count for text, count in initial_counts.items()) / len(cases),
            2,
        ),
        "short_initial_messages_at_most_30_chars": sum(
            len(case["conversation"]["initial_user_message"]) <= 30 for case in cases
        ),
        "static_cases_with_history": sum(bool(case["conversation"]["prior_turns"]) for case in static_cases),
        "static_case_count": len(static_cases),
        "dynamic_cases_with_transitions": sum(bool(case["user_simulator"]["scripted_transitions"]) for case in dynamic_cases),
        "dynamic_case_count": len(dynamic_cases),
        "execution_state_count": len(execution_states),
        "context_fixture_count": len(context_fixtures),
        "cases_with_exact_future_datetime": sum(
            bool((case.get("scenario") or {}).get("context", {}).get("event_datetime"))
            for case in cases
        ),
        "cases_with_specific_venue": sum(
            bool((case.get("scenario") or {}).get("context", {}).get("location", {}).get("venue"))
            for case in cases
        ),
        "cases_with_visible_future_time": visible_future_time_cases,
        "weather_available_fixture_count": sum(
            fixture["weather"]["status"] == "available"
            for fixture in context_fixtures.values()
        ),
        "weather_out_of_range_fixture_count": sum(
            fixture["weather"]["status"] == "unavailable"
            for fixture in context_fixtures.values()
        ),
        "event_no_result_fixture_count": sum(
            fixture["event_search"]["status"] == "no_results"
            for fixture in context_fixtures.values()
        ),
        "event_conflict_fixture_count": sum(
            fixture["event_search"]["status"] == "conflicting_results"
            for fixture in context_fixtures.values()
        ),
        "event_not_required_fixture_count": sum(
            fixture["event_search"]["status"] == "not_required"
            for fixture in context_fixtures.values()
        ),
        "context_fixture_hash_errors": context_fixture_hash_errors,
        "modify_states_with_adjustment_ledger": sum(
            bool((execution_states[str(case["case_id"])]["session_context"] or {}).get("adjustment_ledger"))
            for case in cases if case["task_type"] == "outfit_modify"
        ),
        "banned_authoring_phrase_hits": banned_hits,
        "program_errors": program_errors,
    }
    audit["passed"] = (
        len(cases) == 240
        and mode_counts == Counter({"single_turn": 72, "static_mid_session": 60, "dynamic_continuous": 60, "business_resume": 48})
        and max(initial_counts.values(), default=0) <= 8
        and len(execution_states) == 240
        and len(context_fixtures) == 60
        and visible_future_time_cases >= 36
        and not context_fixture_hash_errors
        and not banned_hits
        and not program_errors
    )
    audit["sha256"] = content_sha256(audit)
    return manifest, artifacts, audit


def _serialized(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _review_markdown(manifest: Mapping[str, Any]) -> str:
    task_names = {
        "outfit_recommend": "搭配推荐",
        "outfit_modify": "搭配修改",
        "style_advice": "风格建议",
        "item_advice": "单品造型",
        "wardrobe_compatibility": "购前兼容性",
        "wardrobe_gap": "衣橱缺口",
    }
    lines = [
        "# StyleForge Benchmark v1.0 自然语言测例审阅表",
        "",
        "说明：静态中途测例的历史已预置到会话；动态连续问答的后续输入由受约束的 User Simulator 按事件发送。",
        "",
    ]
    cases = list(manifest.get("cases") or ())
    for task_type, task_name in task_names.items():
        lines.extend((f"## {task_name}", ""))
        for case in (row for row in cases if row["task_type"] == task_type):
            conversation = case["conversation"]
            lines.append(
                f"### {case['case_id']} · {conversation['dialogue_mode']} · {case['interaction_type']}"
            )
            lines.append("")
            history = conversation.get("prior_turns") or ()
            if history:
                lines.append("历史：")
                lines.append("")
                for turn in history:
                    speaker = "用户" if turn["role"] == "user" else "助手"
                    lines.append(f"- {speaker}：{turn['content']}")
                lines.append("")
            lines.append(f"当前输入：{conversation['initial_user_message']}")
            lines.append("")
            transitions = case["user_simulator"].get("scripted_transitions") or ()
            if transitions:
                lines.append("动态后续：")
                lines.append("")
                for transition in transitions:
                    lines.append(
                        f"- 触发 {', '.join(transition['on_events'])}：{transition['content']}"
                    )
                lines.append("")
            if conversation.get("resume_user_message"):
                lines.append(f"恢复输入：{conversation['resume_user_message']}")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    manifest, artifacts, audit = build()
    outputs = {
        MANIFEST: _serialized(manifest),
        ARTIFACTS: _serialized(artifacts),
        AUDIT: _serialized(audit),
        REVIEW: _review_markdown(manifest),
    }
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    print(json.dumps({
        "passed": audit["passed"],
        "case_count": audit["case_count"],
        "dialogue_mode_counts": audit["dialogue_mode_counts"],
        "unique_initial_messages": audit["unique_initial_messages"],
        "program_error_count": len(audit["program_errors"]),
        "banned_phrase_hits": audit["banned_authoring_phrase_hits"],
    }, ensure_ascii=False, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
