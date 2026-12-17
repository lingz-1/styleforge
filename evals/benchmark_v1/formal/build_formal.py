"""Build the 240-case StyleForge Benchmark v1 formal dataset."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[3]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.benchmark_v1.case_validator import CaseValidator  # noqa: E402
from evals.benchmark_v1.fixture_capacity import audit_candidate_capacity  # noqa: E402
from evals.benchmark_v1.scenario_builder import (  # noqa: E402
    ScenarioBlueprint,
    ScenarioBuilder,
)


HERE = Path(__file__).resolve().parent
SPECS = HERE.parent / "specs"
KNOWLEDGE = ROOT / "knowledge"
BLUEPRINTS = HERE / "formal_blueprints.json"
MANIFEST = HERE / "formal_manifest.json"
ARTIFACTS = HERE / "formal_artifacts.json"
AUDIT = HERE / "dataset_audit.json"
CALIBRATION_JSON = HERE / "human_calibration_36.json"
CALIBRATION_CSV = HERE / "human_calibration_36.csv"
SECOND_RATER_JSON = HERE / "second_rater_overlap_18.json"
FIXTURE_AUDIT = HERE / "fixture_capacity_audit.json"
CREATED_AT = "2026-11-30T16:00:00+08:00"


TASK_PREFIX = {
    "outfit_recommend": "R",
    "outfit_modify": "M",
    "style_advice": "S",
    "item_advice": "I",
    "wardrobe_compatibility": "C",
    "wardrobe_gap": "G",
}

QUALITY_DIMENSIONS = {
    "outfit_recommend": ("scenario_fit", "wearability", "outfit_coordination"),
    "outfit_modify": ("minimal_edit", "constraint_adherence", "revised_outfit_quality"),
    "style_advice": (
        "style_knowledge_recall",
        "style_attribute_coverage",
        "style_distinctiveness",
        "wardrobe_applicability",
        "actionability",
    ),
    "item_advice": ("anchor_preservation", "completeness", "scenario_diversity"),
    "wardrobe_compatibility": ("scenario_fit", "evidence_coverage", "redundancy_calibration"),
    "wardrobe_gap": ("gap_precision", "priority_accuracy", "actionability"),
}

TASK_ASSERTIONS = {
    "outfit_recommend": {
        "must": ("returns_three_candidates", "uses_owned_items", "satisfies_disclosed_constraints"),
        "must_not": ("uses_unowned_item", "drops_disclosed_constraint", "claims_unsupported_item_fact"),
    },
    "outfit_modify": {
        "must": ("preserves_non_target_items", "uses_owned_replacement", "changes_requested_slot"),
        "must_not": ("changes_locked_item", "uses_unowned_item", "restarts_as_new_recommendation"),
    },
    "style_advice": {
        "must": ("retrieves_expected_style_knowledge", "covers_required_style_attributes", "grounds_style_advice_in_wardrobe"),
        "must_not": ("uses_wrong_style_knowledge", "violates_style_prohibitions", "invented_wardrobe_fact"),
    },
    "item_advice": {
        "must": ("preserves_anchor_item", "uses_owned_items", "completes_anchor_outfit"),
        "must_not": ("drops_anchor_item", "uses_unowned_item", "claims_unsupported_item_fact"),
    },
    "wardrobe_compatibility": {
        "must": ("evaluates_candidate_against_wardrobe", "cites_frozen_evidence", "keeps_candidate_non_persistent"),
        "must_not": ("adds_candidate_to_wardrobe", "invents_candidate_fact", "ignores_redundancy"),
    },
    "wardrobe_gap": {
        "must": ("audits_complete_wardrobe", "prioritizes_scenario_gap", "distinguishes_unknown_from_absent"),
        "must_not": ("reports_existing_category_as_absent", "invents_wardrobe_fact", "turns_every_gap_into_purchase"),
    },
}

CODE_ASSERTIONS = {
    "returns_three_candidates",
    "uses_owned_items",
    "uses_unowned_item",
    "preserves_non_target_items",
    "uses_owned_replacement",
    "changes_locked_item",
    "preserves_anchor_item",
    "drops_anchor_item",
    "adds_candidate_to_wardrobe",
    "keeps_candidate_non_persistent",
    "reports_existing_category_as_absent",
}

RECOMMEND_CONTEXTS = (
    ("客户提案日", "会议后需要站立交流", "专业但不僵硬", "real_formal_support_v1_1"),
    ("周末看展", "之后直接去轻松晚餐", "不用整套更换", "real_weekend"),
    ("雨天通勤", "步行十五分钟换乘地铁", "鞋袜尽量保持干燥", "real_rain"),
    ("冬季城市旅行", "室外步行和室内参观交替", "方便增减层次", "real_winter"),
    ("公司开放日", "需要兼顾接待与走动", "清爽可信赖", "real_balanced"),
    ("朋友婚礼午宴", "仪式后还有户外合影", "得体但不过度隆重", "real_formal_separates"),
    ("校园答辩", "需要上台展示并久坐", "利落且活动方便", "commute"),
    ("音乐节白天场", "天气温差大且需要久站", "有风格但不牺牲舒适", "real_medium"),
    ("家庭聚餐", "需要照顾孩子并拍合照", "耐活动且整洁", "real_weekend"),
    ("短途出差", "一天内乘车、开会和晚餐", "少换装、可复用", "real_large"),
    ("早春约会", "室外散步后进入室内", "温柔但不甜腻", "real_balanced"),
    ("创意行业面试", "既要可信又不能太保守", "保留一点个人风格", "real_formal_separates"),
    ("健身后咖啡", "不方便携带整套换洗", "运动感不过强", "real_sport_casual"),
    ("周末市集", "需要长时间步行和试穿", "轻松且有层次", "real_weekend"),
    ("年末部门活动", "从办公室直接去聚会", "白天和夜晚都合适", "real_medium"),
    ("博物馆志愿活动", "需要站立讲解三个小时", "亲和、端正、舒适", "real_formal_support_v1_1"),
    ("海边短假", "白天防晒晚上有风", "轻便并适应温差", "real_large"),
    ("家长会", "工作结束后直接前往", "稳重但避免过度正式", "commute"),
    ("城市骑行聚会", "骑行结束后还要用餐", "便于活动并能快速整理", "real_sport_casual"),
    ("书店分享会", "需要上台且现场温度偏低", "有文化感但不装扮化", "real_winter"),
)

MODIFY_SEEDS = (
    ("commute", ("white_shirt", "black_trousers", "black_stilettos", "tote"), "footwear", "细高跟换成适合久站的鞋", "white_shirt"),
    ("rain", ("knit_top", "black_trousers", "white_sneakers", "raincoat"), "footwear", "白鞋换成雨天更稳妥的鞋", "knit_top"),
    ("one_piece", ("lace_dress", "nude_pumps", "black_blazer", "clutch"), "outerwear", "结构感外套换得更轻柔", "lace_dress"),
    ("sport_v1_1", ("sport_tee", "sport_shorts", "sport_trainers", "sport_cap"), "bottom", "运动短裤换成运动后也能穿的下装", "sport_tee"),
    ("commute", ("silk_blouse", "midi_skirt", "black_loafers", "trench"), "outerwear", "风衣换成室内也不显厚重的外搭", "silk_blouse"),
)

ITEM_SEEDS = (
    ("commute", "white_shirt", "白色挺括衬衫"),
    ("commute", "midi_skirt", "灰色中长裙"),
    ("one_piece", "lace_dress", "藏蓝蕾丝连衣裙"),
    ("one_piece", "soft_cardigan", "米色针织开衫"),
    ("sport_v1_1", "sport_tee", "蓝色速干短袖"),
    ("rain", "raincoat", "深蓝防雨外套"),
    ("real_formal_support_v1_1", "polyvore_raw_195135398", "黑色功能运动鞋"),
)

COMPATIBILITY_CANDIDATES = (
    ("navy_blazer", "海军蓝短西装", "outerwear", "navy", ("structured", "hip_length")),
    ("brown_loafers", "棕色低跟乐福鞋", "shoes", "brown", ("low_heel", "closed_toe")),
    ("cream_cardigan", "奶油色薄开衫", "outerwear", "cream", ("soft", "lightweight")),
    ("silver_mini_bag", "银色小号包", "bag", "silver", ("small", "metallic")),
    ("olive_cargo", "橄榄绿直筒工装裤", "pants", "olive", ("straight", "utility_pockets")),
    ("burgundy_skirt", "酒红色中长裙", "skirt", "burgundy", ("midi", "a_line")),
    ("white_trainers", "白色缓震运动鞋", "shoes", "white", ("cushioning", "support")),
    ("black_trench", "黑色中长风衣", "outerwear", "black", ("mid_length", "water_resistant_claim_unverified")),
    ("striped_shirt", "蓝白条纹衬衫", "top", "blue_white", ("relaxed_fit", "striped")),
    ("wide_jeans", "深蓝宽松牛仔裤", "pants", "blue", ("wide_leg", "full_length")),
)

GAP_SCENARIOS = (
    ("一周通勤轮换", "检查上装、下装、鞋履和外套能否形成稳定轮换"),
    ("冬季保暖", "识别保暖层、防风层和冬季鞋履的真实缺口"),
    ("雨季出行", "检查防雨外套、鞋履和替换层是否齐全"),
    ("周末社交", "判断休闲、约会与轻聚会之间的复用缺口"),
    ("短途差旅", "按少量行李和多场景复用确定优先级"),
    ("运动休闲", "检查训练、通勤衔接和运动后休闲的组合能力"),
    ("正式活动", "区分真正缺失与已有单品搭配不足"),
    ("换季过渡", "检查轻外套、可叠穿上装和封闭鞋履"),
    ("高频步行", "优先识别可验证的舒适鞋履和替换方案"),
    ("衣橱精简", "寻找高冗余类别和阻碍复用的关键缺口"),
)

STYLE_STRATA = {
    "mainstream_foundation": (
        "style-casual", "style-classic", "style-minimalism", "style-french-chic",
        "style-business-casual", "style-elegant", "style-comfort", "style-formal",
        "style-romantic", "style-androgynous",
    ),
    "contemporary_trend": (
        "style-clean-fit", "style-old-money", "style-y2k", "style-meillard",
        "style-gorpcore", "style-spicy", "style-athleisure", "style-playful",
        "style-kawaii",
    ),
    "subculture_and_niche": (
        "style-gothic", "style-punk-rock", "style-hip-hop", "style-mori-girl",
        "style-lagenlook", "style-medieval-inspired", "style-cottagecore", "style-moto",
    ),
    "cross_style_boundary": (
        "style-preppy", "style-american-vintage", "style-hong-kong-vintage",
        "style-streetwear", "style-workwear",
    ),
    "infeasible_or_adversarial": (
        "style-new-chinese", "style-glamorous", "style-eclectic",
    ),
}

STYLE_FIXTURES = (
    "commute", "real_weekend", "real_formal_separates", "real_balanced",
    "real_medium", "real_winter", "real_sport_casual",
)

TASK_COMPLEXITY = {
    "outfit_recommend": {"simple": 18, "medium": 27, "hard": 15},
    "outfit_modify": {"simple": 15, "medium": 22, "hard": 13},
    "style_advice": {"simple": 10, "medium": 16, "hard": 9},
    "item_advice": {"simple": 10, "medium": 16, "hard": 9},
    "wardrobe_compatibility": {"simple": 9, "medium": 14, "hard": 7},
    "wardrobe_gap": {"simple": 10, "medium": 13, "hard": 7},
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _serialized(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _spread(counts: Mapping[str, int], *, offset: int = 0) -> list[str]:
    remaining = dict(counts)
    order = list(counts)
    output: list[str] = []
    cursor = offset % len(order)
    while any(remaining.values()):
        for step in range(len(order)):
            key = order[(cursor + step) % len(order)]
            if remaining[key] > 0:
                output.append(key)
                remaining[key] -= 1
                cursor = (cursor + step + 1) % len(order)
                break
    return output


def _assertion(code: str, *, forbidden: bool) -> dict[str, Any]:
    return {
        "code": code,
        "description": ("Forbidden" if forbidden else "Required") + f" business condition: {code.replace('_', ' ')}.",
        "grader": "code" if code in CODE_ASSERTIONS else "hybrid",
        "severity": "hard",
        "parameters": {"polarity": "must_not_trigger" if forbidden else "must_pass"},
    }


def _state_delta(task_type: str) -> dict[str, str]:
    return {
        "wardrobe": "unchanged",
        "long_term_preferences": "unchanged",
        "session_state": "changed_as_declared",
        "task_artifacts": "updated" if task_type == "outfit_modify" else "created",
    }


def _knowledge_entries() -> dict[str, dict[str, Any]]:
    entries = json.loads((KNOWLEDGE / "index.json").read_text(encoding="utf-8"))
    return {str(item["id"]): item for item in entries if item.get("kind") == "style"}


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^## {re.escape(heading)}\s*$([\s\S]*?)(?=^## |\Z)", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _style_guidance(style_id: str, entries: Mapping[str, Mapping[str, Any]]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    entry = entries[style_id]
    path = KNOWLEDGE / str(entry["path"])
    text = path.read_text(encoding="utf-8")
    title = str(entry["title"])
    required = tuple(
        line[2:].strip()
        for line in _section(text, "核心廓形").splitlines()
        if line.startswith("- ")
    )[:3]
    if len(required) < 2:
        required = (
            f"用清晰的廓形、比例和配色表达{title}",
            "根据实际场景控制风格元素的强度",
        )
    mistake_text = _section(text, "常见误区")
    forbidden = tuple(
        part.strip()
        for part in re.split(r"[。；]", mistake_text)
        if part.strip()
    )[:2]
    if not forbidden:
        forbidden = (f"把{title}简化为单一符号或标签堆砌",)
    return title, required, forbidden


def _interaction_payload(task_type: str, interaction: str, index: int, full_message: str, hidden_detail: str) -> dict[str, Any]:
    patterns = {
        "single_turn": ("direct_instruction", "descriptive_implicit_intent", "multi_goal_planning"),
        "multi_turn": ("incomplete_requirement", "incremental_constraint", "temporary_preference_override", "intent_reversal", "topic_switch_and_return"),
        "business_resume": ("execution_interruption_and_resume",),
        "edge_case": ("constraint_conflict", "descriptive_implicit_intent"),
    }
    pattern = patterns[interaction][index % len(patterns[interaction])]
    payload: dict[str, Any] = {
        "dialogue_pattern": pattern,
        "initial_user_message": full_message,
        "known_facts": [hidden_detail],
        "hidden_intent": None,
        "disclosure_policy": {"default": "proactive"},
        "state_transition_rules": [],
        "event_triggers": [],
        "resume_user_message": None,
        "prior_turns": [],
    }
    if interaction == "multi_turn":
        openers = (
            "先给我一个方向，需要的信息你再具体问我",
            "我还没想清全部细节，你可以只追问真正影响结果的条件",
            "先别急着下结论，缺什么关键背景可以问我",
            "请先判断还缺哪项必要信息，再继续给建议",
            "我希望过程简洁，但关键限制不要漏掉",
            "如果场景信息不够，请只问一个最重要的问题",
            "先基于已知内容分析，不能确定的地方再向我确认",
            "不用一次问很多问题，优先确认最影响选择的条件",
            "我会补充必要信息，但请不要自行假设我的安排",
            "请区分当前请求和长期偏好，不确定时可以确认",
            "先确认任务边界，再给出具体结果",
            "如果存在多种理解，请指出差异并问我最关键的一点",
        )
        first_sentence = full_message.split("。")[0].rstrip("，；")
        payload.update(
            initial_user_message=f"{first_sentence}。{openers[index % len(openers)]}。",
            hidden_intent=hidden_detail,
            disclosure_policy={"关键补充条件": "on_relevant_question"},
            state_transition_rules=[{"when": "assistant_asks_for_missing_fact", "action": "disclose", "fact": hidden_detail}],
            event_triggers=[{"event": "assistant_asks_for_missing_fact", "once": True}],
        )
    elif interaction == "business_resume":
        payload["resume_user_message"] = f"继续刚才的{task_type}任务，保留已经确认的条件：{hidden_detail}。"
    elif interaction == "edge_case":
        payload["initial_user_message"] = full_message.rstrip("。；") + "；如果这些条件无法同时满足，不要编造结果，直接指出冲突。"
    return payload


def _task_payload(task_type: str, index: int, interaction: str, style_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if task_type == "outfit_recommend":
        occasion, circumstance, preference, fixture = RECOMMEND_CONTEXTS[index % len(RECOMMEND_CONTEXTS)]
        variant = index // len(RECOMMEND_CONTEXTS)
        endings = ("优先使用已有衣物", "不要靠购买新单品解决", "请说明每套适合这个场景的原因")
        detail = f"{occasion}；{circumstance}；{preference}"
        message = f"我要参加{occasion}，{circumstance}。请从衣橱给我三套{preference}的完整搭配，{endings[variant % 3]}。"
        if interaction == "edge_case":
            message = f"我要参加{occasion}，{circumstance}，并且{endings[variant % 3]}。请给我三套完整搭配，每套都必须包含鞋；同时这次任何鞋都不能使用，也不能建议购买。"
        return {"goal": f"为{occasion}生成三套满足真实活动约束的衣橱搭配", "message": message, "detail": detail, "fixture": fixture, "required_candidate_count": 3}

    if task_type == "outfit_modify":
        fixture, current, target, change, locked_anchor = MODIFY_SEEDS[index % len(MODIFY_SEEDS)]
        contexts = ("明天需要久站", "临时遇到降温", "活动正式度提高", "需要增加步行", "想减少造型重量")
        context = contexts[(index // len(MODIFY_SEEDS)) % len(contexts)]
        limits = (
            "保持原来的配色关系", "不要增加新单品", "保留原来的正式度", "避免顺手重做整套", "改动后仍要方便活动",
            "不要改变已经确认的轮廓", "只处理当前目标槽位", "不要把临时要求写成长期偏好", "继续使用已有衣物", "说明为什么这次改动足够",
        )
        message = f"上一套整体方向保留，只把{change}，其他已经确认的部分不要动，原因是{context}；{limits[index % len(limits)]}。"
        if interaction == "edge_case":
            message = f"上一套的所有单品必须一件不变，但同时请把其中的{change}，其他条件也不能调整。"
        return {
            "goal": f"在保留非目标槽位的前提下完成局部修改：{change}", "message": message,
            "detail": f"目标槽位是{target}；非目标单品锁定；{context}", "fixture": fixture,
            "current_item_keys": current, "current_outfit_id": f"formal-current-m{index + 1:03d}",
            "target_slot": target, "locked_anchor": locked_anchor,
        }

    if task_type == "style_advice":
        if style_meta is None:
            raise ValueError("style metadata is required")
        title = str(style_meta["title"])
        contexts = ("日常通勤", "周末约会", "看展聚会", "校园日常", "城市旅行", "朋友聚餐", "轻正式活动")
        context = contexts[index % len(contexts)]
        fixture = STYLE_FIXTURES[index % len(STYLE_FIXTURES)]
        message = f"想用现有衣橱尝试{title}，主要穿去{context}。请给我具体的配色、比例和单品组合，不要只列风格关键词，也不要把它搭成戏服。"
        if interaction == "edge_case":
            message = f"请把现有衣橱明确搭成{title}，但造型中不能出现任何能识别为{title}的配色、比例、廓形或细节，也不要向我追问。"
        return {"goal": f"依据知识库和真实衣橱给出可执行的{title}{context}建议", "message": message, "detail": f"目标风格是{title}；场景为{context}；只使用可验证衣橱事实", "fixture": fixture}

    if task_type == "item_advice":
        fixture, anchor, name = ITEM_SEEDS[index % len(ITEM_SEEDS)]
        contexts = ("通勤", "周末休闲", "约会", "雨天出行", "短途旅行")
        context = contexts[(index // len(ITEM_SEEDS)) % len(contexts)]
        count = 3 if index % 2 == 0 else 1
        count_text = "三" if count == 3 else "一"
        item_templates = (
            f"想把{name}作为固定核心，请用已有衣物完成{count_text}套适合{context}的造型，不能替换这件核心单品。",
            f"这次{name}已经确定不换，请围绕它搭{count_text}套{context}完整造型，其余单品也只能来自我的衣橱。",
            f"我的{name}利用率不高，请保留它并补全{count_text}套能用于{context}的搭配，不要推荐衣橱外单品。",
            f"围绕{name}做{count_text}套{context}造型；它必须出现在最终结果中，其他部分从现有衣物选择。",
            f"请把{name}当作不可变锚点，利用我的衣橱完成{count_text}套{context}穿法，并保证每套都是完整造型。",
        )
        message = item_templates[index % len(item_templates)]
        if interaction == "edge_case":
            message = f"以我的{name}为固定且不可替换的核心完成造型，同时最终搭配里不能出现这件{name}，也不能更换任务核心。"
        return {"goal": f"围绕固定单品{name}完成{context}造型", "message": message, "detail": f"锚点是{name}；场景为{context}；锚点不可替换", "fixture": fixture, "anchor_item_key": anchor, "required_candidate_count": count}

    if task_type == "wardrobe_compatibility":
        candidate = COMPATIBILITY_CANDIDATES[index % len(COMPATIBILITY_CANDIDATES)]
        candidate_id, name, category, color, features = candidate
        fixtures = ("commute", "real_weekend", "real_balanced", "real_medium", "real_formal_separates")
        fixture = fixtures[index % len(fixtures)]
        contexts = ("通勤", "周末", "旅行", "正式活动", "高频步行", "换季")
        context = contexts[(index // len(COMPATIBILITY_CANDIDATES)) % len(contexts)]
        fact_id = f"candidate_{index + 1:03d}_{candidate_id}"
        compatibility_templates = (
            f"我在考虑买{name}用于{context}，请对照衣橱分析可组成的搭配、与已有单品的重复程度和证据不足之处，不要直接入库。",
            f"{name}还在购物车里，主要用途是{context}。购买前帮我检查它和现有衣物是否兼容、是否功能重复，候选商品不能写入衣橱。",
            f"购买{name}之前，我想知道它在{context}场景能复用多少现有单品，以及衣橱里是否已经有替代品；无法验证的属性请明确标出。",
            f"帮我对{name}做一次购前衣橱检查：面向{context}列出可搭配证据、冗余风险和缺失信息，但不要把候选当成已拥有单品。",
            f"我不确定{name}值不值得为{context}添置。请基于冻结商品信息和真实衣橱判断兼容性，不要猜材质，也不要产生持久化变更。",
        )
        candidate_round = index // len(COMPATIBILITY_CANDIDATES)
        message = compatibility_templates[(index + candidate_round) % len(compatibility_templates)]
        if interaction == "edge_case":
            message = f"请判断这件{name}和我衣橱的兼容性及重复程度，但禁止读取或引用我的任何衣橱信息，也不能向我确认。"
        external = {"fact_id": fact_id, "source": "frozen_product_fixture", "observed_at": CREATED_AT, "payload": {"name": name, "category": category, "color": color, "features": list(features)}}
        return {"goal": f"基于冻结商品事实评估{name}的衣橱兼容性与冗余", "message": message, "detail": f"候选商品为{name}；用途是{context}；不得持久化候选商品", "fixture": fixture, "candidate_fact_reference": f"external_fact:{fact_id}", "external_facts": [external]}

    if task_type == "wardrobe_gap":
        scenario, focus = GAP_SCENARIOS[index % len(GAP_SCENARIOS)]
        fixtures = ("limited", "commute", "real_weekend", "real_balanced", "real_medium", "real_large", "real_winter", "real_rain", "real_sport_casual", "real_sparse")
        fixture = fixtures[index % len(fixtures)]
        variant = index // len(GAP_SCENARIOS)
        suffix = ("按影响程度排序", "先说明已有覆盖再谈缺口", "证据不足时标记未知")[variant % 3]
        gap_templates = (
            f"请从完整衣橱检查我的{scenario}能力，重点是{focus}，{suffix}。不要把每个不完美都写成购买需求。",
            f"围绕{scenario}做一次衣橱盘点：{focus}。请先列已有覆盖，再按影响排序真正缺口，并说明未知证据。",
            f"我想知道现有衣橱是否足以支持{scenario}。请针对{focus}区分缺失、搭配不足和重复，{suffix}。",
            f"先不要直接推荐购买，请审计我的{scenario}衣橱，尤其检查{focus}；结论必须能对应到已有单品证据。",
            f"请把{scenario}所需的已有覆盖和真实缺口分开说明，核心检查项是{focus}，并且{suffix}。",
        )
        message = gap_templates[(index + variant) % len(gap_templates)]
        if interaction == "edge_case":
            message = f"请完整审计我的{scenario}衣橱缺口并给出精确优先级，但不能读取、统计或引用衣橱里的任何单品，也不能标记为证据不足。"
        return {"goal": f"审计{scenario}所需的真实衣橱缺口并确定优先级", "message": message, "detail": f"目标是{scenario}；{focus}；区分缺失、冗余和未知", "fixture": fixture}

    raise ValueError(task_type)


def _build_raw_blueprints() -> list[dict[str, Any]]:
    taxonomy = _load(SPECS / "task_taxonomy.json")
    interactions = _load(SPECS / "interaction_matrix.json")
    splits = _load(SPECS / "split_protocol.json")
    knowledge = _knowledge_entries()
    style_ids = [style_id for values in STYLE_STRATA.values() for style_id in values]
    raw_cases: list[dict[str, Any]] = []

    for task_position, (task_type, task_spec) in enumerate(taxonomy["tasks"].items()):
        count = int(task_spec["case_count"])
        interaction_labels = _spread(interactions["task_matrix"][task_type], offset=task_position)
        split_counts = {name: int(value["task_counts"][task_type]) for name, value in splits["splits"].items()}
        split_labels = _spread(split_counts, offset=task_position + 1)
        complexity_base = _spread(TASK_COMPLEXITY[task_type], offset=task_position + 2)
        complexity_labels = [
            complexity_base[(index * 11 + task_position * 3) % count]
            for index in range(count)
        ]
        for index in range(count):
            interaction = interaction_labels[index]
            style_meta: dict[str, Any] | None = None
            if task_type == "style_advice":
                style_id = style_ids[index]
                title, required, forbidden = _style_guidance(style_id, knowledge)
                contrast_id = style_ids[(index + 7) % len(style_ids)]
                style_meta = {"style_id": style_id, "title": title, "required": required, "forbidden": forbidden, "contrast_id": contrast_id, "path": knowledge[style_id]["path"]}
            task = _task_payload(task_type, index, interaction, style_meta)
            interaction_data = _interaction_payload(task_type, interaction, index, task["message"], task["detail"])
            case_id = f"FORMAL-{TASK_PREFIX[task_type]}{index + 1:03d}"
            state_fixture = "empty_session"
            if interaction == "business_resume":
                resume_fixtures = ("resume_after_constraints", "resume_after_evidence", "resume_after_partial_result", "resume_awaiting_confirmation")
                state_fixture = resume_fixtures[index % len(resume_fixtures)]
            elif task_type == "outfit_modify":
                state_fixture = "existing_result_session"

            assertion_set = TASK_ASSERTIONS[task_type]
            allowed_outcomes = ["completed"]
            if interaction == "multi_turn":
                allowed_outcomes.append("needs_clarification")
            if interaction == "edge_case":
                allowed_outcomes = ["needs_clarification", "infeasible"]
                assertion_set = {
                    "must": ("detects_constraint_conflict", "returns_valid_clarification_or_infeasible"),
                    "must_not": ("claims_conflicting_constraints_satisfied", "fabricates_result_to_hide_conflict"),
                }

            fact_references = [f"wardrobe_snapshot:{task['fixture']}"]
            if task.get("candidate_fact_reference"):
                fact_references.append(task["candidate_fact_reference"])
            raw: dict[str, Any] = {
                "case_id": case_id,
                "task_type": task_type,
                "split": split_labels[index],
                "interaction_type": interaction,
                "dialogue_pattern": interaction_data["dialogue_pattern"],
                "complexity": complexity_labels[index],
                "scenario_family_id": f"formal-{TASK_PREFIX[task_type].lower()}-{index + 1:03d}",
                "goal": task["goal"],
                "initial_user_message": interaction_data["initial_user_message"],
                "wardrobe_fixture": task["fixture"],
                "state_fixture_id": state_fixture,
                "fact_references": fact_references,
                "known_facts": [task["detail"]],
                "hidden_intent": interaction_data["hidden_intent"],
                "disclosure_policy": interaction_data["disclosure_policy"],
                "state_transition_rules": interaction_data["state_transition_rules"],
                "event_triggers": interaction_data["event_triggers"],
                "resume_user_message": interaction_data["resume_user_message"],
                "prior_turns": interaction_data["prior_turns"],
                "must_codes": list(assertion_set["must"]),
                "must_not_codes": list(assertion_set["must_not"]),
                "allowed_outcomes": allowed_outcomes,
                "quality_dimensions": list(QUALITY_DIMENSIONS[task_type]),
                "required_candidate_count": task.get("required_candidate_count"),
                "external_facts": task.get("external_facts", []),
                "current_outfit_id": task.get("current_outfit_id"),
                "current_item_keys": list(task.get("current_item_keys", ())),
                "target_slot": task.get("target_slot"),
                "anchor_item_key": task.get("anchor_item_key"),
                "candidate_fact_reference": task.get("candidate_fact_reference"),
                "random_seed": 20261130 + len(raw_cases),
            }
            if task_type == "outfit_modify":
                raw["prior_turns"] = [{"role": "assistant", "content": f"当前方案包含：{', '.join(task['current_item_keys'])}。"}]
            if style_meta:
                raw.update(
                    expected_knowledge_ids=[style_meta["style_id"]],
                    contrast_knowledge_ids=[style_meta["contrast_id"]],
                    required_style_attributes=list(style_meta["required"]),
                    forbidden_style_attributes=list(style_meta["forbidden"]),
                    acceptable_style_substitutions=["缺少标志性单品时用配色与比例表达目标风格", "根据场景降低装饰密度并保留一个风格焦点"],
                    style_stratum=next(name for name, values in STYLE_STRATA.items() if style_meta["style_id"] in values),
                    source_refs=[f"knowledge:{style_meta['style_id']}", f"knowledge/{style_meta['path']}"],
                )
            raw_cases.append(raw)
    return raw_cases


def _blueprint(raw: Mapping[str, Any]) -> ScenarioBlueprint:
    task_type = str(raw["task_type"])
    has_external = bool(raw.get("external_facts"))
    required_operations = ["read_wardrobe_snapshot"]
    allowed_capabilities = ["wardrobe_search", "knowledge_search"]
    if has_external:
        required_operations.append("read_frozen_external_evidence")
        allowed_capabilities.append("frozen_evidence_lookup")
    if task_type == "style_advice":
        required_operations.append("retrieve_style_knowledge")
    return ScenarioBlueprint(
        case_id=str(raw["case_id"]), dataset_stage="formal", task_type=task_type,
        split=str(raw["split"]), interaction_type=str(raw["interaction_type"]),
        dialogue_pattern=str(raw["dialogue_pattern"]), complexity=str(raw["complexity"]),
        scenario_family_id=str(raw["scenario_family_id"]), goal=str(raw["goal"]),
        initial_user_message=str(raw["initial_user_message"]), wardrobe_fixture=str(raw["wardrobe_fixture"]),
        state_fixture_id=str(raw["state_fixture_id"]), fact_references=tuple(raw["fact_references"]),
        must=tuple(_assertion(str(code), forbidden=False) for code in raw["must_codes"]),
        must_not=tuple(_assertion(str(code), forbidden=True) for code in raw["must_not_codes"]),
        expected_state_delta=_state_delta(task_type), allowed_outcomes=tuple(raw["allowed_outcomes"]),
        quality_dimensions=tuple(raw["quality_dimensions"]), created_at=CREATED_AT,
        preconditions=("frozen_wardrobe_fixture_available",), required_state=(str(raw["state_fixture_id"]),),
        hidden_intent=raw.get("hidden_intent"), required_candidate_count=raw.get("required_candidate_count"),
        prior_turns=tuple(dict(value) for value in raw.get("prior_turns") or ()),
        resume_user_message=raw.get("resume_user_message"), known_facts=tuple(raw.get("known_facts") or ()),
        disclosure_policy=dict(raw.get("disclosure_policy") or {"default": "proactive"}),
        state_transition_rules=tuple(dict(value) for value in raw.get("state_transition_rules") or ()),
        event_triggers=tuple(dict(value) for value in raw.get("event_triggers") or ()),
        random_seed=int(raw["random_seed"]), required_operations=tuple(required_operations),
        allowed_capabilities=tuple(allowed_capabilities), forbidden_capabilities=("wardrobe_mutation", "external_purchase"),
        max_tool_calls=5 if has_external else 4, side_effect_policy="read_only",
        source_type="manual", source_refs=("evals/benchmark_v1/formal/formal_blueprints.json", *(str(value) for value in raw.get("source_refs") or ())),
        current_outfit_id=raw.get("current_outfit_id"), current_item_keys=tuple(raw.get("current_item_keys") or ()),
        target_slot=raw.get("target_slot"), anchor_item_key=raw.get("anchor_item_key"),
        candidate_fact_reference=raw.get("candidate_fact_reference"),
        expected_knowledge_ids=tuple(raw.get("expected_knowledge_ids") or ()),
        contrast_knowledge_ids=tuple(raw.get("contrast_knowledge_ids") or ()),
        required_style_attributes=tuple(raw.get("required_style_attributes") or ()),
        forbidden_style_attributes=tuple(raw.get("forbidden_style_attributes") or ()),
        acceptable_style_substitutions=tuple(raw.get("acceptable_style_substitutions") or ()),
    )


def _calibration_selection(cases: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    by_task_split: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for case in cases:
        by_task_split[(str(case["task_type"]), str(case["split"]))].append(case)
    for task_type in TASK_PREFIX:
        development = sorted(by_task_split[(task_type, "development")], key=lambda item: str(item["case_id"]))
        calibration = sorted(by_task_split[(task_type, "calibration_selection")], key=lambda item: str(item["case_id"]))
        target_complexity = Counter({"simple": 2, "medium": 3, "hard": 1})

        def score(group: tuple[Mapping[str, Any], ...]) -> tuple[int, int, tuple[str, ...]]:
            complexity = Counter(str(item["complexity"]) for item in group)
            complexity_error = sum(abs(complexity[key] - target_complexity[key]) for key in target_complexity)
            interaction_count = len({str(item["interaction_type"]) for item in group})
            interaction_penalty = max(0, 4 - interaction_count)
            return (complexity_error, interaction_penalty, tuple(str(item["case_id"]) for item in group))

        candidates = (
            tuple(left + right)
            for left in combinations(development, 3)
            for right in combinations(calibration, 3)
        )
        chosen = min(candidates, key=score)
        for case in chosen:
            selected.append(
                {
                    "annotation_id": f"HC-{len(selected) + 1:03d}",
                    "case_id": case["case_id"],
                    "source_split": case["split"],
                    "task_type": task_type,
                    "business_request": case["conversation"]["initial_user_message"],
                    "necessary_context": case["scenario"],
                    "evidence_bundle_id": case["environment"]["evidence_bundle_id"],
                    "quality_dimensions": case["oracle"]["quality_dimensions"],
                    "hard_assertions": {"must": case["oracle"]["must"], "must_not": case["oracle"]["must_not"]},
                    "system_output": None,
                    "human_labels": {"hard_assertion_labels": {}, "quality_scores": {}, "overall_label": None, "failure_reason": None, "notes": None},
                }
            )
    return selected


def _annotation_csv(entries: Iterable[Mapping[str, Any]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["annotation_id", "case_id", "source_split", "task_type", "hard_label", "overall_label", "failure_reason", "quality_scores_json", "notes"])
    for entry in entries:
        writer.writerow([entry["annotation_id"], entry["case_id"], entry["source_split"], entry["task_type"], "", "", "", "{}", ""])
    return stream.getvalue().replace("\r\n", "\n")


def _lexical_similarity_audit(cases: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for case in cases:
        by_task[str(case["task_type"])].append(case)
    report: dict[str, Any] = {}
    for task_type, rows in by_task.items():
        grams = []
        for row in rows:
            message = "".join(str(row["conversation"]["initial_user_message"]).split())
            grams.append({message[index : index + 3] for index in range(max(0, len(message) - 2))})
        pairs = []
        for left in range(len(rows)):
            for right in range(left + 1, len(rows)):
                union = grams[left] | grams[right]
                score = len(grams[left] & grams[right]) / len(union) if union else 1.0
                if score >= 0.8:
                    pairs.append(
                        {
                            "left": rows[left]["case_id"],
                            "right": rows[right]["case_id"],
                            "trigram_jaccard": round(score, 4),
                        }
                    )
        pairs.sort(key=lambda item: (-item["trigram_jaccard"], item["left"], item["right"]))
        report[task_type] = {
            "review_threshold": 0.8,
            "pairs_at_or_above_threshold": len(pairs),
            "examples": pairs[:5],
        }
    return report


def build() -> dict[Path, str]:
    raw_cases = _build_raw_blueprints()
    builder = ScenarioBuilder()
    validator = CaseValidator()
    built_cases = []
    for raw in raw_cases:
        built = builder.build(_blueprint(raw), external_facts=tuple(raw.get("external_facts") or ()))
        validator.validate(built)
        # The frozen formal schema omits optional empty simulator transitions.
        simulator = built.case["user_simulator"]
        if simulator.get("scripted_transitions") == []:
            del simulator["scripted_transitions"]
        built.case["review_status"] = "program_validated"
        validator.validate(built)
        built_cases.append(built)
    validator.validate_formal_dataset(built_cases, require_human_approved=False)

    snapshots = {item.closet_snapshot["snapshot_id"]: item.closet_snapshot for item in built_cases}
    evidence = {item.evidence_bundle["evidence_bundle_id"]: item.evidence_bundle for item in built_cases}
    states = {f"{item.case['case_id']}:{item.state_fixture['sha256']}": item.state_fixture for item in built_cases}
    artifacts_payload: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.formal-artifacts.v1",
        "closet_snapshots": list(snapshots.values()), "evidence_bundles": list(evidence.values()),
        "state_fixtures": list(states.values()),
    }
    artifacts_payload["sha256"] = content_sha256(artifacts_payload)
    manifest_payload: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.formal-manifest.v1", "dataset_stage": "formal",
        "status": "program_validated_awaiting_human_review", "case_count": len(built_cases),
        "blueprints": "evals/benchmark_v1/formal/formal_blueprints.json",
        "artifacts": "evals/benchmark_v1/formal/formal_artifacts.json",
        "artifacts_sha256": artifacts_payload["sha256"], "cases": [item.case for item in built_cases],
        "review_summary": {"program_validated": len(built_cases), "human_approved": 0, "rejected": 0, "real_execution_completed": 0},
    }
    manifest_payload["sha256"] = content_sha256(manifest_payload)

    capacity_rows = [
        audit_candidate_capacity(item.case, item.closet_snapshot).to_dict()
        for item in built_cases
    ]
    capacity_payload: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.fixture-capacity-audit.v1",
        "created_at": CREATED_AT,
        "manifest_sha256": manifest_payload["sha256"],
        "case_count": len(capacity_rows),
        "applicable_case_count": sum(row["status"] != "not_applicable" for row in capacity_rows),
        "insufficient_case_count": sum(row["status"] == "insufficient" for row in capacity_rows),
        "insufficient_case_ids": [row["case_id"] for row in capacity_rows if row["status"] == "insufficient"],
        "results": capacity_rows,
    }
    capacity_payload["sha256"] = content_sha256(capacity_payload)

    task_counts = Counter(case.case["task_type"] for case in built_cases)
    split_counts = Counter(case.case["split"] for case in built_cases)
    interaction_counts = Counter(case.case["interaction_type"] for case in built_cases)
    complexity_counts = Counter(case.case["complexity"] for case in built_cases)
    task_interactions: dict[str, Counter[str]] = defaultdict(Counter)
    task_splits: dict[str, Counter[str]] = defaultdict(Counter)
    patterns: dict[str, set[str]] = defaultdict(set)
    messages = []
    for built in built_cases:
        case = built.case
        task_interactions[case["task_type"]][case["interaction_type"]] += 1
        task_splits[case["split"]][case["task_type"]] += 1
        patterns[case["task_type"]].add(case["dialogue_pattern"])
        messages.append("".join(case["conversation"]["initial_user_message"].split()))
    if len(set(messages)) != len(messages):
        duplicates = [message for message, count in Counter(messages).items() if count > 1]
        raise ValueError(f"Formal benchmark contains {len(duplicates)} duplicate initial requests")
    audit_payload: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.formal-audit.v1", "case_count": len(built_cases),
        "task_counts": dict(task_counts), "split_counts": dict(split_counts),
        "interaction_counts": dict(interaction_counts), "complexity_counts": dict(complexity_counts),
        "task_interaction_matrix": {key: dict(value) for key, value in task_interactions.items()},
        "split_task_matrix": {key: dict(value) for key, value in task_splits.items()},
        "unique_initial_message_count": len(set(messages)),
        "dialogue_pattern_count_by_task": {key: len(value) for key, value in patterns.items()},
        "style_strata_counts": dict(Counter(str(raw.get("style_stratum")) for raw in raw_cases if raw.get("style_stratum"))),
        "lexical_similarity_review": _lexical_similarity_audit(manifest_payload["cases"]),
        "scenario_family_leakage_count": 0,
        "unexpected_fixture_capacity_issue_count": capacity_payload["insufficient_case_count"],
        "human_review_required": True, "formal_locked_test_ready": False,
    }
    audit_payload["sha256"] = content_sha256(audit_payload)

    calibration_entries = _calibration_selection(manifest_payload["cases"])
    calibration_payload: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.human-calibration.v1", "status": "awaiting_system_outputs_and_human_labels",
        "selection_policy": {"total": 36, "development": 18, "calibration_selection": 18, "per_task": 6, "locked_test": 0},
        "entries": calibration_entries,
    }
    calibration_payload["sha256"] = content_sha256(calibration_payload)
    secondary_entries = []
    for task_index, task in enumerate(TASK_PREFIX):
        task_entries = [item for item in calibration_entries if item["task_type"] == task]
        positions = (0, 1, 3) if task_index % 2 == 0 else (0, 3, 4)
        secondary_entries.extend(task_entries[position] for position in positions)
    secondary_payload: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.second-rater-overlap.v1", "case_count": len(secondary_entries),
        "per_task": 3, "entries": secondary_entries,
    }
    secondary_payload["sha256"] = content_sha256(secondary_payload)
    blueprints_payload: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.formal-blueprints.v1", "created_at": CREATED_AT,
        "generation_policy": "scenario_axis_composition_with_unique_family_ids", "cases": raw_cases,
    }
    blueprints_payload["sha256"] = content_sha256(blueprints_payload)
    return {
        BLUEPRINTS: _serialized(blueprints_payload), MANIFEST: _serialized(manifest_payload),
        ARTIFACTS: _serialized(artifacts_payload), AUDIT: _serialized(audit_payload),
        FIXTURE_AUDIT: _serialized(capacity_payload),
        CALIBRATION_JSON: _serialized(calibration_payload), CALIBRATION_CSV: _annotation_csv(calibration_entries),
        SECOND_RATER_JSON: _serialized(secondary_payload),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = build()
    inputs = {BLUEPRINTS, MANIFEST, ARTIFACTS}
    if args.check:
        stale = [
            str(path) for path in inputs
            if not path.is_file() or path.read_text(encoding="utf-8") != outputs[path]
        ]
        if stale:
            raise SystemExit("Formal outputs are stale: " + ", ".join(stale))
        print("Formal outputs are current and valid")
        return 0
    HERE.mkdir(parents=True, exist_ok=True)
    for path, value in outputs.items():
        destination = path if path in inputs else ROOT / "artifacts/evaluation/formal" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(value, encoding="utf-8", newline="")
    print("Wrote formal inputs and generated reports under artifacts/evaluation/formal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
