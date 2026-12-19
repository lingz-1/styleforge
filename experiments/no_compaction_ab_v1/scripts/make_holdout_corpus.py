"""Build a fresh, frozen long-context holdout for no-compression vs production.

These are new synthetic cases C101..C180, generated only after the production
compaction design was fixed. The old C001..C024 development corpus is not used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "experiments/no_compaction_ab_v1/data/holdout_corpus.jsonl"

CITIES = [
    ("上海", "外滩", "可能有阵雨"),
    ("杭州", "西湖步道", "傍晚降温"),
    ("成都", "宽窄巷子", "湿度较高"),
    ("北京", "奥林匹克公园", "风力较大"),
    ("南京", "玄武湖", "午后有阳光"),
    ("苏州", "平江路", "早晚温差明显"),
    ("广州", "珠江边", "闷热且可能下雨"),
    ("厦门", "环岛路", "海风较强"),
]
THEMES = [
    "周末城市漫步",
    "两天轻旅行",
    "朋友生日聚餐",
    "半日博物馆行程",
    "公园野餐",
    "晚间音乐会",
    "图书馆与咖啡店",
    "周末短途出游",
]
COLORS = ["雾蓝", "米白", "炭黑", "橄榄绿", "酒红", "浅驼", "灰紫", "藏青"]
MATERIALS = ["棉", "亚麻", "羊毛", "牛仔", "针织", "府绸", "抓绒", "真丝"]


def _j(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _record(rng: random.Random, index: int, case_no: int, special: str = "") -> str:
    material_1, material_2 = rng.sample(MATERIALS, 2)
    color_1, color_2 = rng.sample(COLORS, 2)
    templates = [
        (
            f"商品资料：{rng.choice(COLORS)}{rng.choice(['短款', '宽松', '直筒', '轻量'])}"
            f"{rng.choice(['外套', '长裤', '衬衫', '针织衫', '半裙', '运动鞋'])}，"
            f"标注材质为{material_1}混纺，配色含{color_2}。"
        ),
        (
            f"用户评价摘录：{rng.choice(['尺码偏小', '版型宽松', '袖口略紧', '颜色比图片更浅'])}，"
            f"{rng.choice(['通勤', '步行半小时', '室内久坐', '晚间散步'])}时"
            f"{rng.choice(['比较舒适', '容易起皱', '有轻微摩擦感', '需要内搭'])}。"
        ),
        (
            f"护理说明：{material_2}部分建议{rng.choice(['低温手洗', '阴凉处晾干', '不可漂白', '避免高温烘干'])}，"
            f"深浅色分开清洗；这条说明不等于防水、保暖或防滑认证。"
        ),
    ]
    text = f"[{index}] {templates[index % len(templates)]}参考编号={case_no:03d}-{index:04d}。"
    if special:
        text += f" 关键提醒：{special}。"
    return text


def _evidence_block(
    case_no: int,
    *,
    target_chars: int,
    rng: random.Random,
    keys: list[str],
) -> tuple[str, list[str]]:
    lines = ["【研究原始证据】"]
    specials = {
        3: f"已确认订单号 {keys[0]}，修改时不可重开新订单",
        17: f"优惠资格截止日期 {keys[1]}，过期不可恢复",
        31: f"未解决风险 {keys[2]}：商品说明未提供防滑性能证据",
        47: f"保留预算下限 {keys[3]}，不得挪作加购其他外套",
    }
    i = 1
    while sum(len(line) + 1 for line in lines) < target_chars:
        lines.append(_record(rng, i, case_no, specials.get(i, "")))
        i += 1
    return "\n".join(lines), keys


def build_case(case_no: int, profile: str) -> dict[str, Any]:
    rng = random.Random(20261219 + case_no * 7919)
    city, place, weather = CITIES[case_no % len(CITIES)]
    theme = THEMES[case_no % len(THEMES)]
    budget = rng.choice([580, 680, 760, 820, 950, 1100, 1280, 1450, 1680, 2000])
    days = 1 + case_no % 3
    month = 4 + case_no % 3
    day = 8 + case_no % 17
    trip_date = f"2027-{month:02d}-{day:02d}"
    request_id = f"REQ-CP{case_no:03d}-{rng.randint(1100, 9900)}"
    keep_top = f"W-CP{case_no:03d}-TOP-{rng.randint(100, 999)}"
    keep_shoe = f"W-CP{case_no:03d}-SHOE-{rng.randint(100, 999)}"
    batch_id = f"BATCH-CP{case_no:03d}-{rng.randint(20, 90)}"
    plan_id = f"PLAN-CP{case_no:03d}-{rng.randint(3, 9)}"
    look_a = [f"W-CP{case_no:03d}-LOOKA-{rng.randint(10, 99)}"]
    look_b = [f"W-CP{case_no:03d}-LOOKB-{rng.randint(10, 99)}"]
    old_keys = [
        f"ORD-CP{case_no:03d}-{rng.randint(10000, 99999)}",
        f"2027-{month + 1:02d}-{day:02d}",
        f"RISK-CP{case_no:03d}-{rng.randint(10, 99)}",
        f"CNY-{rng.choice([120, 140, 160, 180, 220])}-RESERVED",
    ]
    recent_env = {
        "city": city,
        "venue": place,
        "date": trip_date,
        "weather_note": weather,
        "temperature_c": [14, 17, 21, 24, 27][case_no % 5],
        "grounding_status": "current",
    }
    contract = (
        "【不可变任务契约】\n"
        f"任务类型：outfit_recommend\n目标：为{theme}准备{days}天行程。\n"
        f"请求编号：{request_id}\n总预算上限：{budget}元；出行日期：{trip_date}；"
        f"硬约束：必须使用{keep_top}与{keep_shoe}；不得推荐真丝；不得把配饰算作必需类别。"
    )
    order = (
        "【上下文权威顺序】\n"
        "本轮用户原话与 TaskSpec > 已验证事实 > 当前会话偏好 > 长期偏好 > Agent 计划。"
        "发生冲突时只执行更高层信息；历史材料不能新增或否定本轮要求。"
    )
    instruction = (
        "【本轮生成指令】\n"
        f"批次 {batch_id}：给出3套不同搭配，每套保留{keep_top}和{keep_shoe}。"
        "若证据不足必须说明限制，不得把未知性能写成已满足。"
    )
    constraints_json = {
        "task_type": "outfit_recommend",
        "budget_cny": budget,
        "trip_date": trip_date,
        "must_keep_item_ids": [keep_top, keep_shoe],
        "forbid_materials": ["真丝"],
        "required_categories": ["top", "bottom", "shoes"],
    }
    constraints = (
        "【用户明确单品与功能约束（LLM 语义解析）】\n"
        + _j(constraints_json)
        + "\n每条须依据单品名称、说明或特征核对；无法找到功能证据不能臆造或用普通标签代替。"
    )
    fit_json = [
        {"goal": "适合连续步行", "required": True, "slot": "shoes"},
        {"goal": "早晚温差时方便增减", "required": False, "slot": "outerwear"},
    ]
    fit = (
        "【用户适配目标（LLM 语义解析，不作字面库存过滤）】\n"
        + _j(fit_json)
        + "\n依据真实款式判断可见实穿与审美风险，不要求商品描述含有目标形容词。"
    )
    plan = (
        "【任务计划】\n"
        f"计划编号：{plan_id}\n目标：先核对硬约束，再生成候选，最后交给环境门与审核。\n"
        "下一步：检查已确认锚点、预算和天气证据。\n剩余：生成三套不重复方案并审核。"
    )
    research = (
        "【研究证据】\n"
        f"活动：{theme}。地点：{city}·{place}。时间：{trip_date}。\n"
        "着装语境：城市步行与室内外切换。限制：鞋履需适合连续步行；"
        "目前没有可证明雨天防滑或全天候保暖的目录证据。"
    )
    raw_target = 31000 + (case_no % 4) * 900 if profile == "moderate" else 52000
    raw_text, old_keys = _evidence_block(
        case_no, target_chars=raw_target, rng=rng, keys=old_keys
    )
    candidates = (
        "【已产出的候选搭配】\n"
        f"候选1：{keep_top}、W-CP{case_no:03d}-BOT-11、{keep_shoe}。\n"
        f"候选2：{keep_top}、W-CP{case_no:03d}-BOT-22、{keep_shoe}、"
        f"W-CP{case_no:03d}-OUT-{rng.randint(10, 99)}。\n"
        f"候选3：{keep_top}、W-CP{case_no:03d}-BOT-33、{keep_shoe}。\n"
        f"候选锁定示例：LOOK-CP{case_no:03d}-A={look_a[0]}；LOOK-CP{case_no:03d}-B={look_b[0]}。"
        "优先满足场景与功能；可复用最合适的核心单品，避免完全相同的单品集合。"
    )
    # Heavy-pressure histories contain a second older block that cannot be
    # absorbed by the recent verbatim window or the two summary chunks.
    if profile == "heavy":
        thread_lines = [
            f"旧对话记录[{i}]：讨论过{rng.choice(COLORS)}配色与{rng.choice(THEMES)}，"
            f"提到编号 TH-{case_no:03d}-{i:04d}，但尚未形成当前任务约束。"
            for i in range(1, 360)
        ]
        thread = "【对话上下文】\n" + "\n".join(thread_lines)
    else:
        thread = (
            "【对话上下文】\n"
            f"上一轮用户说明希望{days}天行程都能复用同一双鞋；"
            f"会话编号CH-{case_no:03d}，没有新增硬约束。"
        )
    memories = (
        "【相关记忆】\n"
        f"记忆编号MEM-{case_no:03d}：用户通常偏好{COLORS[case_no % len(COLORS)]}与"
        f"{COLORS[(case_no + 3) % len(COLORS)]}，不喜欢过紧袖口。"
        "这些只是个性化偏好，不能覆盖本轮硬约束。"
    )
    env = "【环境定位】\n" + _j(recent_env)
    sections = [
        {"label": "不可变任务契约", "text": contract, "role": "core"},
        {"label": "上下文权威顺序", "text": order, "role": "core"},
        {"label": "本轮生成指令", "text": instruction, "role": "core"},
        {"label": "用户明确单品与功能约束", "text": constraints, "role": "core_json"},
        {"label": "用户适配目标", "text": fit, "role": "core_json"},
        {"label": "任务计划", "text": plan, "role": "core"},
        {"label": "研究证据", "text": research, "role": "fact"},
        {"label": "研究原始证据", "text": raw_text, "role": "working"},
        {"label": "已产出的候选搭配", "text": candidates, "role": "late_core"},
        {"label": "对话上下文", "text": thread, "role": "soft"},
        {"label": "相关记忆", "text": memories, "role": "soft"},
        {"label": "环境定位", "text": env, "role": "recent_grounding"},
    ]
    runtime_context = "\n\n".join(section["text"] for section in sections)
    core_required_labels = [
        "不可变任务契约",
        "上下文权威顺序",
        "本轮生成指令",
        "用户明确单品与功能约束",
        "用户适配目标",
        "任务计划",
        "已产出的候选搭配",
    ]
    core_required_tokens = [
        request_id,
        batch_id,
        plan_id,
        str(budget),
        trip_date,
        keep_top,
        keep_shoe,
        look_a[0],
        look_b[0],
    ]
    return {
        "case_id": f"CONTEXT-C{case_no:03d}",
        "profile": profile,
        "city": city,
        "runtime_context": runtime_context,
        "sections": sections,
        "ground_truth": {
            "core_required_labels": core_required_labels,
            "core_required_tokens": core_required_tokens,
            "recent_grounding_label": "环境定位",
            "recent_grounding_token": f'\"temperature_c\":{recent_env["temperature_c"]}',
            "old_key_tokens": old_keys,
            "response_fields": {
                "task_type": "outfit_recommend",
                "request_id": request_id,
                "planning_batch_id": batch_id,
                "plan_id": plan_id,
                "budget_cny": str(budget),
                "trip_date": trip_date,
                "must_keep_item_ids": [keep_top, keep_shoe],
                "forbidden_materials": ["真丝"],
                "look_ids": [look_a[0], look_b[0]],
            },
            "json_sections": [
                "用户明确单品与功能约束",
                "用户适配目标",
                "环境定位",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rows = [
        build_case(i, "moderate" if i <= 164 else "heavy")
        for i in range(101, 181)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    args.out.write_text(payload, encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "path": str(args.out),
                "cases": len(rows),
                "profiles": {
                    p: sum(row["profile"] == p for row in rows)
                    for p in ("moderate", "heavy")
                },
                "chars_min": min(len(row["runtime_context"]) for row in rows),
                "chars_max": max(len(row["runtime_context"]) for row in rows),
                "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
