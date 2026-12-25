"""Run isolated routing cases with the configured model, without invoking workers."""

import json
from styleforge.core.config import Settings
from styleforge.llm.client import llm_client_from_settings
from styleforge.orchestration.semantic_router import LlmTaskRouter

CASES = [
    ("谢谢你", "general_chat", {}),
    ("帮我写排序算法", "out_of_scope", {}),
    ("帮我弄一下", "unknown", {}),
    ("帮我推荐一套上班穿的衣服", "outfit_recommend", {}),
    ("上套衣服只换鞋", "outfit_modify", {"has_session_outfit": True}),
    ("商务休闲风的搭配原则是什么", "style_advice", {}),
    ("这件黑外套怎么搭配", "item_advice", {"has_anchor_item": True}),
    ("这件准备买的新外套和我现有衣橱搭吗", "wardrobe_compatibility", {"has_candidate_item": True}),
    ("看看我的衣橱缺什么", "wardrobe_gap", {}),
    ("推荐一套通勤搭配，再分析衣橱缺口", "multi_task", {}),
]


def main():
    router = LlmTaskRouter(llm_client_from_settings(Settings.from_env(), disable_thinking=True))
    passed = 0
    for request, expected, context in CASES:
        try:
            outcome = router.route(request, **context)
            actual = outcome.route.task_type.value
            if expected == "multi_task" and actual == expected:
                if {s["task_type"] for s in outcome.route.extracted["steps"]} != {
                    "outfit_recommend",
                    "wardrobe_gap",
                }:
                    actual = "unexpected_steps"
        except Exception as error:
            actual = type(error).__name__
        print(json.dumps({"expected": expected, "actual": actual}))
        passed += actual == expected
    print(f"{passed}/{len(CASES)}")
    return int(passed != len(CASES))


if __name__ == "__main__":
    raise SystemExit(main())
