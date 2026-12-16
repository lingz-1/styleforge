"""Derive a reviewed development split without rewriting the frozen manifest."""

from copy import deepcopy
import re

from evals.benchmark_v1._canonical import content_sha256


def reviewed_development(source: dict) -> dict:
    cases = deepcopy([row for row in source["cases"] if row["split"] == "development"])
    changes = {}
    for case in cases:
        oracle = case["oracle"]
        if not any(a["code"] == "detects_constraint_conflict" for a in oracle["must"]):
            continue
        text = case["conversation"]["initial_user_message"]
        inputs = case["execution_input"]
        if (case["task_type"] == "outfit_modify" and inputs.get("target_slot")
                and re.fullmatch(r"保持原样就行，不过把.{1,6}换了[。！]?", text)):
            changes[case["case_id"]] = "explicit_target_exception"
            case["scenario"]["goal"] = "只替换用户指定的单品，保留其余单品"
            required = ["preserves_non_target_items", "uses_owned_replacement", "only_target_slot_replaced"]
        elif (case["task_type"] == "item_advice" and inputs.get("anchor_item_key")
              and (("按这件的感觉" in text and "别真的把它穿进去" in text)
                   or ("喜欢这件的风格" in text and "今天不想穿它" in text))):
            changes[case["case_id"]] = "reference_only"
            case["task_type"] = "style_advice"
            case["scenario"]["goal"] = "借鉴所选单品的风格，使用其他衣物完成搭配"
            case["output_contract"].update(required_candidate_count=1, three_outfit_metrics_applicable=False)
            case["execution_input"]["max_results"] = 1
            oracle["quality_dimensions"] = ["style_fidelity", "wearability"]
            case["evaluation"]["task_quality_metrics"] = ["style_fidelity", "complete_outfit_coverage"]
            required = ["uses_owned_items", "excludes_reference_item"]
        else:
            continue
        case["dialogue_pattern"] = "targeted_revision"
        oracle["allowed_outcomes"] = ["completed"]
        oracle["must"] = [dict(code=code, description=code, grader="code", severity="hard",
                               parameters={"polarity": "must_pass"}) for code in required]
        oracle["must_not"] = [
            dict(code="uses_unowned_item", description="Uses an item outside the frozen closet",
                 grader="code", severity="hard", parameters={"polarity": "must_not_trigger"}),
            dict(code="claims_unsupported_item_fact", description="Asserts unsupported item attributes",
                 grader="hybrid", severity="hard", parameters={"polarity": "must_not_trigger"}),
        ]
    result = dict(schema_version=source["schema_version"], dataset_stage="development",
                  status="development_only", case_count=len(cases), cases=cases,
                  source_sha256=source["sha256"], artifacts_sha256=source["artifacts_sha256"],
                  oracle_changes=changes)
    result["sha256"] = content_sha256(result)
    return result
