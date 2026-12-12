"""Validate the frozen StyleForge Benchmark v1.0 P0 specifications."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SPECS = Path(__file__).with_name("specs")
EXPECTED_TASK_COUNTS = {
    "outfit_recommend": 60,
    "outfit_modify": 50,
    "style_advice": 35,
    "item_advice": 35,
    "wardrobe_compatibility": 30,
    "wardrobe_gap": 30,
}
EXPECTED_COMPLEXITY_COUNTS = {"simple": 72, "medium": 108, "hard": 60}
EXPECTED_INTERACTION_COUNTS = {
    "single_turn": 72,
    "multi_turn": 96,
    "business_resume": 48,
    "edge_case": 24,
}
EXPECTED_INTERACTION_MATRIX = {
    "outfit_recommend": {
        "single_turn": 18,
        "multi_turn": 24,
        "business_resume": 12,
        "edge_case": 6,
    },
    "outfit_modify": {
        "single_turn": 15,
        "multi_turn": 20,
        "business_resume": 10,
        "edge_case": 5,
    },
    "style_advice": {
        "single_turn": 11,
        "multi_turn": 14,
        "business_resume": 7,
        "edge_case": 3,
    },
    "item_advice": {
        "single_turn": 10,
        "multi_turn": 14,
        "business_resume": 7,
        "edge_case": 4,
    },
    "wardrobe_compatibility": {
        "single_turn": 9,
        "multi_turn": 12,
        "business_resume": 6,
        "edge_case": 3,
    },
    "wardrobe_gap": {
        "single_turn": 9,
        "multi_turn": 12,
        "business_resume": 6,
        "edge_case": 3,
    },
}
EXPECTED_SPLIT_COUNTS = {
    "development": 48,
    "calibration_selection": 48,
    "locked_test": 144,
}
EXPECTED_SPLIT_TASK_COUNTS = {
    "development": {
        "outfit_recommend": 12,
        "outfit_modify": 10,
        "style_advice": 7,
        "item_advice": 7,
        "wardrobe_compatibility": 6,
        "wardrobe_gap": 6,
    },
    "calibration_selection": {
        "outfit_recommend": 12,
        "outfit_modify": 10,
        "style_advice": 7,
        "item_advice": 7,
        "wardrobe_compatibility": 6,
        "wardrobe_gap": 6,
    },
    "locked_test": {
        "outfit_recommend": 36,
        "outfit_modify": 30,
        "style_advice": 21,
        "item_advice": 21,
        "wardrobe_compatibility": 18,
        "wardrobe_gap": 18,
    },
}
EXPECTED_STABILITY_COUNTS = {
    "outfit_recommend": 10,
    "outfit_modify": 8,
    "style_advice": 6,
    "item_advice": 6,
    "wardrobe_compatibility": 5,
    "wardrobe_gap": 5,
}


def _load(name: str) -> dict[str, Any]:
    return json.loads((SPECS / name).read_text(encoding="utf-8"))


def _assert_keys(actual: set[str], expected: set[str], label: str) -> None:
    if actual != expected:
        raise ValueError(
            f"{label} keys differ: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def validate_specs() -> dict[str, Any]:
    taxonomy = _load("task_taxonomy.json")
    interactions = _load("interaction_matrix.json")
    splits = _load("split_protocol.json")
    simulator = _load("user_simulator_protocol.json")
    oracle = _load("oracle_schema.json")
    case_schema = _load("case_schema.json")
    fairness = _load("fairness_protocol.json")
    metrics = _load("metric_definitions.json")
    judge = _load("judge_protocol.json")
    pilot = _load("pilot_protocol.json")
    quality = _load("quality_protocol.json")
    style_advice = _load("style_advice_protocol.json")

    tasks = taxonomy["tasks"]
    task_names = set(tasks)
    task_counts = {name: int(value["case_count"]) for name, value in tasks.items()}
    if (
        sum(task_counts.values()) != taxonomy["total_cases"]
        or taxonomy["total_cases"] != 240
    ):
        raise ValueError("Task counts do not sum to 240")
    if task_counts != EXPECTED_TASK_COUNTS:
        raise ValueError("Task counts differ from the frozen distribution")
    if taxonomy["complexity_distribution"] != EXPECTED_COMPLEXITY_COUNTS:
        raise ValueError("Complexity counts differ from the frozen distribution")

    matrix = interactions["task_matrix"]
    _assert_keys(set(matrix), task_names, "interaction task")
    if matrix != EXPECTED_INTERACTION_MATRIX:
        raise ValueError("Interaction matrix differs from the frozen allocation")
    interaction_totals: Counter[str] = Counter()
    for task, row in matrix.items():
        if sum(row.values()) != task_counts[task]:
            raise ValueError(f"Interaction row for {task} does not match task count")
        interaction_totals.update(row)
    if dict(interaction_totals) != interactions["interaction_types"]:
        raise ValueError("Interaction column totals do not match frozen totals")
    if interactions["interaction_types"] != EXPECTED_INTERACTION_COUNTS:
        raise ValueError("Interaction counts differ from the frozen distribution")
    if len(interactions["dialogue_patterns"]) != 12:
        raise ValueError("Exactly 12 base dialogue patterns are required")
    recovery = interactions["recovery_protocol"]
    if not recovery["common_business_contract_applies_to_all_independent_runs"]:
        raise ValueError("Business recovery must be comparable across independent runs")
    if not recovery["internal_probe_excluded_from_common_task_success_denominator"]:
        raise ValueError("Architecture probes must be excluded from common success")

    split_defs = splits["splits"]
    split_counts = {
        name: value["case_count"] for name, value in split_defs.items()
    }
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError("Split counts differ from the frozen distribution")
    per_task_from_splits: Counter[str] = Counter()
    for split_name, value in split_defs.items():
        if sum(value["task_counts"].values()) != value["case_count"]:
            raise ValueError(f"Split {split_name} task counts do not match its total")
        _assert_keys(set(value["task_counts"]), task_names, f"{split_name} task")
        per_task_from_splits.update(value["task_counts"])
        if value["task_counts"] != EXPECTED_SPLIT_TASK_COUNTS[split_name]:
            raise ValueError(
                f"Split {split_name} differs from the frozen task allocation"
            )
    if dict(per_task_from_splits) != task_counts:
        raise ValueError("Split task totals do not match task taxonomy")
    locked = split_defs["locked_test"]
    if locked["may_tune_system"] or locked["may_tune_judge"]:
        raise ValueError("Locked test cannot tune the system or Judge")
    if splits["formal_conclusion_source"] != "locked_test":
        raise ValueError("Formal quality conclusion must use locked_test")
    calibration = splits["judge_calibration"]
    if calibration["development_cases"] + calibration["calibration_selection_cases"] != 36:
        raise ValueError("Primary Judge calibration must contain 36 non-test cases")
    if calibration["per_task_total"] * len(task_names) != 36:
        raise ValueError("Primary Judge calibration must contain 6 cases per task")
    if calibration["second_rater_overlap_cases"] != 18:
        raise ValueError("Second-rater overlap must contain 18 cases")
    stability = splits["stability_subset"]
    if stability["source_split"] != "locked_test":
        raise ValueError("Stability subset must come from locked_test")
    if (
        sum(stability["task_counts"].values()) != stability["case_count"]
        or stability["case_count"] != 40
    ):
        raise ValueError("Stability subset must contain 40 cases")
    if stability["task_counts"] != EXPECTED_STABILITY_COUNTS:
        raise ValueError("Stability counts differ from the frozen distribution")

    required_simulator_fields = set(simulator["required_case_fields"])
    case_simulator_required = set(
        case_schema["properties"]["user_simulator"]["required"]
    )
    if not required_simulator_fields <= case_simulator_required:
        raise ValueError("Case schema omits required simulator state fields")
    if simulator["mode"] != "scenario_constrained_state_machine":
        raise ValueError("User simulator must be state constrained")

    case_tasks = set(case_schema["properties"]["task_type"]["enum"])
    _assert_keys(case_tasks, task_names, "case schema task")
    required_case_fields = {
        "case_id",
        "dataset_stage",
        "task_type",
        "split",
        "interaction_type",
        "scenario_family_id",
        "scenario",
        "conversation",
        "output_contract",
        "execution_input",
        "environment",
        "tool_policy",
        "user_simulator",
        "oracle",
        "evaluation",
        "provenance",
        "review_status",
    }
    if not required_case_fields <= set(case_schema["required"]):
        raise ValueError("Case schema is missing frozen top-level fields")
    output_contract = case_schema["properties"]["output_contract"]
    if {
        "output_kind",
        "required_candidate_count",
        "three_outfit_metrics_applicable",
    } - set(output_contract["required"]):
        raise ValueError("Case schema lacks an executable output contract")
    environment_required = set(case_schema["properties"]["environment"]["required"])
    if {
        "closet_snapshot_sha256",
        "evidence_bundle_sha256",
        "initial_state_fixture_sha256",
    } - environment_required:
        raise ValueError("Case schema does not hash every frozen execution input")
    if not {"must", "must_not", "expected_state_delta"} <= set(oracle["required"]):
        raise ValueError("Oracle schema lacks executable success fields")

    if set(fairness["experiments"]) != {"controlled_evidence", "autonomous_e2e"}:
        raise ValueError("Both controlled and autonomous experiments are required")
    if fairness["role"] != "optional_secondary_ablation_only":
        raise ValueError("Architecture comparison must remain a secondary ablation")
    if not fairness["architecture_internal_recovery"][
        "excluded_from_cross_architecture_business_success"
    ]:
        raise ValueError("Internal recovery cannot affect common task success")

    taxonomy_common = set(taxonomy["common_metrics"])
    metrics_common = set(metrics["common_metrics"])
    if taxonomy_common - metrics_common:
        raise ValueError("Task taxonomy references undefined common metrics")
    quality_defs = metrics["task_quality_metrics"]
    _assert_keys(set(quality_defs), task_names, "metric task")
    three_outfit_metric_names = {
        "three_outfit_coverage",
        "candidate_success_at_3",
        "slate_success_at_3",
        "mean_at_3",
        "diversity_at_3",
    }
    for task, definitions in quality_defs.items():
        used = set(definitions) & three_outfit_metric_names
        if used and task not in {"outfit_recommend", "item_advice"}:
            raise ValueError(f"Three-outfit metrics incorrectly applied to {task}")
        declared = set(tasks[task]["quality_metrics"])
        if declared != set(definitions):
            raise ValueError(f"Taxonomy and metric definitions differ for {task}")
    if not metrics["common_metrics"]["pass_pow_3"]["not_best_of_n"]:
        raise ValueError("pass^3 must never be treated as best-of-n")
    applicability = metrics["metric_applicability"]
    if applicability["source_of_truth"] != "case.output_contract":
        raise ValueError("Metric applicability must be defined per case")
    if not applicability["must_not_coerce_inapplicable_to_zero"]:
        raise ValueError("Inapplicable task metrics cannot be reported as zero")

    judge_sources = judge["calibration"]["sources"]
    if judge_sources.get("locked_test") != 0 or sum(judge_sources.values()) != 36:
        raise ValueError("Primary Judge calibration must exclude locked_test and total 36")
    if judge["calibration"]["second_rater_overlap_cases"] != 18:
        raise ValueError("Judge protocol must reserve 18 cases for overlap review")
    if judge["formal_quality_conclusion_source"] != "locked_test":
        raise ValueError("Judge protocol must reserve formal quality conclusions for locked_test")
    if judge["locked_test_human_blind_review"]["may_change_judge"]:
        raise ValueError("Locked-test blind review cannot update Judge")

    if pilot["case_count"] != 36:
        raise ValueError("Active natural-language Pilot must contain 36 cases")
    if pilot["task_counts"] != {name: 6 for name in EXPECTED_TASK_COUNTS}:
        raise ValueError("Active Pilot must contain six cases per task")
    if pilot["interaction_counts"] != {
        "single_turn": 11,
        "multi_turn": 14,
        "business_resume": 7,
        "edge_case": 4,
    }:
        raise ValueError("Active Pilot interaction distribution is not frozen")
    if pilot["complexity_counts"] != {"simple": 11, "medium": 12, "hard": 13}:
        raise ValueError("Pilot complexity distribution differs from the frozen plan")
    if pilot["split_counts"] != {"development": 36}:
        raise ValueError("Pilot cases must remain in the development split")
    if pilot["review_gate"]["may_report_as_formal_result"]:
        raise ValueError("Pilot results cannot be reported as formal evidence")
    active_pilot = quality["active_pilot"]
    if active_pilot["case_count"] != pilot["case_count"]:
        raise ValueError("Quality protocol and Pilot protocol case counts differ")
    if active_pilot["manifest"] != pilot["active_manifest"]:
        raise ValueError("Quality protocol and Pilot protocol select different manifests")
    if active_pilot["formal_evidence_eligible"]:
        raise ValueError("Development Pilot cannot be formal quality evidence")
    if quality["formal_dataset"]["conclusion_source"] != "locked_test":
        raise ValueError("Formal quality conclusions must use locked_test")
    strict_policy = quality["strict_success_policy"]
    if not strict_policy["pending_judge_or_state_makes_final_rate_null"]:
        raise ValueError("Pending grades must suppress the final strict success rate")
    if quality["architecture_comparison"]["may_define_primary_quality_pass"]:
        raise ValueError("Architecture comparison cannot define the primary quality pass")

    if style_advice["case_count"] != EXPECTED_TASK_COUNTS["style_advice"]:
        raise ValueError("Style-advice protocol must contain 35 cases")
    if style_advice["interaction_counts"] != EXPECTED_INTERACTION_MATRIX["style_advice"]:
        raise ValueError("Style-advice interaction allocation differs from the task matrix")
    if style_advice["split_counts"] != {
        name: value["task_counts"]["style_advice"]
        for name, value in split_defs.items()
    }:
        raise ValueError("Style-advice split allocation differs from the split protocol")
    if sum(
        int(value["case_count"])
        for value in style_advice["style_strata"].values()
    ) != style_advice["case_count"]:
        raise ValueError("Style-advice strata do not sum to 35")
    if set(style_advice["metrics"]) != set(
        metrics["task_quality_metrics"]["style_advice"]
    ):
        raise ValueError("Style-advice protocol and metric definitions differ")
    if set(style_advice["oracle_requirements"]) != set(
        oracle["properties"]["style_grounding"]["required"]
    ):
        raise ValueError("Style-advice protocol and oracle schema differ")

    return {
        "benchmark_version": taxonomy["benchmark_version"],
        "task_count": len(task_names),
        "case_count": taxonomy["total_cases"],
        "dialogue_pattern_count": len(interactions["dialogue_patterns"]),
        "split_counts": split_counts,
        "status": "p0_specifications_valid",
    }


def main() -> int:
    print(json.dumps(validate_specs(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
