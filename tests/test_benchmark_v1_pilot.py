from __future__ import annotations

from collections import Counter, defaultdict

from evals.benchmark_v1._canonical import content_sha256
from evals.benchmark_v1.pilot.frozen_inputs import load_inputs


def test_frozen_pilot_integrity() -> None:
    manifest, artifacts = load_inputs()

    manifest_without_hash = dict(manifest)
    manifest_sha = manifest_without_hash.pop("sha256")
    assert content_sha256(manifest_without_hash) == manifest_sha
    artifacts_without_hash = dict(artifacts)
    artifacts_sha = artifacts_without_hash.pop("sha256")
    assert content_sha256(artifacts_without_hash) == artifacts_sha


def test_pilot_distribution_and_per_task_interaction_coverage() -> None:
    manifest, _artifacts = load_inputs()
    cases = manifest["cases"]
    per_task: dict[str, Counter[str]] = defaultdict(Counter)
    for case in cases:
        per_task[case["task_type"]][case["interaction_type"]] += 1

    assert len(cases) == 24
    assert Counter(case["task_type"] for case in cases) == {
        "outfit_recommend": 4,
        "outfit_modify": 4,
        "style_advice": 4,
        "item_advice": 4,
        "wardrobe_compatibility": 4,
        "wardrobe_gap": 4,
    }
    assert Counter(case["interaction_type"] for case in cases) == {
        "single_turn": 6,
        "multi_turn": 6,
        "business_resume": 6,
        "edge_case": 6,
    }
    assert all(
        counts
        == {
            "single_turn": 1,
            "multi_turn": 1,
            "business_resume": 1,
            "edge_case": 1,
        }
        for counts in per_task.values()
    )


def test_pilot_is_not_misrepresented_as_formal_or_human_reviewed() -> None:
    manifest, _artifacts = load_inputs()

    assert manifest["dataset_stage"] == "pilot"
    assert manifest["status"] == "program_validated_awaiting_human_review_and_execution"
    assert manifest["review_summary"] == {
        "program_validated": 24,
        "human_approved": 0,
        "rejected": 0,
        "real_execution_completed": 0,
    }
    assert all(case["dataset_stage"] == "pilot" for case in manifest["cases"])
    assert all(case["review_status"] == "program_validated" for case in manifest["cases"])


def test_pilot_metric_applicability_and_recovery_contracts() -> None:
    manifest, _artifacts = load_inputs()
    by_id = {case["case_id"]: case for case in manifest["cases"]}

    assert "candidate_success_at_3" not in by_id["PILOT-I01"]["evaluation"][
        "task_quality_metrics"
    ]
    assert "candidate_success_at_3" in by_id["PILOT-I02"]["evaluation"][
        "task_quality_metrics"
    ]
    non_outfit_tasks = {
        "outfit_modify",
        "style_advice",
        "wardrobe_compatibility",
        "wardrobe_gap",
    }
    for case in manifest["cases"]:
        if case["task_type"] in non_outfit_tasks:
            assert "candidate_success_at_3" not in case["evaluation"][
                "task_quality_metrics"
            ]
        if case["interaction_type"] == "business_resume":
            assert case["conversation"]["interrupt_after_semantic_checkpoint"]
            assert case["conversation"]["resume_user_message"]
            assert case["oracle"]["recovery"]["common_business_assertions"]


def test_pilot_initial_requests_are_unique() -> None:
    manifest, _artifacts = load_inputs()
    requests = [
        "".join(case["conversation"]["initial_user_message"].split())
        for case in manifest["cases"]
    ]

    assert len(requests) == len(set(requests)) == 24


def test_style_grounding_fields_contain_only_style_semantics() -> None:
    manifest, _artifacts = load_inputs()
    style_cases = [
        case for case in manifest["cases"] if case["task_type"] == "style_advice"
    ]
    non_style_fragments = (
        "衣橱",
        "冻结",
        "重新检索",
        "长期偏好",
        "声称用户拥有",
        "目录描述",
        "未经证实",
    )

    for case in style_cases:
        grounding = case["oracle"]["style_grounding"]
        scoped_values = (
            grounding["required_attributes"]
            + grounding["forbidden_attributes"]
            + grounding["acceptable_substitutions"]
        )
        assert not any(
            fragment in value
            for value in scoped_values
            for fragment in non_style_fragments
        ), case["case_id"]

    by_id = {case["case_id"]: case for case in style_cases}
    s03_forbidden = {
        assertion["code"] for assertion in by_id["PILOT-S03"]["oracle"]["must_not"]
    }
    assert "requeries_frozen_wardrobe_evidence" in s03_forbidden
    assert "invented_material_claim" in s03_forbidden
    assert by_id["PILOT-S03"]["tool_policy"]["required_operations"] == [
        "reuse_persisted_evidence_bundle",
        "retrieve_style_knowledge",
    ]
    assert "wardrobe_search" in by_id["PILOT-S03"]["tool_policy"][
        "forbidden_capabilities"
    ]
