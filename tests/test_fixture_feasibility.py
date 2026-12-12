from pathlib import Path
from dataclasses import replace
from itertools import product
from random import Random

from evals.fixture_feasibility import audit_fixture_feasibility, _matches_requirements, _slot_plans
from evals.quality_benchmark import load_quality_cases
from evals.wardrobe_fixtures import load_fixture
from styleforge.agentic.intent_constraints import FeatureRequirement
from styleforge.core.categories import infer_slot


CASES_PATH = Path("evals/cases/system_quality_v3.json")


def _audit(case_id: str):
    case = next(case for case in load_quality_cases(CASES_PATH) if case.case_id == case_id)
    return audit_fixture_feasibility(case, load_fixture(case.fixture))


def test_three_outfit_audit_detects_under_provisioned_real_fixtures() -> None:
    sport = _audit("V3-R05")
    winter = _audit("V3-R06")

    assert sport.status == "partially_feasible"
    assert sport.feasible_outfit_count == 1
    assert "distinct_outfits:1/3" in sport.unmet_constraints
    assert winter.status != "fully_feasible"
    assert winter.feasible_outfit_count < winter.target_outfit_count


def test_sparse_fixture_is_infeasible_for_complete_recommendations() -> None:
    audit = _audit("V3-R12")

    assert audit.status == "infeasible"
    assert audit.feasible_outfit_count == 0
    assert any(value.startswith("missing_slots:") for value in audit.unmet_constraints)


def test_prohibited_feature_is_not_reported_as_a_missing_feature() -> None:
    audit = _audit("H-R04")

    assert "missing_feature:footwear:high_heels" not in audit.unmet_constraints


def test_large_wardrobe_missing_function_has_zero_capacity_without_cartesian_scan() -> None:
    case = next(case for case in load_quality_cases(CASES_PATH) if case.case_id == "V3-R12")
    case = replace(case, fixture="real_public", request="日常搭配", required_features=("nonexistent_function",))
    audit = audit_fixture_feasibility(case, load_fixture("real_public"))
    assert audit.status == "infeasible"
    assert audit.feasible_outfit_count == 0
    assert "missing_feature:nonexistent_function" in audit.unmet_constraints


def test_capped_count_matches_brute_force_for_small_random_inventories(monkeypatch) -> None:
    random = Random(184)
    base = load_fixture("commute")
    case = next(case for case in load_quality_cases(CASES_PATH) if case.case_id == "V3-R12")
    for _ in range(30):
        items = tuple(replace(item, features=tuple(feature for feature in ("custom_a", "custom_b")
                                                  if random.choice((True, False)))) for item in base.items)
        fixture = replace(base, items=items)
        requirements = tuple(feature for feature in ("custom_a", "custom_b") if random.choice((True, False)))
        current = replace(case, request="普通穿搭", required_features=requirements,
                          max_results=random.randint(1, 5))
        slot_requirement = FeatureRequirement(feature="custom_a", reason="test",
                                              slot=random.choice(("footwear", "outerwear", "top")),
                                              prohibited=random.choice((True, False)))
        monkeypatch.setattr("evals.fixture_feasibility.explicit_feature_requirements",
                            lambda _: (slot_requirement,))
        expected = set()
        for plan in _slot_plans(current):
            pools = [[item for item in items if infer_slot(item.item_type) == slot] for slot in plan]
            for selected in product(*pools):
                if _matches_requirements(selected, (slot_requirement, *tuple(
                        FeatureRequirement(feature=f, reason="test") for f in requirements))):
                    expected.add(tuple(sorted(item.item_id for item in selected)))
        actual = audit_fixture_feasibility(current, fixture)
        assert actual.feasible_outfit_count == min(len(expected), current.max_results)
