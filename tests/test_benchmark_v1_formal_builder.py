from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "evals" / "benchmark_v1" / "formal" / "build_formal.py"


def _module():
    spec = importlib.util.spec_from_file_location("styleforge_formal_builder", BUILDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formal_builder_constructs_frozen_distribution_and_unique_requests() -> None:
    outputs = _module().build()
    import json

    manifest = json.loads(outputs[_module().MANIFEST])
    cases = manifest["cases"]
    assert len(cases) == 240
    assert Counter(case["task_type"] for case in cases) == {
        "outfit_recommend": 60,
        "outfit_modify": 50,
        "style_advice": 35,
        "item_advice": 35,
        "wardrobe_compatibility": 30,
        "wardrobe_gap": 30,
    }
    messages = ["".join(case["conversation"]["initial_user_message"].split()) for case in cases]
    assert len(set(messages)) == 240


def test_formal_builder_selects_36_non_test_calibration_cases() -> None:
    module = _module()
    import json

    payload = json.loads(module.build()[module.CALIBRATION_JSON])
    entries = payload["entries"]
    assert len(entries) == 36
    assert Counter(entry["task_type"] for entry in entries) == {
        task: 6 for task in module.TASK_PREFIX
    }
    assert Counter(entry["source_split"] for entry in entries) == {
        "development": 18,
        "calibration_selection": 18,
    }
    assert all(entry["source_split"] != "locked_test" for entry in entries)
    manifest = json.loads(module.build()[module.MANIFEST])
    cases = {case["case_id"]: case for case in manifest["cases"]}
    assert set(cases[entry["case_id"]]["complexity"] for entry in entries) == {
        "simple",
        "medium",
        "hard",
    }
    assert set(cases[entry["case_id"]]["interaction_type"] for entry in entries) == {
        "single_turn",
        "multi_turn",
        "business_resume",
        "edge_case",
    }


def test_formal_builder_reserves_18_balanced_second_rater_cases() -> None:
    module = _module()
    import json

    payload = json.loads(module.build()[module.SECOND_RATER_JSON])
    entries = payload["entries"]
    assert len(entries) == 18
    assert Counter(entry["task_type"] for entry in entries) == {
        task: 3 for task in module.TASK_PREFIX
    }
