from __future__ import annotations

from evals.benchmark_v1.validate_specs import validate_specs


def test_benchmark_v1_p0_specifications_are_internally_consistent() -> None:
    result = validate_specs()

    assert result == {
        "benchmark_version": "1.0",
        "task_count": 6,
        "case_count": 240,
        "dialogue_pattern_count": 12,
        "split_counts": {
            "development": 48,
            "calibration_selection": 48,
            "locked_test": 144,
        },
        "status": "p0_specifications_valid",
    }
