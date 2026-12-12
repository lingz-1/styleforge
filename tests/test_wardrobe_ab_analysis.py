from __future__ import annotations

import pytest

from evals.analysis.analyze_wardrobe_ab import analyze_reports


def _result(
    case_id: str,
    *,
    top1: float,
    mean_at_3: float,
    pass_at_3: bool,
    diversity: float,
    duration_ms: float,
    calls: int,
) -> dict:
    return {
        "id": case_id,
        "duration_ms": duration_ms,
        "generation_llm_usage": {"logical_calls": calls},
        "outfit_quality": {
            "top1": top1,
            "mean_at_3": mean_at_3,
            "pass_at_3": pass_at_3,
            "diversity_at_3": diversity,
        },
    }


def _report(*results: dict) -> dict:
    return {"results": list(results)}


def test_analyze_reports_keeps_repeats_and_cases_separate() -> None:
    controls = [
        _report(
            _result(
                "a", top1=60, mean_at_3=58, pass_at_3=False,
                diversity=0.6, duration_ms=1000, calls=8,
            ),
            _result(
                "b", top1=70, mean_at_3=68, pass_at_3=True,
                diversity=0.7, duration_ms=1200, calls=9,
            ),
        ),
        _report(
            _result(
                "a", top1=62, mean_at_3=60, pass_at_3=False,
                diversity=0.65, duration_ms=1100, calls=8,
            ),
            _result(
                "b", top1=68, mean_at_3=66, pass_at_3=False,
                diversity=0.72, duration_ms=1300, calls=10,
            ),
        ),
    ]
    visions = [
        _report(
            _result(
                "a", top1=65, mean_at_3=63, pass_at_3=True,
                diversity=0.7, duration_ms=900, calls=7,
            ),
            _result(
                "b", top1=69, mean_at_3=69, pass_at_3=True,
                diversity=0.75, duration_ms=1100, calls=9,
            ),
        ),
        _report(
            _result(
                "a", top1=64, mean_at_3=62, pass_at_3=False,
                diversity=0.68, duration_ms=1000, calls=8,
            ),
            _result(
                "b", top1=72, mean_at_3=70, pass_at_3=True,
                diversity=0.8, duration_ms=1150, calls=9,
            ),
        ),
    ]

    analysis = analyze_reports(controls, visions)

    assert analysis["repeat_count"] == 2
    assert analysis["case_count"] == 2
    assert analysis["observation_count"] == 4
    assert analysis["paired_observation_delta"]["top1"]["mean"] == 2.5
    assert analysis["paired_observation_delta"]["top1"]["vision_higher_count"] == 3
    assert analysis["paired_observation_delta"]["top1"]["vision_lower_count"] == 1
    case_a = next(row for row in analysis["per_case"] if row["case_id"] == "a")
    assert case_a["metrics"]["top1"]["paired_delta"]["mean"] == 3.5
    assert analysis["paired_case_mean_delta"]["top1"]["count"] == 2


def test_analyze_reports_rejects_mismatched_case_sets() -> None:
    control = _report(
        _result(
            "a", top1=60, mean_at_3=58, pass_at_3=False,
            diversity=0.6, duration_ms=1000, calls=8,
        )
    )
    vision = _report(
        _result(
            "b", top1=61, mean_at_3=59, pass_at_3=False,
            diversity=0.6, duration_ms=1000, calls=8,
        )
    )

    with pytest.raises(ValueError, match="mismatched"):
        analyze_reports([control], [vision])
