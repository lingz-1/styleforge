"""Aggregate repeated paired wardrobe-quality A/B reports.

Each control report is paired with the vision report from the same repetition.
The analysis reports observation-level variance and per-case mean deltas
separately so repeated runs of one case are not presented as independent cases.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


MetricExtractor = Callable[[dict[str, Any]], float | None]


def _nested_number(result: dict[str, Any], *keys: str) -> float | None:
    value: Any = result
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


METRICS: dict[str, MetricExtractor] = {
    "top1": lambda result: _nested_number(result, "outfit_quality", "top1"),
    "mean_at_3": lambda result: _nested_number(
        result, "outfit_quality", "mean_at_3"
    ),
    "pass_at_3": lambda result: _nested_number(
        result, "outfit_quality", "pass_at_3"
    ),
    "diversity_at_3": lambda result: _nested_number(
        result, "outfit_quality", "diversity_at_3"
    ),
    "duration_ms": lambda result: _nested_number(result, "duration_ms"),
    "generation_llm_calls": lambda result: _nested_number(
        result, "generation_llm_usage", "logical_calls"
    ),
}


def _summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 4) if values else None,
        "stddev": round(statistics.stdev(values), 4) if len(values) >= 2 else None,
        "minimum": round(min(values), 4) if values else None,
        "maximum": round(max(values), 4) if values else None,
    }


def _delta_summary(values: list[float]) -> dict[str, float | int | None]:
    tolerance = 1e-9
    return {
        **_summary(values),
        "vision_higher_count": sum(value > tolerance for value in values),
        "tied_count": sum(abs(value) <= tolerance for value in values),
        "vision_lower_count": sum(value < -tolerance for value in values),
    }


def _result_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    results = report.get("results")
    if not isinstance(results, list):
        raise ValueError("report.results must be a list")
    mapped = {str(result.get("id")): result for result in results if result.get("id")}
    if len(mapped) != len(results):
        raise ValueError("report contains missing or duplicate case ids")
    return mapped


def analyze_reports(
    control_reports: list[dict[str, Any]],
    vision_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    if not control_reports or len(control_reports) != len(vision_reports):
        raise ValueError("control and vision reports must have the same non-zero count")

    observations: list[dict[str, Any]] = []
    expected_ids: set[str] | None = None
    for repeat_index, (control_report, vision_report) in enumerate(
        zip(control_reports, vision_reports, strict=True),
        1,
    ):
        control = _result_map(control_report)
        vision = _result_map(vision_report)
        if set(control) != set(vision):
            raise ValueError(f"repeat {repeat_index} has mismatched control/vision cases")
        if expected_ids is None:
            expected_ids = set(control)
        elif set(control) != expected_ids:
            raise ValueError(f"repeat {repeat_index} uses a different case set")
        for case_id in sorted(control):
            control_metrics = {
                key: extractor(control[case_id]) for key, extractor in METRICS.items()
            }
            vision_metrics = {
                key: extractor(vision[case_id]) for key, extractor in METRICS.items()
            }
            deltas = {
                key: (
                    None
                    if control_metrics[key] is None or vision_metrics[key] is None
                    else vision_metrics[key] - control_metrics[key]
                )
                for key in METRICS
            }
            observations.append(
                {
                    "repeat": repeat_index,
                    "case_id": case_id,
                    "control": control_metrics,
                    "vision": vision_metrics,
                    "delta_vision_minus_control": deltas,
                }
            )

    arm_summary: dict[str, dict[str, Any]] = {"control": {}, "vision": {}}
    paired_observation_delta: dict[str, Any] = {}
    for metric in METRICS:
        for arm in ("control", "vision"):
            values = [
                observation[arm][metric]
                for observation in observations
                if observation[arm][metric] is not None
            ]
            arm_summary[arm][metric] = _summary(values)
        deltas = [
            observation["delta_vision_minus_control"][metric]
            for observation in observations
            if observation["delta_vision_minus_control"][metric] is not None
        ]
        paired_observation_delta[metric] = _delta_summary(deltas)

    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for observation in observations:
        by_case[observation["case_id"]].append(observation)

    per_case: list[dict[str, Any]] = []
    for case_id, case_observations in sorted(by_case.items()):
        metric_rows: dict[str, Any] = {}
        for metric in METRICS:
            control_values = [
                row["control"][metric]
                for row in case_observations
                if row["control"][metric] is not None
            ]
            vision_values = [
                row["vision"][metric]
                for row in case_observations
                if row["vision"][metric] is not None
            ]
            paired_deltas = [
                row["delta_vision_minus_control"][metric]
                for row in case_observations
                if row["delta_vision_minus_control"][metric] is not None
            ]
            metric_rows[metric] = {
                "control": _summary(control_values),
                "vision": _summary(vision_values),
                "paired_delta": _delta_summary(paired_deltas),
            }
        per_case.append({"case_id": case_id, "metrics": metric_rows})

    case_mean_deltas: dict[str, Any] = {}
    for metric in METRICS:
        means = [
            case["metrics"][metric]["paired_delta"]["mean"]
            for case in per_case
            if case["metrics"][metric]["paired_delta"]["mean"] is not None
        ]
        case_mean_deltas[metric] = _delta_summary(means)

    return {
        "schema_version": "styleforge.wardrobe-ab-analysis.v1",
        "repeat_count": len(control_reports),
        "case_count": len(expected_ids or set()),
        "observation_count": len(observations),
        "delta_direction": "vision_minus_control",
        "arm_summary": arm_summary,
        "paired_observation_delta": paired_observation_delta,
        "paired_case_mean_delta": case_mean_deltas,
        "per_case": per_case,
        "observations": observations,
        "limitations": [
            "Repeated observations of one case are not independent cases.",
            "Case-mean deltas are descriptive when the number of cases is small.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="append", type=Path, required=True)
    parser.add_argument("--vision", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    control_reports = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.control
    ]
    vision_reports = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.vision
    ]
    analysis = analyze_reports(control_reports, vision_reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
