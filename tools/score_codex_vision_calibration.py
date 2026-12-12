"""Score blinded Codex clothing attributes against the frozen Gemini cache."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps/api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from styleforge.vision.clothing_analysis import map_ai_type_to_item_fields  # noqa: E402

CALIBRATION_DIR = ROOT / "artifacts/evaluation/codex_vision_calibration_24"
REFERENCE_PATH = CALIBRATION_DIR / "reference_manifest.json"
PREDICTION_PATH = CALIBRATION_DIR / "codex_predictions.json"
REPORT_PATH = CALIBRATION_DIR / "agreement_report.json"

OBJECTIVE_FIELDS = ("item_type", "primary_color", "pattern")
DETAIL_FIELDS = (
    "material",
    "fit",
    "silhouette",
    "neckline",
    "collar",
    "sleeve_length",
    "length",
)
SUBJECTIVE_FIELDS = ("formality",)
LIST_FIELDS = ("colors", "style", "season", "occasion", "features")
UNKNOWN = {"", "unknown", "none", "null"}


def _norm(value: object) -> str:
    return str(value or "").strip().casefold().replace("_", "-")


def _known(value: object) -> bool:
    return _norm(value) not in UNKNOWN


def _scalar_match(field: str, reference: dict, prediction: dict) -> bool:
    ref = _norm(reference.get(field))
    pred = _norm(prediction.get(field))
    if field == "primary_color":
        ref_colors = {_norm(value) for value in reference.get("colors") or []}
        pred_colors = {_norm(value) for value in prediction.get("colors") or []}
        return ref == pred or ref in pred_colors or pred in ref_colors
    return ref == pred


def _jaccard(left: object, right: object) -> float:
    a = {_norm(value) for value in left or [] if _known(value)}
    b = {_norm(value) for value in right or [] if _known(value)}
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> None:
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    predictions = json.loads(PREDICTION_PATH.read_text(encoding="utf-8"))["items"]
    by_field: dict[str, list[bool]] = defaultdict(list)
    list_scores: dict[str, list[float]] = defaultdict(list)
    rows = []
    for item in reference["items"]:
        code = item["code"]
        ref = item["reference_attributes"]
        pred = dict(predictions[code])
        pred["item_type"] = map_ai_type_to_item_fields(
            str(pred.get("raw_vision_type") or ""), str(pred.get("subtype") or "")
        )[0]
        comparisons = {}
        for field in OBJECTIVE_FIELDS + DETAIL_FIELDS + SUBJECTIVE_FIELDS:
            if not _known(ref.get(field)):
                continue
            matched = _scalar_match(field, ref, pred)
            by_field[field].append(matched)
            comparisons[field] = {
                "reference": ref.get(field),
                "prediction": pred.get(field),
                "match": matched,
            }
        row_lists = {}
        for field in LIST_FIELDS:
            score = _jaccard(ref.get(field), pred.get(field))
            list_scores[field].append(score)
            row_lists[field] = round(score, 4)
        rows.append(
            {
                "code": code,
                "item_id": item["item_id"],
                "scalar": comparisons,
                "list_jaccard": row_lists,
            }
        )

    def group_accuracy(fields: tuple[str, ...]) -> dict:
        values = [matched for field in fields for matched in by_field[field]]
        return {
            "matched": sum(values),
            "scored": len(values),
            "accuracy": round(mean(values), 4) if values else None,
        }

    report = {
        "schema_version": "styleforge.codex-vision-agreement.v1",
        "sample_size": len(rows),
        "reference": "frozen Gemini 2.5 Flash visual cache",
        "scalar_groups": {
            "objective": group_accuracy(OBJECTIVE_FIELDS),
            "detail": group_accuracy(DETAIL_FIELDS),
            "subjective": group_accuracy(SUBJECTIVE_FIELDS),
        },
        "scalar_by_field": {
            field: {
                "matched": sum(values),
                "scored": len(values),
                "accuracy": round(mean(values), 4) if values else None,
            }
            for field, values in sorted(by_field.items())
        },
        "list_jaccard": {
            field: round(mean(values), 4)
            for field, values in sorted(list_scores.items())
        },
        "rows": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, ensure_ascii=False, indent=2))
    print("objective_mismatches=")
    for row in rows:
        mismatches = {
            field: values
            for field, values in row["scalar"].items()
            if field in OBJECTIVE_FIELDS and not values["match"]
        }
        if mismatches:
            print(json.dumps({"code": row["code"], "mismatches": mismatches}, ensure_ascii=False))


if __name__ == "__main__":
    main()
