from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "artifacts/evaluation/codex_vision_full387"
PREDICTIONS_DIR = WORK_DIR / "predictions"
MANIFEST_PATH = WORK_DIR / "work_manifest.json"
LEGACY_PATH = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_complete.json"
SUPPLEMENT_PATH = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_codex387.json"
HYBRID_PATH = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_hybrid570.json"
REPORT_PATH = WORK_DIR / "validation_report.json"
IMAGE_ROOT = Path(r"E:\01-style-dataset\p-outfit\images")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = _load(MANIFEST_PATH)
    legacy = _load(LEGACY_PATH)
    supplement = _load(SUPPLEMENT_PATH)
    hybrid = _load(HYBRID_PATH)

    manifest_rows = manifest["items"]
    manifest_codes = {row["code"] for row in manifest_rows}
    manifest_ids = {str(row["item_id"]) for row in manifest_rows}
    legacy_ids = set(legacy["items"])
    supplement_ids = set(supplement["items"])
    hybrid_ids = set(hybrid["items"])
    expected_ids = legacy_ids | manifest_ids

    batch_files = sorted(PREDICTIONS_DIR.glob("batch_*.json"))
    batch_codes: set[str] = set()
    duplicate_batch_codes: list[str] = []
    batch_item_count = 0
    for path in batch_files:
        payload = _load(path)
        for code in payload["items"]:
            if code in batch_codes:
                duplicate_batch_codes.append(code)
            batch_codes.add(code)
            batch_item_count += 1

    missing_images: list[str] = []
    invalid_hashes: list[str] = []
    incomplete_items: list[str] = []
    error_items: list[str] = []
    for item_id, record in hybrid["items"].items():
        if record.get("status") != "completed":
            incomplete_items.append(item_id)
        if record.get("error_code") or record.get("error_message"):
            error_items.append(item_id)
        image_path = IMAGE_ROOT / record["relative_image_path"]
        if not image_path.is_file():
            missing_images.append(item_id)
            continue
        if _sha256(image_path) != record.get("image_sha256"):
            invalid_hashes.append(item_id)

    checks = {
        "manifest_item_count_387": len(manifest_rows) == 387,
        "manifest_codes_unique_387": len(manifest_codes) == 387,
        "manifest_ids_unique_387": len(manifest_ids) == 387,
        "legacy_item_count_183": len(legacy_ids) == 183,
        "legacy_manifest_disjoint": not (legacy_ids & manifest_ids),
        "expected_union_570": len(expected_ids) == 570,
        "batch_file_count_17": len(batch_files) == 17,
        "batch_item_count_387": batch_item_count == 387,
        "batch_codes_exact_manifest": batch_codes == manifest_codes,
        "batch_codes_no_duplicates": not duplicate_batch_codes,
        "supplement_ids_exact_manifest": supplement_ids == manifest_ids,
        "hybrid_ids_exact_union": hybrid_ids == expected_ids,
        "hybrid_item_count_570": len(hybrid_ids) == 570,
        "all_status_completed": not incomplete_items,
        "all_errors_empty": not error_items,
        "all_images_present": not missing_images,
        "all_image_hashes_match": not invalid_hashes,
        "summary_target_570": hybrid.get("summary", {}).get("target") == 570,
        "summary_remaining_0": hybrid.get("summary", {}).get("remaining") == 0,
        "summary_available_results_570": hybrid.get("summary", {}).get("available_results") == 570,
        "summary_codex_completed_387": hybrid.get("summary", {}).get("codex_completed") == 387,
        "summary_gemini_completed_183": hybrid.get("summary", {}).get("gemini_completed") == 183,
    }
    report = {
        "schema_version": "styleforge.codex-vision-validation.v1",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "legacy": len(legacy_ids),
            "codex": len(supplement_ids),
            "hybrid": len(hybrid_ids),
            "batch_files": len(batch_files),
            "batch_items": batch_item_count,
        },
        "failures": {
            "duplicate_batch_codes": sorted(duplicate_batch_codes),
            "incomplete_items": sorted(incomplete_items),
            "error_items": sorted(error_items),
            "missing_images": sorted(missing_images),
            "invalid_hashes": sorted(invalid_hashes),
        },
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
