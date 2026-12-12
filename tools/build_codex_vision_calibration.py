"""Build blinded contact sheets for Codex-vs-Gemini clothing calibration."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_complete.json"
IMAGE_ROOT = Path(r"E:\01-style-dataset\p-outfit\images")
OUTPUT_DIR = ROOT / "artifacts/evaluation/codex_vision_calibration_24"
SEED = 20261110
SAMPLE_SIZE = 24
SHEET_SIZE = 6


def _select(entries: list[dict], size: int) -> list[dict]:
    rng = random.Random(SEED)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        by_type[str(entry["item_type"] or "other")].append(entry)
    for values in by_type.values():
        rng.shuffle(values)
    groups = sorted(by_type, key=lambda key: (-len(by_type[key]), key))
    selected: list[dict] = []
    while len(selected) < size:
        progressed = False
        for group in groups:
            if by_type[group] and len(selected) < size:
                selected.append(by_type[group].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _sheet(items: list[dict], target: Path) -> None:
    columns, rows = 3, 2
    cell_w, cell_h = 512, 512
    canvas = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=28)
    for index, item in enumerate(items):
        left = (index % columns) * cell_w
        top = (index // columns) * cell_h
        with Image.open(item["absolute_path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((480, 450), Image.Resampling.LANCZOS)
            x = left + (cell_w - image.width) // 2
            y = top + 44 + (450 - image.height) // 2
            canvas.paste(image, (x, y))
        draw.rectangle((left, top, left + cell_w, top + 44), fill="white")
        draw.text((12 + left, 8 + top), item["code"], fill="black", font=font)
    canvas.save(target, format="PNG", optimize=True)


def main() -> None:
    payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    entries = []
    for item_id, entry in payload["items"].items():
        if entry.get("status") != "completed" or not entry.get("attributes"):
            continue
        relative_path = str(entry.get("relative_image_path") or "")
        absolute_path = (IMAGE_ROOT / relative_path).resolve()
        if not absolute_path.is_relative_to(IMAGE_ROOT.resolve()) or not absolute_path.is_file():
            continue
        entries.append(
            {
                "item_id": item_id,
                "item_type": str(entry.get("item_type") or "other"),
                "relative_image_path": relative_path,
                "absolute_path": absolute_path,
                "reference_attributes": entry["attributes"],
            }
        )
    selected = _select(entries, SAMPLE_SIZE)
    if len(selected) != SAMPLE_SIZE:
        raise RuntimeError(f"Expected {SAMPLE_SIZE} calibration items, found {len(selected)}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_items = []
    for index, item in enumerate(selected, start=1):
        item["code"] = f"C{index:02d}"
        manifest_items.append(
            {
                "code": item["code"],
                "item_id": item["item_id"],
                "item_type": item["item_type"],
                "relative_image_path": item["relative_image_path"],
                "reference_attributes": item["reference_attributes"],
            }
        )
    for offset in range(0, SAMPLE_SIZE, SHEET_SIZE):
        number = offset // SHEET_SIZE + 1
        _sheet(selected[offset : offset + SHEET_SIZE], OUTPUT_DIR / f"sheet_{number}.png")
    manifest = {
        "schema_version": "styleforge.codex-vision-calibration.v1",
        "seed": SEED,
        "sample_size": SAMPLE_SIZE,
        "items": manifest_items,
    }
    (OUTPUT_DIR / "reference_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"calibration_items={SAMPLE_SIZE}")
    print(f"category_counts={dict(sorted(Counter(item['item_type'] for item in selected).items()))}")
    print(f"output_dir={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
