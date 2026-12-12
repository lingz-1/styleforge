"""Prepare deterministic blinded contact-sheet batches for missing P-Outfit items."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps/api"
for value in (ROOT, API_ROOT):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from evals.runners.enrich_p_outfit_vision import load_tasks  # noqa: E402


CASES_PATH = ROOT / "evals/cases/p_outfit_current_v2.json"
GEMINI_CACHE = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_complete.json"
IMAGE_ROOT = Path(r"E:\01-style-dataset\p-outfit\images")
OUTPUT_DIR = ROOT / "artifacts/evaluation/codex_vision_full387"
BATCH_SIZE = 24
SHEET_SIZE = 6
SEED = 20261110


def _stratified(tasks: list, seed: int) -> list:
    rng = random.Random(seed)
    groups: dict[str, list] = defaultdict(list)
    for task in tasks:
        groups[task.item_type or "other"].append(task)
    for values in groups.values():
        rng.shuffle(values)
    names = sorted(groups, key=lambda name: (-len(groups[name]), name))
    ordered = []
    while True:
        progressed = False
        for name in names:
            if groups[name]:
                ordered.append(groups[name].pop())
                progressed = True
        if not progressed:
            return ordered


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
    completed = json.loads(GEMINI_CACHE.read_text(encoding="utf-8"))["items"]
    completed_ids = {
        item_id
        for item_id, entry in completed.items()
        if entry.get("status") == "completed" and entry.get("attributes")
    }
    all_tasks = load_tasks(CASES_PATH, IMAGE_ROOT)
    missing = [task for task in all_tasks if task.item_id not in completed_ids]
    ordered = _stratified(missing, SEED)
    if len(all_tasks) != 570 or len(completed_ids) != 183 or len(ordered) != 387:
        raise RuntimeError(
            f"Unexpected coverage: all={len(all_tasks)} completed={len(completed_ids)} "
            f"missing={len(ordered)}"
        )

    sheets_dir = OUTPUT_DIR / "sheets"
    predictions_dir = OUTPUT_DIR / "predictions"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    manifest_items = []
    for index, task in enumerate(ordered, start=1):
        batch = (index - 1) // BATCH_SIZE + 1
        within_batch = (index - 1) % BATCH_SIZE
        sheet = within_batch // SHEET_SIZE + 1
        manifest_items.append(
            {
                "code": f"V{index:03d}",
                "batch": batch,
                "sheet": sheet,
                "item_id": task.item_id,
                "item_type": task.item_type,
                "source_color": task.color,
                "source_name": task.source_name,
                "source_description": task.source_description,
                "relative_image_path": task.relative_path,
                "absolute_path": str(task.absolute_path),
            }
        )
    batch_count = (len(manifest_items) + BATCH_SIZE - 1) // BATCH_SIZE
    for batch in range(1, batch_count + 1):
        batch_items = [item for item in manifest_items if item["batch"] == batch]
        for sheet in range(1, (len(batch_items) + SHEET_SIZE - 1) // SHEET_SIZE + 1):
            sheet_items = [item for item in batch_items if item["sheet"] == sheet]
            target = sheets_dir / f"batch_{batch:02d}_sheet_{sheet:02d}.png"
            _sheet(sheet_items, target)
    manifest = {
        "schema_version": "styleforge.codex-vision-work.v1",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "sheet_size": SHEET_SIZE,
        "all_items": len(all_tasks),
        "gemini_completed": len(completed_ids),
        "missing_items": len(manifest_items),
        "batch_count": batch_count,
        "items": manifest_items,
    }
    (OUTPUT_DIR / "work_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"missing_items={len(manifest_items)} batches={batch_count}")
    print(f"category_counts={dict(sorted(Counter(task.item_type for task in ordered).items()))}")
    print(f"output_dir={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
