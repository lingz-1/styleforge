"""Rebuild the full Polyvore FashionCLIP index inside the workspace.

The original Garments2Look catalog (126,928 items) is present, but the
full-size embedding/index binaries are not. This script streams the read-only
images through the project's own FashionCLIP encoder and builds a local
IndexFlatIP for the latency experiment. Output never touches the dataset roots.

Run with D:\\anaconda\\envs\\style\\python.exe from the workspace root.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "apps" / "api"))

METADATA = ROOT / "polyvore_image_v1.0_2512.json"
IMAGE_ROOT = Path(r"E:\image.tar\image\images")
MODEL_DIR = ROOT / "artifacts" / "models"
OUT = ROOT / "artifacts" / "evaluation" / "supplement_v1" / "fashionclip_full_rebuild"
VECTORS = OUT / "embeddings.npy"
IDS = OUT / "item_ids.npy"
PROGRESS = OUT / "progress.json"
BATCH = 256


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def main() -> None:
    from styleforge.vision.fashion_clip import FashionClipEncoder

    OUT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    keys = sorted(metadata)
    if len(keys) != 126928:
        raise RuntimeError(f"unexpected catalog size: {len(keys)}")
    ids = np.asarray(keys, dtype="U64")
    if IDS.exists():
        if not np.array_equal(np.load(IDS), ids):
            raise RuntimeError("existing item_ids.npy does not match the catalog")
    else:
        np.save(IDS, ids)
    dims = 512
    done = 0
    if VECTORS.exists():
        old = np.load(VECTORS, mmap_mode="r")
        if old.shape != (len(keys), dims) or old.dtype != np.float32:
            raise RuntimeError(f"unexpected existing embedding shape: {old.shape} {old.dtype}")
        if PROGRESS.exists():
            done = int(json.loads(PROGRESS.read_text(encoding="utf-8"))["done"])
        if done < 0 or done > len(keys):
            raise RuntimeError(f"invalid progress: {done}")
        vectors = np.load(VECTORS, mmap_mode="r+")
        print(f"resuming at {done}/{len(keys)}", flush=True)
    else:
        vectors = np.lib.format.open_memmap(VECTORS, mode="w+", dtype=np.float32, shape=(len(keys), dims))
        done = 0

    started = time.perf_counter()
    if done < len(keys):
        encoder = FashionClipEncoder(MODEL_DIR, device="cuda", precision="float16")
        for start in range(done, len(keys), BATCH):
            end = min(start + BATCH, len(keys))
            images = []
            for key in keys[start:end]:
                entry = metadata[key]
                filename = entry["images"]["product"]["full"][0]
                path = IMAGE_ROOT / entry.get("gender", "women") / entry["type"] / filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            encoded = encoder.encode_images(images, batch_size=64)
            if encoded.shape != (end - start, dims) or encoded.dtype != np.float32:
                raise RuntimeError(f"unexpected encoder output: {encoded.shape} {encoded.dtype}")
            vectors[start:end] = encoded
            vectors.flush()
            done = end
            write_json(PROGRESS, {"done": done, "total": len(keys), "elapsed_s": round(time.perf_counter() - started, 2)})
            print(f"encoded {done}/{len(keys)} elapsed={time.perf_counter() - started:.1f}s", flush=True)

    norms = np.linalg.norm(np.asarray(vectors[: min(done, 1024)]), axis=1)
    if not np.allclose(norms, 1.0, atol=2e-3):
        raise RuntimeError(f"embeddings are not normalized: {norms.min()}..{norms.max()}")
    del vectors
    build_started = time.perf_counter()
    import faiss

    faiss.omp_set_num_threads(1)
    index = faiss.IndexFlatIP(dims)
    vectors_ro = np.load(VECTORS, mmap_mode="r")
    for start in range(0, done, 8192):
        index.add(np.ascontiguousarray(vectors_ro[start : min(start + 8192, done)]))
    if index.ntotal != len(keys):
        raise RuntimeError(f"index count mismatch: {index.ntotal}")
    index_path = OUT / "fashionclip.index"
    faiss.write_index(index, str(index_path))
    manifest = {
        "schema_version": "supplement_faiss_full_rebuild_v1",
        "status": "completed",
        "source": "workspace-local rebuild from polyvore_image_v1.0_2512.json and read-only images",
        "catalog_item_count": len(keys),
        "dimension": dims,
        "metric": "inner_product",
        "index_type": "IndexFlatIP",
        "encoder_model": "FashionCLIP local artifacts/models",
        "encoder_precision": "float16",
        "encode_build_seconds": round(time.perf_counter() - started, 3),
        "index_build_seconds": round(time.perf_counter() - build_started, 3),
        "metadata_sha256": sha256(METADATA),
        "vectors_sha256": sha256(VECTORS),
        "item_ids_sha256": sha256(IDS),
        "index_sha256": sha256(index_path),
        "index_bytes": index_path.stat().st_size,
    }
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
