from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
from styleforge.vision.fashion_clip import shared_fashion_clip_encoder

OUT = Path("artifacts/evaluation/complex_wardrobe")
DATA = json.loads(Path("evals/fixtures/public_wardrobe.json").read_text("utf8"))
ITEMS = DATA["items"]
IDS = [i["dataset_item_id"] for i in ITEMS]
VISION = json.loads(
    Path("artifacts/evaluation/public/public_wardrobe_vision.json").read_text("utf8")
)["items"]


def encode():
    OUT.mkdir(exist_ok=True, parents=True)
    encoder = shared_fashion_clip_encoder(
        Path("artifacts/models"), device="cpu", precision="float32"
    )
    batches = []
    for n in range(0, len(ITEMS), 24):
        images = []
        for i in ITEMS[n : n + 24]:
            path = Path(DATA["image_root"]) / i["relative_image_path"]
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == i["image_sha256"]
                == VISION[i["dataset_item_id"]]["image_sha256"]
            ), path
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        batches.append(encoder.encode_images(images))
        print(n + len(images), flush=True)
    np.savez(OUT / "vectors.npz", ids=IDS, vectors=np.vstack(batches))


if __name__ == "__main__":
    encode()
