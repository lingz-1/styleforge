"""Race and rollback coverage for immutable personal photo revisions."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Lock

import pytest

from styleforge.common.errors import StyleForgeError
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session
from styleforge.repositories.wardrobe_import_repository import personal_image_root
from styleforge.repositories.wardrobe_repository import add_items, list_items
from styleforge.services import personal_embeddings, personal_images
from styleforge.services.wardrobe_item_service import update_personal_item
from tests.test_personal_embedding_lifecycle import _FakeEncoder, _create_pending, _photo_bytes


@pytest.fixture
def photo(db_dsn, tmp_path, monkeypatch):
    encoder = _FakeEncoder()
    encoder.inference_lock = Lock()
    monkeypatch.setattr(personal_embeddings, "shared_fashion_clip_encoder", lambda *a, **k: encoder)
    uid = _create_pending(db_dsn, tmp_path, "u", (1, 2, 3))
    args = dict(database_path=db_dsn, model_dir=tmp_path / "models")
    personal_embeddings.embed_personal_items(item_ids=[uid], **args)
    return dict(**args, item_id=uid, user_id="u", artifact_root=tmp_path)


def state(photo):
    with database_session(photo["database_path"]) as c:
        return dict(c.execute(
            """SELECT c.image_revision, c.relative_image_path, c.embedding_status,
                      c.attributes_json, c.lookup_profile_json, e.input_fingerprint
               FROM catalog_items c LEFT JOIN personal_item_embeddings e USING(item_id)
               WHERE c.item_id=%s""",
            (photo["item_id"],)
        ).fetchone())


def test_corrupt_photo_and_transaction_failure_preserve_current_image(photo, monkeypatch):
    before = state(photo)
    root = personal_image_root(photo["artifact_root"], "u")
    path = root / before["relative_image_path"]
    original = path.read_bytes()
    with pytest.raises(OSError):
        personal_images.bind_personal_image(**photo, image_bytes=b"invalid jpeg")
    assert state(photo) == before

    def fail(*args):
        raise RuntimeError("profile unavailable")

    monkeypatch.setattr("styleforge.repositories.lookup_profile.refresh_profiles", fail)
    with pytest.raises(RuntimeError, match="profile unavailable"):
        personal_images.bind_personal_image(**photo, image_bytes=_photo_bytes((90, 80, 70)))
    assert state(photo) == before
    assert path.read_bytes() == original
    assert list(root.glob("*.jpg")) == [path]


@pytest.mark.parametrize("public", [True, False])
def test_wardrobe_reference_does_not_grant_edit_rights(photo, public):
    with database_session(photo["database_path"]) as c:
        item = list_items(c, photo["user_id"])[0]
        if public:
            item = replace(item, item_id="shared-product", source="catalog")
            upsert_items(c, [item], "fixture")
        add_items(c, "viewer", [item.item_id])
    probe = {**photo, "item_id": item.item_id}
    before = state(probe)
    with pytest.raises(ValueError, match="not found"):
        update_personal_item(
            database_path=photo["database_path"], model_dir=photo["model_dir"],
            item_id=item.item_id, user_id="viewer", name="unauthorized edit",
        )
    assert state(probe) == before


def test_late_vision_response_cannot_replace_newer_photo(photo, monkeypatch):
    started, release = Event(), Event()
    red = _photo_bytes((200, 10, 10))
    blue = _photo_bytes((15, 20, 250))

    def analyze(_client, image):
        if image == red:
            started.set()
            assert release.wait(10)
        return {"vision_analysis": {"attributes": {"primary_color": "red" if image == red else "blue"}}}

    monkeypatch.setattr("styleforge.services.photo_attributes.analyze_photo", analyze)
    with ThreadPoolExecutor(1) as workers:
        stalled = workers.submit(personal_images.bind_personal_image, **photo, image_bytes=red)
        try:
            assert started.wait(10)
            result = personal_images.bind_personal_image(**photo, image_bytes=blue)
        finally:
            release.set()
        with pytest.raises(StyleForgeError) as conflict:
            stalled.result()
    assert conflict.value.status_code == 409
    current = state(photo)
    assert current["relative_image_path"] == result["relative_image_path"]
    assert current["image_revision"] == 1
    assert json.loads(current["attributes_json"])["vision_analysis"]["attributes"]["primary_color"] == "blue"
    assert current["embedding_status"] == "ready"
    root = personal_image_root(photo["artifact_root"], "u")
    assert list(root.glob("*.jpg")) == [root / result["relative_image_path"]]


@pytest.mark.parametrize("failure", [False, True])
def test_expired_embedding_never_overwrites_new_revision(photo, monkeypatch, failure):
    started, release = Event(), Event()
    original = personal_embeddings._encode_rows

    def delayed(runtime, rows, **kwargs):
        result = original(runtime, rows, **kwargs)
        if rows[0]["image_revision"] == 0:
            started.set()
            assert release.wait(10)
            if failure:
                raise RuntimeError("old encoder failed")
        return result

    # Independent workers can hold different inference locks.
    def factory(*args, **kwargs):
        model = _FakeEncoder()
        model.inference_lock = Lock()
        return model

    monkeypatch.setattr(personal_embeddings, "shared_fashion_clip_encoder", factory)
    monkeypatch.setattr(personal_embeddings, "_encode_rows", delayed)
    with ThreadPoolExecutor(1) as workers:
        old = workers.submit(
            personal_embeddings.embed_personal_items,
            database_path=photo["database_path"],
            model_dir=photo["model_dir"],
            item_ids=[photo["item_id"]],
        )
        try:
            assert started.wait(10)
            personal_images.bind_personal_image(**photo, image_bytes=_photo_bytes((5, 250, 5)))
            latest = state(photo)
        finally:
            release.set()
        if failure:
            with pytest.raises(RuntimeError, match="old encoder failed"):
                old.result()
        else:
            assert old.result()["stale_items"] == 1
            assert old.result()["embedded_items"] == 0
    assert state(photo) == latest
    assert latest["embedding_status"] == "ready"
