import io
import json

from PIL import Image
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.wardrobe_repository import list_items
from styleforge.services import wardrobe_item_service as service, personal_images
from styleforge.services.lookup_attributes import fuse, assess
from styleforge.orchestration.item_lookup import Facet


class Vision:
    model = "test-vision"

    def __init__(self):
        self.calls = 0

    def analyze_image(self, image, prompt):
        self.calls += 1
        assert image and "field_confidence" in prompt
        return dict(
            type="shirt",
            primary_color="white",
            material="silk",
            pattern="striped",
            confidence=0.94,
            field_confidence={"pattern": 0.91, "material": 0.98, "fit": None},
        )


def test_conflicts_and_uncertainty():
    attrs = Vision().analyze_image(b"1", "field_confidence")
    fields = fuse("黑色条纹上衣", "unknown", attrs)
    assert fields["color"]["status"] == "conflict"
    assert len(fields["pattern"]["evidence"]) == 2
    assert fields["material"]["status"] == "tentative"
    for exclude in (True, False):
        assert (
            assess(fields, Facet(field="color", value="black", source="黑色", exclude=exclude))
            == "unknown"
        )
    attrs["confidence"] = 0.3
    fields = fuse("black tee", "", attrs)
    assert fields["color"]["values"] == ["black"]
    assert fields["pattern"]["status"] == "tentative"
    assert (
        fuse("", "", dict(description="黑色上衣", primary_color="black", confidence=0.4))["color"][
            "status"
        ]
        == "tentative"
    )


def test_photo_lifecycle_and_migration(db_dsn, tmp_path, monkeypatch):
    monkeypatch.setattr(service, "embed_personal_items", lambda **kw: {})
    monkeypatch.setattr(personal_images, "embed_personal_items", lambda **kw: {})
    client = Vision()
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "PNG")
    args = dict(database_path=db_dsn, user_id="u", model_dir=tmp_path)
    photo = dict(artifact_root=tmp_path, image_bytes=buf.getvalue())
    created = service.create_photo_item(
        **args,
        **photo,
        item_type="top",
        name="black top",
        skip_embedding=True,
        vision_client=client,
    )
    uid = created["item_id"]
    fields = created["item"]["lookup_profile"]
    assert client.calls == 1 and fields["color"]["status"] == "conflict"
    assert fields["pattern"]["confidence"] == 0.91
    assert fields["pattern"]["status"] == "confirmed"
    assert fields["material"]["status"] == "tentative"
    with database_session(db_dsn) as c:
        from styleforge.services.item_lookup import grouped_lookup
        from styleforge.orchestration.item_lookup import Lookup

        items = list_items(c, "u")
        assert items[0].lookup_profile == fields
        exact, similar, _ = grouped_lookup(
            Lookup(
                category="top",
                facets=[Facet(field="color", value="black", source="黑色", exclude=False)],
            ),
            items,
            None,
            c,
        )
        assert not exact and similar[0]["conditions"][0]["status"] == "conflict"
        c.execute("ALTER TABLE catalog_items DROP COLUMN lookup_profile_json")
        c.execute("UPDATE schema_meta SET value='21' WHERE key='schema_version'")
    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        stored = c.execute(
            "SELECT lookup_profile_json FROM catalog_items WHERE item_id=%s", (uid,)
        ).fetchone()
        assert json.loads(stored[0])["fields"] == fields
    service.update_personal_item(**args, item_id=uid, name="white silk blouse")
    with database_session(db_dsn) as c:
        updated = list_items(c, "u")[0].lookup_profile
        assert updated["material"]["status"] == "confirmed"
        assert updated["color"]["status"] == "confirmed"
    personal_images.bind_personal_image(**args, **photo, item_id=uid)
    with database_session(db_dsn) as c:
        updated = list_items(c, "u")[0].lookup_profile
        assert "pattern" not in updated
        assert updated["material"]["source"] == "title"


def test_batch_attributes_are_not_double_counted():
    attrs = {
        "description": "白色衬衫",
        "primary_color": "white",
        "confidence": 0.5,
        "subtype": "shirt",
    }
    fields = fuse("白色衬衫", "white", attrs, ["shirt"])
    assert fields["color"]["status"] == "tentative"
    assert len(fields["color"]["evidence"]) == 1
