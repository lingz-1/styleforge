"""Behavior events must never read another user's private catalog attributes."""

import pytest

from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.interaction_event_repository import record_event
from styleforge.repositories.preference_evidence_repository import add_evidence, list_evidence
from styleforge.services.memory_evidence import record_and_fold
from tests.helpers import make_item
from tests.test_memory_api import _client


@pytest.fixture()
def item_dsn(db_dsn):
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        upsert_items(conn, [
            make_item("public", "coat", color="white"),
            make_item("second", "coat", color="blue"),
            make_item("third", "coat", color="grey"),
            make_item("private", "coat", color="secret-color"),
            make_item("orphan", "coat", source="PERSONAL-old"),
        ], "test")
        conn.execute("""
            INSERT INTO personal_wardrobe_items
                (item_id, user_id, ownership_status, review_status, created_at, updated_at)
            VALUES ('private', 'owner', 'owned', 'confirmed', 'now', 'now');
            INSERT INTO wardrobe_items (user_id, item_id, added_at)
            VALUES ('viewer', 'private', 'now')
        """)
    return db_dsn


def test_inaccessible_references_rollback_raw_event_and_evidence(item_dsn, monkeypatch):
    payloads = [
        {"event_type": "item_rejected", "item_id": "private"},
        {"event_type": "outfit_selected", "context": {"item_ids": ["public", "private"]}},
        {"event_type": "item_replaced", "features": {"replaced_item_ids": ["private"]}},
        {"event_type": "style_requested", "features": {"replacement_item_ids": ["private"]}},
        {"event_type": "feedback_submitted", "context": {"item_ids": ["private"]}},
        {"event_type": "outfit_selected", "context": {"item_ids": "private"}},
        {"event_type": "outfit_selected", "context": {"item_ids": [{"id": "private"}]}},
        {"event_type": "item_rejected", "item_id": "orphan"},
        {"event_type": "item_rejected", "item_id": "unknown"},
    ]
    with _client(item_dsn, monkeypatch) as client:
        for payload in payloads:
            response = client.post("/users/viewer/events", json=payload)
            assert response.status_code == 422
            assert response.json()["detail"] == "商品不存在或不可用"
    with pytest.raises(ValueError, match="商品不存在或不可用"):
        with database_session(item_dsn) as conn:
            record_and_fold(
                conn, "viewer", "explicit_preference",
                features={"dimension": "garment", "attribute": "item", "value": "private"},
            )
    with database_session(item_dsn) as conn:
        for table in ("interaction_events", "preference_evidence", "preference_model"):
            assert not conn.execute(f"SELECT 1 FROM {table} WHERE user_id = 'viewer'").fetchone()


def test_public_owner_and_itemless_events_still_work(item_dsn):
    with database_session(item_dsn) as conn:
        record_and_fold(conn, "viewer", "style_requested")
        record_and_fold(conn, "viewer", "item_rejected", item_id="public")
        record_and_fold(conn, "owner", "item_rejected", item_id="private")
        assert {r["value"] for r in list_evidence(conn, "viewer")} == {"public", "white"}
        assert {r["value"] for r in list_evidence(conn, "owner")} == {"private", "secret-color"}


def test_category_induction_rechecks_historical_visibility(item_dsn):
    with database_session(item_dsn) as conn:
        # A legacy row must not contribute to a new category inference.
        old = record_event(conn, "viewer", "item_rejected", item_id="private")
        add_evidence(
            conn, "viewer", "item", "private", dimension="garment", source="item_rejected",
            event_id=old["event_id"], polarity="negative", scope={"type": "contextual"},
        )
        for item_id in ("public", "second"):
            record_and_fold(conn, "viewer", "item_rejected", item_id=item_id)
        assert not list_evidence(conn, "viewer", attribute="category")
        record_and_fold(conn, "viewer", "item_rejected", item_id="third")
        claims = list_evidence(conn, "viewer", attribute="category")
        assert [r["value"] for r in claims] == ["coat"]
