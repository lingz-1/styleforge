"""Scoped memory regression tests using independent PostgreSQL transactions."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.interaction_event_repository import record_event
from styleforge.repositories.preference_evidence_repository import list_evidence
from styleforge.repositories.preference_model_repository import (
    get_preference_by_key,
    list_preferences,
    soft_forget,
)
from styleforge.services.memory_aggregator import apply_evidence, recompute_preference
from styleforge.services.memory_consolidation import consolidate_session


_KEY = ("u", "garment", "category", "shirt")
_CLAIM = {"dimension": "garment", "attribute": "category", "value": "shirt"}


def test_equivalent_scopes_merge_only_with_the_same_conditions(db_dsn: str) -> None:
    initialize_database(db_dsn)
    first = {
        "type": "global", "seasons": ["winter", "autumn", "winter"],
        "conditions": {"material": "毛绒", "color": "黄色", "fit": ""},
        "occasions": ["通勤", " ", "上班"],
    }
    equivalent = {
        "type": "contextual", "seasons": ["autumn", "winter"],
        "conditions": {"color": "黄色", "material": "毛绒"}, "occasions": ["上班", "通勤"],
    }
    other = {**equivalent, "conditions": {"color": "黑色", "material": "毛绒"}}
    with database_session(db_dsn) as conn:
        apply_evidence(conn, "u", [
            _CLAIM, dict(_CLAIM, scope=first), dict(_CLAIM, scope=equivalent),
            dict(_CLAIM, scope=other, polarity="negative"),
        ])
        assert len(list_preferences(conn, "u")) == 3
        pref = get_preference_by_key(conn, *_KEY, scope=first)
        assert pref["scope"] == equivalent
        assert pref["support_count"] == 2
        assert pref["contradiction_count"] == 0
        assert get_preference_by_key(conn, *_KEY, scope=other)["polarity"] == "negative"
        assert get_preference_by_key(conn, *_KEY, scope={})["support_count"] == 1


def test_forget_excludes_history_and_late_messages_after_revival(db_dsn: str) -> None:
    initialize_database(db_dsn)
    scene = {"seasons": ["winter"]}
    claim = dict(_CLAIM, scope=scene)
    with database_session(db_dsn) as conn:
        apply_evidence(conn, "u", [claim, _CLAIM], origin_id="message:old")
        old = get_preference_by_key(conn, *_KEY, scope=scene)
        assert soft_forget(conn, "u", old["preference_id"])
        assert not apply_evidence(
            conn, "u", [claim], origin_id="late", observed_at=old["last_observed_at"]
        )
        assert not recompute_preference(conn, *_KEY, scope=scene)
        assert len(list_preferences(conn, "u")) == 1
        fresh = apply_evidence(conn, "u", [dict(claim, polarity="negative")], origin_id="new")[0]
        assert fresh["preference_id"] == old["preference_id"]
        assert fresh["support_count"] == 0 and fresh["contradiction_count"] == 1
        assert not apply_evidence(conn, "u", [claim], origin_id="message:old")
        assert len(list_evidence(conn, "u")) == 2


def test_recompute_anchors_expiry_to_last_observation(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        apply_evidence(conn, "u", [_CLAIM], observed_at="2024-02-01T00:00:00+00:00")
        apply_evidence(conn, "u", [_CLAIM], observed_at="2024-01-01T00:00:00+00:00")
        pref = recompute_preference(conn, *_KEY)
        assert pref["last_observed_at"] == "2024-02-01T00:00:00+00:00"
        assert pref["expires_at"] == "2024-03-02T00:00:00+00:00"
        apply_evidence(conn, "u", [_CLAIM], observed_at="2024-01-15T00:00:00+00:00")
        assert recompute_preference(conn, *_KEY)["expires_at"] == "2024-05-01T00:00:00+00:00"


def test_event_replay_is_ignored_but_independent_observations_survive(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        for _ in range(2):
            event = record_event(conn, "u", "item_rejected")
            claim = dict(_CLAIM, event_id=event["event_id"])
            apply_evidence(conn, "u", [claim, claim])
        for origin in ("session:1:message:1", "session:1:message:1", "session:2:message:1"):
            apply_evidence(conn, "u", [_CLAIM], origin_id=origin)
        apply_evidence(conn, "u", [_CLAIM, _CLAIM])
        assert consolidate_session(conn, "u", "session:1") == {"deduped": 0, "recomputed": 0}
        assert len(list_evidence(conn, "u")) == 6
        pref = get_preference_by_key(conn, *_KEY)
        assert pref["support_count"] == 6 and pref["lifecycle"] == "long_term"


def test_concurrent_writers_count_distinct_events_once(db_dsn: str) -> None:
    initialize_database(db_dsn)
    start = Barrier(4)

    def submit(origin: str) -> None:
        with database_session(db_dsn) as conn:
            start.wait(timeout=10)
            apply_evidence(conn, "u", [_CLAIM], origin_id=origin)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(submit, ["one", "two", "three", "three"]))
    with database_session(db_dsn) as conn:
        assert len(list_evidence(conn, "u")) == 3
        assert get_preference_by_key(conn, *_KEY)["support_count"] == 3
