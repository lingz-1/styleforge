"""Tests for the deterministic evidence aggregator (support/contradiction)."""

from __future__ import annotations

import pytest

from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.preference_evidence_repository import (
    delete_evidence,
    list_evidence,
)
from styleforge.repositories.preference_model_repository import get_preference_by_key
from styleforge.services.memory_aggregator import apply_evidence, recompute_preference


def _evidence(
    attribute: str,
    value: str,
    polarity: str = "positive",
    strength: float = 0.5,
    dimension: str = "garment",
    source: str = "llm_request",
    scope: dict | None = None,
) -> dict:
    return {
        "dimension": dimension,
        "attribute": attribute,
        "value": value,
        "polarity": polarity,
        "strength": strength,
        "scope": scope or {"type": "global"},
        "source": source,
    }


@pytest.mark.parametrize("count,expected", [(3, "short_term"), (6, "long_term_candidate")])
def test_recent_opposition_demotes_once(db_dsn, count, expected):
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        apply_evidence(conn, "u", [_evidence("category", "coat") for _ in range(count)])
        apply_evidence(conn, "u", [_evidence("category", "coat", "negative", 0.1) for _ in range(3)])
        for _ in range(2):
            pref = recompute_preference(conn, "u", "garment", "category", "coat")
            assert pref["polarity"] == "positive"
            assert pref["lifecycle"] == expected


def test_explicit_correction_after_thousand_rows(db_dsn):
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        conn.execute("""
            INSERT INTO preference_evidence
                (user_id, dimension, attribute, value, polarity, strength, scope_json, source, created_at)
            SELECT 'u', 'garment', 'category', 'coat', 'positive', 0.5, '{}', 'behavior',
                   '2020-01-01T00:00:00+00:00' FROM generate_series(1, 1000)
        """)
        apply_evidence(conn, "u", [_evidence("category", "coat", "negative", source="explicit_statement")])
        pref = get_preference_by_key(conn, "u", "garment", "category", "coat")
        assert (pref["support_count"], pref["contradiction_count"]) == (1000, 1)
        assert pref["polarity"] == "negative"
        assert pref["lifecycle"] == "long_term"
        apply_evidence(conn, "u", [_evidence("category", "coat", strength=0.1)])
        pref = get_preference_by_key(conn, "u", "garment", "category", "coat")
        assert pref["polarity"] == "negative"
        assert pref["source_summary"]["current_samples"] == 2
        assert pref["source_summary"]["samples"] == 1002
        assert pref["lifecycle"] == "long_term"


def test_apply_evidence_builds_preference_row(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        updated = apply_evidence(connection, "u", [_evidence("category", "shirt", strength=0.6)])
        assert len(updated) == 1
        pref = get_preference_by_key(connection, "u", "garment", "category", "shirt")
        assert pref["polarity"] == "positive"
        assert pref["support_count"] == 1
        assert pref["contradiction_count"] == 0
        assert pref["support_score"] == pytest.approx(0.6)
        # confidence = 0.2 + 0.55 * 0.6/(0.6+0.5) + 0.25 * min(1,5)/5
        assert pref["confidence"] == pytest.approx(0.2 + 0.55 * 0.6 / 1.1 + 0.05)
        assert pref["lifecycle"] == "short_term"
        assert pref["decay_policy"] == "normal"
        assert pref["expires_at"]
        # Evidence rows persist alongside the aggregated model.
        assert len(list_evidence(connection, "u")) == 1


def test_contradiction_flips_polarity(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        apply_evidence(connection, "u", [_evidence("category", "shirt", strength=0.5)])
        apply_evidence(
            connection,
            "u",
            [
                _evidence("category", "shirt", polarity="negative", strength=0.9),
                _evidence("category", "shirt", polarity="negative", strength=0.9),
            ],
        )
        pref = get_preference_by_key(connection, "u", "garment", "category", "shirt")
        assert pref["polarity"] == "negative"
        assert pref["support_count"] == 1
        assert pref["contradiction_count"] == 2
        assert pref["contradiction_score"] == pytest.approx(1.8)


def test_lifecycle_upgrades_on_repeated_support(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        for _ in range(6):
            apply_evidence(connection, "u", [_evidence("category", "coat")])
        pref = get_preference_by_key(connection, "u", "garment", "category", "coat")
        assert pref["lifecycle"] == "long_term"
        assert pref["support_count"] == 6
        assert pref["decay_policy"] == "slow"
        assert pref["expires_at"] == ""


def test_explicit_source_promotes_directly_to_long_term(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        apply_evidence(
            connection,
            "u",
            [_evidence("category", "leather", source="explicit_statement", strength=0.9)],
        )
        pref = get_preference_by_key(connection, "u", "garment", "category", "leather")
        assert pref["lifecycle"] == "long_term"
        assert pref["decay_policy"] == "none"


def test_contextual_scope_is_persisted(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        scope = {"type": "contextual", "occasions": ["通勤"]}
        apply_evidence(
            connection,
            "u",
            [_evidence("style", "minimal", dimension="style", scope=scope)],
        )
        pref = get_preference_by_key(connection, "u", "style", "style", "minimal")
        assert pref["scope"] == scope


def test_recompute_with_no_evidence_forgets_row(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        apply_evidence(connection, "u", [_evidence("category", "coat")])
        row = list_evidence(connection, "u")[0]
        delete_evidence(connection, row["evidence_id"])
        result = recompute_preference(connection, "u", "garment", "category", "coat")
        assert result == {}
        assert get_preference_by_key(connection, "u", "garment", "category", "coat")["active"] is False
