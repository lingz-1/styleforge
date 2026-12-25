"""PostgreSQL connection and schema management (StyleForge backend).

The SQLite backend has been retired. Connection helpers now talk to
PostgreSQL via psycopg3. Rows are returned as :class:`SqliteLikeRow`, a dict
subclass that also supports positional indexing (``row[0]``), mirroring the
old ``sqlite3.Row`` semantics so callers and repositories work unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
from time import perf_counter
from typing import Any, Iterator

import psycopg
from psycopg.conninfo import conninfo_to_dict

from styleforge.common.errors import ErrorCode
from styleforge.repositories.business_pool import record_lease, release_pool, reserve_pool
from styleforge.common.observability import observability


logger = logging.getLogger(__name__)
SCHEMA_VERSION = 24


class SqliteLikeRow(dict):
    """A row dict that also supports positional access like ``sqlite3.Row``.

    ``row["column"]`` and ``row[0]`` both work, matching the previous SQLite
    row type so existing callers need no changes.
    """

    def __init__(self, *args: Any, _columns: list[str] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._columns = _columns if _columns is not None else list(dict.__iter__(self))

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return dict.__getitem__(self, self._columns[key])
        return dict.__getitem__(self, key)


class PgConnection:
    """Thin wrapper adding sqlite3-style ``executemany`` to a psycopg3 Connection.

    psycopg3 puts ``executemany`` on the cursor, not the connection, while the
    retired SQLite backend exposed it on ``sqlite3.Connection`` and many call
    sites use ``connection.executemany(...)``. This proxy keeps those call
    sites working unchanged; every other attribute is delegated to the wrapped
    psycopg connection.
    """

    def __init__(self, raw: psycopg.Connection[Any]) -> None:
        self._raw = raw

    def executemany(self, sql: str, seq_of_params: Any) -> None:
        self._raw.cursor().executemany(sql, seq_of_params)

    def __enter__(self) -> PgConnection:
        # psycopg3 Connection is a context manager; expose the same protocol
        # on the proxy so ``with connect(dsn) as connection:`` works like the
        # old sqlite3.Connection. Implicit special-method lookup bypasses
        # ``__getattr__``, so these cannot be delegated.
        self._raw.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Any:
        return self._raw.__exit__(exc_type, exc_value, traceback)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


# Re-exported type aliases so repositories can annotate uniformly without
# depending on psycopg details.
Connection = PgConnection
Row = SqliteLikeRow


def sqlite_like_row_factory(cursor: psycopg.Cursor[Any]) -> Any:
    """psycopg3 row factory producing :class:`SqliteLikeRow` instances."""
    columns = [d.name for d in cursor.description] if cursor.description is not None else []

    def make_row(values: list[Any]) -> SqliteLikeRow:
        return SqliteLikeRow(zip(columns, values), _columns=columns)

    return make_row


# Keep in sync with artifacts/init_pg_schema.py. This is the PostgreSQL
# translation of the retired SCHEMA_SQL (SQLite dialect). Dialect notes:
#   - AUTOINCREMENT INTEGER PRIMARY KEY  -> BIGSERIAL PRIMARY KEY
#   - BLOB                              -> BYTEA
#   - chat_messages.message_seq BIGSERIAL replaces the implicit SQLite rowid
#     as the creation-order tiebreaker (rowid does not exist in PostgreSQL)
PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_import_runs (
    run_id TEXT PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_revision TEXT NOT NULL,
    image_root TEXT,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    processed_count INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS dataset_sources (
    source TEXT PRIMARY KEY,
    image_root TEXT NOT NULL,
    metadata_path TEXT NOT NULL DEFAULT '',
    source_revision TEXT NOT NULL DEFAULT '',
    registered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS catalog_items (
    item_id TEXT PRIMARY KEY,
    image_revision BIGINT NOT NULL DEFAULT 0,
    source TEXT NOT NULL,
    gender TEXT NOT NULL,
    item_type TEXT NOT NULL,
    main_category TEXT NOT NULL,
    name TEXT NOT NULL,
    color TEXT NOT NULL,
    description TEXT NOT NULL,
    features_json TEXT NOT NULL,
    attributes_json TEXT NOT NULL DEFAULT '{}',
    lookup_profile_json TEXT NOT NULL DEFAULT '{}',
    image_filename TEXT NOT NULL,
    relative_image_path TEXT NOT NULL,
    image_status TEXT NOT NULL CHECK (image_status IN ('unbound', 'available', 'missing')),
    embedding_status TEXT NOT NULL CHECK (embedding_status IN ('pending', 'ready', 'failed')),
    raw_json_hash TEXT NOT NULL,
    source_revision TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    dataset_item_id TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_catalog_gender_type
ON catalog_items (gender, item_type);

CREATE INDEX IF NOT EXISTS idx_catalog_dataset_item
ON catalog_items (source, dataset_item_id);

CREATE INDEX IF NOT EXISTS idx_catalog_main_category
ON catalog_items (main_category);

CREATE INDEX IF NOT EXISTS idx_catalog_color
ON catalog_items (color);

CREATE TABLE IF NOT EXISTS catalog_vision_analyses (
    item_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'running', 'completed', 'failed')
    ),
    image_sha256 TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    attributes_json TEXT NOT NULL DEFAULT '{}',
    confidence REAL NOT NULL DEFAULT 0 CHECK (confidence >= 0 AND confidence <= 1),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    latency_ms REAL NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    error_code TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    started_at TEXT,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (item_id) REFERENCES catalog_items(item_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_catalog_vision_status
ON catalog_vision_analyses (status, updated_at);

CREATE TABLE IF NOT EXISTS catalog_item_images (
    item_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    image_role TEXT NOT NULL,
    image_filename TEXT NOT NULL,
    relative_image_path TEXT NOT NULL,
    image_status TEXT NOT NULL CHECK (image_status IN ('unbound', 'available', 'missing')),
    is_primary INTEGER NOT NULL DEFAULT 0 CHECK (is_primary IN (0, 1)),
    PRIMARY KEY (item_id, position),
    UNIQUE (item_id, relative_image_path),
    FOREIGN KEY (item_id) REFERENCES catalog_items(item_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_catalog_item_images_item_role
ON catalog_item_images (item_id, image_role);

CREATE TABLE IF NOT EXISTS dataset_outfits (
    outfit_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    split TEXT,
    gender TEXT,
    name TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    style TEXT NOT NULL DEFAULT '',
    season TEXT NOT NULL DEFAULT '',
    occasion TEXT NOT NULL DEFAULT '',
    theme TEXT NOT NULL DEFAULT '',
    color_palette_json TEXT NOT NULL DEFAULT '[]',
    is_official_outfit INTEGER NOT NULL DEFAULT 0 CHECK (is_official_outfit IN (0, 1)),
    is_official_look INTEGER NOT NULL DEFAULT 0 CHECK (is_official_look IN (0, 1)),
    source_revision TEXT NOT NULL,
    imported_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_outfit_items (
    outfit_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    item_id TEXT NOT NULL,
    item_description TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (outfit_id, position),
    UNIQUE (outfit_id, item_id),
    FOREIGN KEY (outfit_id) REFERENCES dataset_outfits(outfit_id) ON DELETE CASCADE,
    FOREIGN KEY (item_id) REFERENCES catalog_items(item_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_outfit_items_item
ON dataset_outfit_items (item_id);

CREATE TABLE IF NOT EXISTS wardrobe_items (
    user_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    favorite INTEGER NOT NULL DEFAULT 0 CHECK (favorite IN (0, 1)),
    notes TEXT NOT NULL DEFAULT '',
    added_at TEXT NOT NULL,
    PRIMARY KEY (user_id, item_id),
    FOREIGN KEY (item_id) REFERENCES catalog_items(item_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_wardrobe_user_active
ON wardrobe_items (user_id, active);

CREATE TABLE IF NOT EXISTS wardrobe_import_batches (
    batch_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    parser_revision TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('previewed', 'committed', 'failed')),
    statistics_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    created_at TEXT NOT NULL,
    committed_at TEXT,
    UNIQUE (user_id, platform, file_sha256)
);

CREATE INDEX IF NOT EXISTS idx_wardrobe_import_batches_user
ON wardrobe_import_batches (user_id, created_at);

CREATE TABLE IF NOT EXISTS wardrobe_import_rows (
    row_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    source_row_number INTEGER NOT NULL,
    row_hash TEXT NOT NULL,
    external_order_id_hash TEXT NOT NULL DEFAULT '',
    order_submitted_at TEXT NOT NULL DEFAULT '',
    order_status TEXT NOT NULL DEFAULT '',
    shop_name TEXT NOT NULL DEFAULT '',
    refund_status TEXT NOT NULL DEFAULT '',
    after_sale_status TEXT NOT NULL DEFAULT '',
    logistics_status TEXT NOT NULL DEFAULT '',
    order_eligibility TEXT NOT NULL DEFAULT 'unknown' CHECK (
        order_eligibility IN ('eligible', 'ineligible', 'unknown')
    ),
    order_eligibility_reason TEXT NOT NULL DEFAULT '',
    external_product_id TEXT NOT NULL DEFAULT '',
    product_name TEXT NOT NULL,
    canonical_url TEXT NOT NULL DEFAULT '',
    variant_text TEXT NOT NULL DEFAULT '',
    quantity INTEGER NOT NULL DEFAULT 1 CHECK (quantity > 0),
    listed_amount REAL,
    paid_amount REAL,
    currency TEXT NOT NULL DEFAULT 'CNY',
    predicted_item_type TEXT NOT NULL DEFAULT '',
    predicted_subtype TEXT NOT NULL DEFAULT '',
    predicted_color TEXT NOT NULL DEFAULT '',
    predicted_size TEXT NOT NULL DEFAULT '',
    predicted_audience TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0 CHECK (confidence >= 0 AND confidence <= 1),
    decision TEXT NOT NULL CHECK (
        decision IN ('candidate', 'excluded', 'committed', 'rejected')
    ),
    decision_reason TEXT NOT NULL DEFAULT '',
    catalog_item_id TEXT,
    UNIQUE (batch_id, source_row_number),
    FOREIGN KEY (batch_id) REFERENCES wardrobe_import_batches(batch_id) ON DELETE CASCADE,
    FOREIGN KEY (catalog_item_id) REFERENCES catalog_items(item_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_wardrobe_import_rows_batch_decision
ON wardrobe_import_rows (batch_id, decision, source_row_number);

CREATE INDEX IF NOT EXISTS idx_wardrobe_import_rows_order_eligibility
ON wardrobe_import_rows (batch_id, order_eligibility, source_row_number);

CREATE TABLE IF NOT EXISTS personal_wardrobe_items (
    item_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    import_row_id TEXT UNIQUE,
    external_order_id_hash TEXT NOT NULL DEFAULT '',
    order_submitted_at TEXT NOT NULL DEFAULT '',
    order_status TEXT NOT NULL DEFAULT '',
    shop_name TEXT NOT NULL DEFAULT '',
    external_product_id TEXT NOT NULL DEFAULT '',
    variant_text TEXT NOT NULL DEFAULT '',
    quantity_owned INTEGER NOT NULL DEFAULT 1 CHECK (quantity_owned > 0),
    listed_amount REAL,
    paid_amount REAL,
    currency TEXT NOT NULL DEFAULT 'CNY',
    canonical_url TEXT NOT NULL DEFAULT '',
    ownership_status TEXT NOT NULL CHECK (
        ownership_status IN (
            'pending_confirmation', 'owned', 'returned', 'sold', 'discarded', 'gifted', 'lost'
        )
    ),
    review_status TEXT NOT NULL CHECK (review_status IN ('pending', 'confirmed', 'rejected')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (item_id) REFERENCES catalog_items(item_id) ON DELETE CASCADE,
    FOREIGN KEY (import_row_id) REFERENCES wardrobe_import_rows(row_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_personal_wardrobe_user_status
ON personal_wardrobe_items (user_id, ownership_status, review_status);

CREATE TABLE IF NOT EXISTS personal_item_embeddings (
    item_id TEXT PRIMARY KEY,
    embedding_kind TEXT NOT NULL CHECK (
        embedding_kind IN ('image', 'text', 'text_fallback')
    ),
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    vector_blob BYTEA NOT NULL,
    model_revision TEXT NOT NULL,
    input_fingerprint TEXT NOT NULL DEFAULT '',
    embedded_at TEXT NOT NULL,
    FOREIGN KEY (item_id) REFERENCES personal_wardrobe_items(item_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS recognition_batches (
    batch_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'accepted', 'recognizing', 'embedding', 'retrying',
            'completed', 'partial_failed', 'interrupted', 'cancelled'
        )
    ),
    total INTEGER NOT NULL CHECK (total > 0),
    done INTEGER NOT NULL DEFAULT 0 CHECK (done >= 0),
    succeeded INTEGER NOT NULL DEFAULT 0 CHECK (succeeded >= 0),
    failed INTEGER NOT NULL DEFAULT 0 CHECK (failed >= 0),
    gender TEXT NOT NULL DEFAULT 'women',
    auto_embed INTEGER NOT NULL DEFAULT 1 CHECK (auto_embed IN (0, 1)),
    embedding_json TEXT NOT NULL DEFAULT '{}',
    last_error_code TEXT NOT NULL DEFAULT '',
    ema_ms REAL NOT NULL DEFAULT 8000 CHECK (ema_ms >= 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_recognition_batches_user_updated
ON recognition_batches (user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_recognition_batches_status
ON recognition_batches (status, updated_at);

CREATE TABLE IF NOT EXISTS recognition_batch_items (
    batch_id TEXT NOT NULL,
    item_index INTEGER NOT NULL CHECK (item_index >= 0),
    filename TEXT NOT NULL,
    input_relative_path TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'recognizing', 'succeeded', 'failed', 'cancelled')
    ),
    reason TEXT NOT NULL DEFAULT '',
    wardrobe_item_id TEXT,
    item_type TEXT NOT NULL DEFAULT '',
    subtype TEXT NOT NULL DEFAULT '',
    color TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0 CHECK (confidence >= 0 AND confidence <= 1),
    attributes_json TEXT NOT NULL DEFAULT '{}',
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (batch_id, item_index),
    FOREIGN KEY (batch_id) REFERENCES recognition_batches(batch_id) ON DELETE CASCADE,
    FOREIGN KEY (wardrobe_item_id) REFERENCES catalog_items(item_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_recognition_batch_items_status
ON recognition_batch_items (batch_id, status, item_index);

CREATE UNIQUE INDEX IF NOT EXISTS idx_recognition_batch_items_input
ON recognition_batch_items (batch_id, input_sha256, item_index);

CREATE TABLE IF NOT EXISTS user_preferences (
    user_id TEXT PRIMARY KEY,
    preference_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS styling_runs (
    run_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    task_spec_json TEXT NOT NULL,
    result_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    semantic_detail_json TEXT
);

CREATE TABLE IF NOT EXISTS candidate_outfits (
    run_id TEXT NOT NULL,
    outfit_id TEXT NOT NULL,
    rank INTEGER,
    score REAL NOT NULL,
    hard_valid INTEGER NOT NULL CHECK (hard_valid IN (0, 1)),
    item_ids_json TEXT NOT NULL,
    score_details_json TEXT NOT NULL,
    PRIMARY KEY (run_id, outfit_id),
    FOREIGN KEY (run_id) REFERENCES styling_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS saved_outfits (
    user_id TEXT NOT NULL,
    outfit_id TEXT NOT NULL,
    item_ids_json TEXT NOT NULL DEFAULT '[]',
    source_run_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, outfit_id)
);

CREATE TABLE IF NOT EXISTS request_memory (
    memory_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    request_signature_json TEXT NOT NULL,
    structure_signature_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_request_memory_user_created
ON request_memory (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS task_runs (
    run_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    task_type TEXT NOT NULL CHECK (
        task_type IN (
            'outfit_recommend', 'outfit_modify', 'style_advice',
            'item_advice', 'wardrobe_compatibility', 'wardrobe_gap',
            'general_chat', 'unknown', 'out_of_scope', 'multi_task', 'wardrobe_lookup'
        )
    ),
    request TEXT NOT NULL,
    idempotency_key TEXT NOT NULL DEFAULT '',
    request_fingerprint TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (
        status IN ('running', 'completed', 'infeasible', 'needs_clarification', 'failed')
    ),
    context_pack_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT,
    response_json TEXT,
    diagnostics_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_task_runs_user_created
ON task_runs (user_id, created_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_task_runs_user_idempotency
ON task_runs (user_id, idempotency_key)
WHERE idempotency_key <> '';

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    context_revision BIGINT NOT NULL DEFAULT 0,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    context_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_updated
ON chat_sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS task_recovery (
    job_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    session_id TEXT REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    root_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    input_json TEXT NOT NULL,
    checkpoint_json TEXT NOT NULL DEFAULT '{}',
    run_id TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL CHECK (state IN ('running','waiting','dead','resolved')),
    attempts INTEGER NOT NULL DEFAULT 1,
    fault TEXT NOT NULL DEFAULT '',
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS task_recovery_root ON task_recovery(user_id,root_key) WHERE root_key <> '';
CREATE INDEX IF NOT EXISTS task_recovery_queue ON task_recovery(user_id,state,updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT '',
    run_id TEXT NOT NULL DEFAULT '',
    result_json TEXT,
    created_at TEXT NOT NULL,
    message_seq BIGSERIAL,
    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
ON chat_messages (session_id, created_at, message_seq);

CREATE TABLE IF NOT EXISTS interaction_events (
    event_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN (
            'outfit_selected', 'outfit_rejected', 'item_replaced', 'item_rejected',
            'feedback_submitted', 'style_requested', 'compatibility_checked',
            'explicit_preference', 'wardrobe_adopted', 'wardrobe_removed'
        )
    ),
    item_id TEXT NOT NULL DEFAULT '',
    context_json TEXT NOT NULL DEFAULT '{}',
    features_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_interaction_events_user_created
ON interaction_events (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS preference_evidence (
    evidence_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    dimension TEXT NOT NULL DEFAULT '',
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    polarity TEXT NOT NULL CHECK (polarity IN ('positive', 'negative')),
    strength REAL NOT NULL DEFAULT 0.5 CHECK (strength >= 0 AND strength <= 1),
    scope_json TEXT NOT NULL DEFAULT '{}',
    source TEXT NOT NULL,
    event_id BIGINT REFERENCES interaction_events(event_id) ON DELETE SET NULL,
    origin_id TEXT NOT NULL DEFAULT '',
    lifecycle_override TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_preference_evidence_user_attr
ON preference_evidence (user_id, attribute, value);
CREATE INDEX IF NOT EXISTS idx_preference_evidence_recent
ON preference_evidence (user_id, dimension, attribute, value, created_at DESC, evidence_id DESC);

CREATE TABLE IF NOT EXISTS preference_model (
    preference_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    dimension TEXT NOT NULL DEFAULT '',
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    polarity TEXT NOT NULL CHECK (polarity IN ('positive', 'negative')),
    lifecycle TEXT NOT NULL DEFAULT 'short_term' CHECK (
        lifecycle IN ('short_term', 'long_term_candidate', 'long_term')
    ),
    scope_json TEXT NOT NULL DEFAULT '{}',
    confidence REAL NOT NULL DEFAULT 0,
    support_score REAL NOT NULL DEFAULT 0,
    contradiction_score REAL NOT NULL DEFAULT 0,
    support_count INTEGER NOT NULL DEFAULT 0,
    contradiction_count INTEGER NOT NULL DEFAULT 0,
    source_summary_json TEXT NOT NULL DEFAULT '{}',
    decay_policy TEXT NOT NULL DEFAULT 'normal' CHECK (
        decay_policy IN ('none', 'slow', 'normal')
    ),
    last_observed_at TEXT NOT NULL DEFAULT '',
    expires_at TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    forgotten_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_preference_model_scoped_key
ON preference_model (user_id, dimension, attribute, value, scope_json);

CREATE INDEX IF NOT EXISTS idx_preference_model_user_active
ON preference_model (user_id, active, updated_at DESC);

CREATE TABLE IF NOT EXISTS external_write_approvals (
    approval_id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    run_id TEXT NOT NULL CHECK (run_id <> ''),
    tool_name TEXT NOT NULL CHECK (tool_name <> ''),
    arguments_digest TEXT NOT NULL CHECK (arguments_digest ~ '^[0-9a-f]{64}$'),
    arguments_json TEXT,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'approved', 'rejected', 'expired', 'consumed')
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    approver TEXT NOT NULL DEFAULT '',
    decided_at TIMESTAMPTZ,
    consumed_at TIMESTAMPTZ,
    CHECK (
        (status IN ('pending', 'approved') AND arguments_json IS NOT NULL)
        OR (
            status IN ('rejected', 'expired', 'consumed')
            AND arguments_json IS NULL
        )
    ),
    CHECK (expires_at > created_at)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_external_write_approvals_pending_scope
ON external_write_approvals (run_id, tool_name, arguments_digest)
WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_external_write_approvals_expiry
ON external_write_approvals (status, expires_at);

CREATE TABLE IF NOT EXISTS external_write_approval_events (
    event_id BIGSERIAL PRIMARY KEY,
    approval_id TEXT REFERENCES external_write_approvals(approval_id),
    denied_reference TEXT,
    subject TEXT NOT NULL,
    run_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_digest TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN (
            'write_approval_requested', 'write_approval_granted',
            'write_approval_rejected', 'write_approval_expired',
            'write_approval_binding_denied', 'write_approval_consumed'
        )
    ),
    status TEXT CHECK (
        status IN ('pending', 'approved', 'rejected', 'expired', 'consumed')
    ),
    actor TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT approval_event_binding CHECK (
        (approval_id IS NOT NULL AND denied_reference IS NULL AND status IS NOT NULL)
        OR (approval_id IS NULL AND denied_reference IS NOT NULL AND status IS NULL
            AND event_type = 'write_approval_binding_denied')
    )
);

CREATE INDEX IF NOT EXISTS idx_external_write_approval_events_approval
ON external_write_approval_events (approval_id, event_id);

CREATE INDEX IF NOT EXISTS idx_external_write_approval_events_run
ON external_write_approval_events (run_id, event_id);

-- SRCC authoritative recovery archive.  Full observation bodies are stored
-- outside model state and reach the prompt only as bounded, untrusted data.
CREATE TABLE IF NOT EXISTS srcc_observations (
    observation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    run_id TEXT NOT NULL CHECK (run_id <> ''),
    agent TEXT NOT NULL CHECK (agent <> ''),
    tool TEXT NOT NULL CHECK (tool <> ''),
    status TEXT NOT NULL DEFAULT 'ok',
    error_code TEXT NOT NULL DEFAULT '',
    retryable BOOLEAN NOT NULL DEFAULT FALSE,
    observation TEXT NOT NULL,
    content_hash TEXT NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_srcc_observations_session_agent
ON srcc_observations (user_id, session_id, agent, created_at DESC);

-- A run can visit several agents/tasks and redisplay the same archived ref.
-- This use index gives history queries their task provenance without copying
-- observation text or pretending the tool observation is a user preference.
CREATE TABLE IF NOT EXISTS srcc_observation_uses (
    run_id TEXT NOT NULL,
    observation_id TEXT NOT NULL REFERENCES srcc_observations(observation_id) ON DELETE CASCADE,
    task_type TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, observation_id)
);

CREATE INDEX IF NOT EXISTS idx_srcc_observation_uses_ref
ON srcc_observation_uses (observation_id, run_id);

-- Versioned, verbatim delivered outfits.  A repeated identical delivery is
-- idempotent; a genuinely changed snapshot gets a new monotonically increasing
-- version within one user's chat session.
CREATE TABLE IF NOT EXISTS srcc_outfit_versions (
    user_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    outfit_id TEXT NOT NULL CHECK (outfit_id <> ''),
    version INTEGER NOT NULL CHECK (version > 0),
    source_run_id TEXT NOT NULL DEFAULT '',
    task_type TEXT NOT NULL DEFAULT '',
    request TEXT NOT NULL DEFAULT '',
    snapshot_json TEXT NOT NULL,
    content_hash TEXT NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, session_id, outfit_id, version)
);

CREATE INDEX IF NOT EXISTS idx_srcc_outfit_versions_session
ON srcc_outfit_versions (user_id, session_id, created_at DESC);
"""


def connect(dsn: str) -> PgConnection:
    """Open a PostgreSQL connection with sqlite3.Row-like rows."""
    options = conninfo_to_dict(dsn)
    timeout = options.get("connect_timeout") or os.getenv("PGCONNECT_TIMEOUT") or "10"
    return PgConnection(
        psycopg.connect(dsn, row_factory=sqlite_like_row_factory, connect_timeout=timeout)
    )


def _upgrade_scoped_preferences(connection: Connection) -> None:
    from styleforge.repositories.preference_scope import scope_key
    from styleforge.services.memory_aggregator import recompute_preference

    connection.execute("""
        ALTER TABLE catalog_items ADD COLUMN IF NOT EXISTS image_revision BIGINT NOT NULL DEFAULT 0;
        ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS context_revision BIGINT NOT NULL DEFAULT 0;
        ALTER TABLE preference_evidence ADD COLUMN IF NOT EXISTS origin_id TEXT NOT NULL DEFAULT '';
        ALTER TABLE preference_evidence ADD COLUMN IF NOT EXISTS lifecycle_override TEXT NOT NULL DEFAULT '';
        ALTER TABLE preference_model ADD COLUMN IF NOT EXISTS forgotten_at TEXT NOT NULL DEFAULT '';
        ALTER TABLE preference_model DROP CONSTRAINT IF EXISTS preference_model_user_id_dimension_attribute_value_key;
    """)
    for table in ("preference_evidence", "preference_model"):
        for row in connection.execute(f"SELECT DISTINCT scope_json FROM {table}").fetchall():
            raw = row["scope_json"]
            canonical = scope_key(json.loads(raw or "{}"))
            if canonical != raw:
                connection.execute(
                    f"UPDATE {table} SET scope_json = %s WHERE scope_json = %s",
                    (canonical, raw),
                )
    # A v23 forget covered the whole key, including any hidden older scenes.
    connection.execute("""
        UPDATE preference_model SET forgotten_at = updated_at
        WHERE active = 0 AND forgotten_at = '';
        INSERT INTO preference_model (
            user_id, dimension, attribute, value, scope_json, polarity,
            active, forgotten_at, created_at, updated_at
        )
        SELECT DISTINCT p.user_id, p.dimension, p.attribute, p.value, e.scope_json,
               p.polarity, 0, p.forgotten_at, p.created_at, p.updated_at
        FROM preference_model p JOIN preference_evidence e
            USING (user_id, dimension, attribute, value)
        WHERE p.active = 0 AND e.scope_json <> p.scope_json
        ON CONFLICT DO NOTHING;
    """)
    # Split mixed histories without overwriting manual edits to single-scene rows.
    rows = connection.execute("""
        SELECT DISTINCT e.user_id, e.dimension, e.attribute, e.value, e.scope_json
        FROM preference_evidence e JOIN preference_model p
            USING (user_id, dimension, attribute, value)
        WHERE p.active = 1 AND EXISTS (
            SELECT 1 FROM preference_evidence other
            WHERE other.user_id = p.user_id AND other.dimension = p.dimension
              AND other.attribute = p.attribute AND other.value = p.value
              AND other.scope_json <> p.scope_json
        )
        ORDER BY e.user_id
    """).fetchall()
    for row in rows:
        recompute_preference(
            connection, row["user_id"], row["dimension"], row["attribute"],
            row["value"], scope=json.loads(row["scope_json"]),
        )


def initialize_database(dsn: str) -> None:
    """Create the PostgreSQL schema if needed and check the schema version."""
    connection = connect(dsn)
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        version_row = connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        if version_row is not None and int(version_row["value"]) > SCHEMA_VERSION:
            raise RuntimeError(
                "Database schema is newer than this StyleForge build: "
                f"database={version_row['value']}, supported={SCHEMA_VERSION}"
            )
        # Idempotent additive migration for databases created before the
        # dataset_item_id column existed. Must run before PG_SCHEMA_SQL so the
        # idx_catalog_dataset_item index can be created against it. On a fresh
        # schema the table does not exist yet, so guard the ALTER itself.
        connection.execute(
            "ALTER TABLE IF EXISTS catalog_items "
            "ADD COLUMN IF NOT EXISTS dataset_item_id TEXT NOT NULL DEFAULT ''"
        )
        connection.execute(
            "ALTER TABLE IF EXISTS task_runs "
            "ADD COLUMN IF NOT EXISTS diagnostics_json TEXT NOT NULL DEFAULT '{}'"
        )
        connection.execute(
            "ALTER TABLE IF EXISTS task_runs "
            "ADD COLUMN IF NOT EXISTS idempotency_key TEXT NOT NULL DEFAULT ''"
        )
        connection.execute(
            "ALTER TABLE IF EXISTS task_runs "
            "ADD COLUMN IF NOT EXISTS request_fingerprint TEXT NOT NULL DEFAULT ''"
        )
        connection.execute(
            "ALTER TABLE IF EXISTS task_runs "
            "ADD COLUMN IF NOT EXISTS response_json TEXT"
        )
        connection.execute(
            "ALTER TABLE IF EXISTS chat_sessions "
            "ADD COLUMN IF NOT EXISTS context_json TEXT NOT NULL DEFAULT '{}'"
        )
        connection.execute(
            "ALTER TABLE IF EXISTS personal_item_embeddings "
            "ADD COLUMN IF NOT EXISTS input_fingerprint TEXT NOT NULL DEFAULT ''"
        )
        if version_row is not None and int(version_row["value"]) < 18:
            # Unbound legacy grants must never become usable by a new subject.
            connection.execute("""
                ALTER TABLE IF EXISTS external_write_approvals
                    ADD COLUMN IF NOT EXISTS subject TEXT NOT NULL DEFAULT 'legacy';
                ALTER TABLE IF EXISTS external_write_approval_events
                    ADD COLUMN IF NOT EXISTS subject TEXT NOT NULL DEFAULT 'legacy',
                    ADD COLUMN IF NOT EXISTS denied_reference TEXT,
                    ALTER COLUMN approval_id DROP NOT NULL,
                    ALTER COLUMN status DROP NOT NULL,
                    DROP CONSTRAINT IF EXISTS approval_event_binding;
                ALTER TABLE IF EXISTS external_write_approval_events
                    ADD CONSTRAINT approval_event_binding CHECK (
                        (approval_id IS NOT NULL AND denied_reference IS NULL AND status IS NOT NULL)
                        OR (approval_id IS NULL AND denied_reference IS NOT NULL AND status IS NULL
                            AND event_type = 'write_approval_binding_denied')
                    );
            """)
        connection.execute(PG_SCHEMA_SQL)
        if version_row is None or int(version_row["value"]) < 24:
            _upgrade_scoped_preferences(connection)
        if version_row is None or int(version_row["value"]) < 22:
            connection.execute(
                "ALTER TABLE catalog_items ADD COLUMN IF NOT EXISTS "
                "lookup_profile_json TEXT NOT NULL DEFAULT '{}'"
            )
            if version_row is not None:
                from styleforge.repositories.lookup_profile import refresh_profiles
                ids = connection.execute(
                    "SELECT DISTINCT item_id FROM wardrobe_items WHERE active=1"
                ).fetchall()
                refresh_profiles(connection, [r["item_id"] for r in ids])
        if version_row is None or int(version_row["value"]) < 21:
            connection.execute("""
                ALTER TABLE task_runs DROP CONSTRAINT IF EXISTS task_runs_task_type_check,
                ADD CONSTRAINT task_runs_task_type_check CHECK (task_type IN (
                    'outfit_recommend', 'outfit_modify', 'style_advice', 'item_advice',
                    'wardrobe_compatibility', 'wardrobe_gap', 'general_chat', 'unknown',
                    'out_of_scope', 'multi_task', 'wardrobe_lookup'
                ))
            """)
        if version_row is not None and int(version_row["value"]) < 18:
            connection.execute("""
                WITH retired AS (
                    UPDATE external_write_approvals SET status = 'expired', arguments_json = NULL
                    WHERE subject = 'legacy' AND status IN ('pending', 'approved') RETURNING *
                )
                INSERT INTO external_write_approval_events
                    (approval_id, subject, run_id, tool_name, arguments_digest,
                     event_type, status, actor, reason)
                SELECT approval_id, subject, run_id, tool_name, arguments_digest,
                       'write_approval_expired', status, 'migration', 'unbound_legacy'
                FROM retired
            """)
        connection.execute(
            "INSERT INTO schema_meta(key, value) VALUES('schema_version', %s) "
            "ON CONFLICT(key) DO UPDATE SET value = EXCLUDED.value",
            (str(SCHEMA_VERSION),),
        )
        connection.commit()
    except BaseException as error:
        try:
            connection.rollback()
        except Exception as rollback_error:
            logger.exception(
                "database_initialize_rollback_failed root_error_type=%s rollback_error_type=%s",
                type(error).__name__,
                type(rollback_error).__name__,
            )
        raise
    finally:
        try:
            connection.close()
        except Exception as close_error:
            logger.warning(
                "database_initialize_close_failed error_type=%s",
                type(close_error).__name__,
            )


def _timeout_ms(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, ""))
    except ValueError:
        return default
    return value if 1 <= value <= 2_147_483_647 else default


def _configure_business_timeouts(connection: PgConnection) -> None:
    # PostgreSQL already resolved DSN options and PGOPTIONS. Leave those
    # intact and only tighten database/role defaults. Both GUCs use ms.
    connection.execute(
        """
        SELECT set_config(s.name, (CASE WHEN s.setting = '0' THEN limits.ms
                                  ELSE LEAST(s.setting::bigint, limits.ms) END)::text, false)
        FROM pg_catalog.pg_settings s
        JOIN (VALUES ('lock_timeout', %s::bigint), ('statement_timeout', %s::bigint))
            AS limits(name, ms) ON limits.name = s.name
        WHERE s.source <> 'client'
        """,
        (
            _timeout_ms("STYLEFORGE_DB_LOCK_TIMEOUT_MS", 5000),
            _timeout_ms("STYLEFORGE_DB_STATEMENT_TIMEOUT_MS", 30000),
        ),
    )


@contextmanager
def database_session(dsn: str) -> Iterator[PgConnection]:
    """Context manager yielding a PostgreSQL connection with commit/rollback.

    Mirrors the old SQLite ``database_session(path)`` contract; callers pass a
    PostgreSQL DSN string instead of a file path.
    """
    from styleforge.common.resilience import check_active
    check_active()
    started_at = perf_counter()
    reservation = reserve_pool(dsn)
    pool = reservation.pool if reservation else None
    try:
        if pool is None:
            connection = connect(dsn)
        else:
            connection = PgConnection(pool.getconn())
            acquired_at = record_lease(dsn, pool)
    except BaseException as error:
        if reservation:
            release_pool(dsn, reservation)
        observability.record_operation(
            "database_session",
            success=False,
            duration_ms=(perf_counter() - started_at) * 1000.0,
            retryable=isinstance(error, (psycopg.OperationalError, TimeoutError, ConnectionError)),
            error_code=ErrorCode.DATABASE_ERROR.value,
            component="database",
            phase="connect",
            error_type=type(error).__name__,
        )
        raise
    completed = False
    try:
        if pool is None and isinstance(connection, PgConnection):
            _configure_business_timeouts(connection)
        yield connection
        check_active()
        connection.commit()
        completed = True
    except BaseException as error:
        root_code = getattr(error, "code", None)
        error_code = (
            ErrorCode.DATABASE_ERROR.value
            if isinstance(error, psycopg.DatabaseError)
            else str(getattr(root_code, "value", root_code) or "TRANSACTION_ABORTED")
        )
        observability.record_operation(
            "database_session",
            success=False,
            duration_ms=(perf_counter() - started_at) * 1000.0,
            retryable=bool(getattr(error, "retryable", False))
            or isinstance(error, (psycopg.OperationalError, TimeoutError, ConnectionError)),
            error_code=error_code,
            component="database",
            phase="transaction",
            error_type=type(error).__name__,
        )
        try:
            connection.rollback()
        except Exception as rollback_error:
            logger.exception(
                "database_session_rollback_failed root_error_type=%s rollback_error_type=%s",
                type(error).__name__,
                type(rollback_error).__name__,
            )
        raise
    finally:
        if completed:
            observability.record_operation(
                "database_session",
                success=True,
                duration_ms=(perf_counter() - started_at) * 1000.0,
                component="database",
            )
        try:
            if pool is None:
                connection.close()
            else:
                try:
                    pool.putconn(connection._raw)
                finally:
                    record_lease(dsn, pool, acquired_at)
                    release_pool(dsn, reservation)
        except Exception as close_error:
            logger.warning(
                "database_session_close_failed error_type=%s",
                type(close_error).__name__,
            )
