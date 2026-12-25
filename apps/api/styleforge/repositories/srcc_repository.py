"""PostgreSQL-backed SRCC observation archive and outfit version history."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
import json
from typing import Any

from styleforge.agentic.context.state_projection import (
    ObservationRecord,
    OutfitVersionRecord,
)
from styleforge.repositories.database import database_session


def _content_hash(snapshot: dict[str, Any]) -> tuple[str, str]:
    encoded = json.dumps(
        snapshot,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return encoded, hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class PostgresSRCCStore:
    """Durable store; each call has explicit ownership and transaction scope."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    # -- observations -------------------------------------------------------

    def put(self, record: ObservationRecord) -> None:
        with database_session(self.dsn) as connection:
            connection.execute(
                """
                INSERT INTO srcc_observations
                    (observation_id, user_id, session_id, run_id, agent, tool,
                     status, error_code, retryable, observation, content_hash)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (observation_id) DO NOTHING
                """,
                (
                    record.observation_id,
                    record.user_id,
                    record.session_id,
                    record.run_id,
                    record.agent,
                    record.tool,
                    record.status,
                    record.error_code,
                    record.retryable,
                    record.observation,
                    record.content_hash,
                ),
            )

    def get(self, observation_id: str) -> ObservationRecord | None:
        with database_session(self.dsn) as connection:
            row = connection.execute(
                "SELECT * FROM srcc_observations WHERE observation_id = %s",
                (observation_id,),
            ).fetchone()
        if row is None:
            return None
        return ObservationRecord(
            observation_id=str(row["observation_id"]),
            run_id=str(row["run_id"]),
            agent=str(row["agent"]),
            tool=str(row["tool"]),
            observation=str(row["observation"]),
            status=str(row["status"]),
            error_code=str(row["error_code"] or ""),
            retryable=bool(row["retryable"]),
            user_id=str(row["user_id"] or ""),
            session_id=str(row["session_id"] or ""),
            content_hash=str(row["content_hash"] or ""),
        )

    def bind_run(
        self,
        *,
        run_id: str,
        user_id: str,
        session_id: str,
        task_type: str,
        observation_ids: list[str],
    ) -> None:
        if not observation_ids:
            return
        rows = [(run_id, ref, task_type) for ref in dict.fromkeys(observation_ids)]
        with database_session(self.dsn) as connection:
            # Some archived rows can come from a different request-local scope
            # only in explicit tests; FK failures are intentionally not hidden
            # here and are handled as diagnostic-only by the caller.
            connection.executemany(
                """
                INSERT INTO srcc_observation_uses (run_id, observation_id, task_type)
                VALUES (%s, %s, %s)
                ON CONFLICT (run_id, observation_id)
                DO UPDATE SET task_type = EXCLUDED.task_type
                """,
                rows,
            )

    def search_records(
        self,
        *,
        run_id: str,
        user_id: str,
        session_id: str,
        agent: str,
        search_terms: list[str] | None = None,
    ) -> list[ObservationRecord]:
        # Filter by tenant first, then match the requested terms in the
        # database. This finds older matches without loading the whole history.
        # Ranking still happens in Python over at most 200 matching rows.
        if user_id and session_id:
            scope_sql = (
                "((user_id = %s AND session_id = %s) OR "
                "(run_id = %s AND user_id = '' AND session_id = ''))"
            )
            params: list[Any] = [agent, user_id, session_id, run_id]
        else:
            scope_sql = "run_id = %s AND user_id = '' AND session_id = ''"
            params = [agent, run_id]
        term_sql = ""
        if search_terms:
            term_sql = " AND (" + " OR ".join(
                "POSITION(lower(%s) IN lower(observation)) > 0"
                for _term in search_terms
            ) + ")"
            params.extend(search_terms)
        with database_session(self.dsn) as connection:
            rows = connection.execute(
                f"""
                SELECT observation_id, user_id, session_id, run_id, agent, tool,
                       status, error_code, retryable, observation, content_hash
                FROM srcc_observations
                WHERE agent = %s AND {scope_sql}{term_sql}
                ORDER BY created_at DESC, observation_id DESC
                LIMIT 200
                """,
                tuple(params),
            ).fetchall()
        return [
            ObservationRecord(
                observation_id=str(row["observation_id"]),
                run_id=str(row["run_id"]),
                agent=str(row["agent"]),
                tool=str(row["tool"]),
                observation=str(row["observation"]),
                status=str(row["status"]),
                error_code=str(row["error_code"] or ""),
                retryable=bool(row["retryable"]),
                user_id=str(row["user_id"] or ""),
                session_id=str(row["session_id"] or ""),
                content_hash=str(row["content_hash"] or ""),
            )
            for row in rows
        ]

    # -- delivered outfit versions -----------------------------------------

    def record_outfit_version(
        self,
        *,
        user_id: str,
        session_id: str,
        outfit_id: str,
        snapshot: dict[str, Any],
        task_type: str = "",
        request: str = "",
        source_run_id: str = "",
        transaction_connection=None,
    ) -> OutfitVersionRecord | None:
        if not user_id or not session_id or not outfit_id:
            return None
        snapshot_json, content_hash = _content_hash(snapshot)
        lock_key = f"{user_id}\x1f{session_id}\x1f{outfit_id}"
        session = (nullcontext(transaction_connection) if transaction_connection is not None
                   else database_session(self.dsn))
        with session as connection:
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s))",
                (lock_key,),
            )
            latest = connection.execute(
                """
                SELECT version, content_hash, created_at, source_run_id, task_type, request
                FROM srcc_outfit_versions
                WHERE user_id = %s AND session_id = %s AND outfit_id = %s
                ORDER BY version DESC LIMIT 1
                """,
                (user_id, session_id, outfit_id),
            ).fetchone()
            if latest is not None and str(latest["content_hash"]) == content_hash:
                version = int(latest["version"])
                created_at = str(latest["created_at"] or "")
                source_run_id = str(latest["source_run_id"] or source_run_id)
                task_type = str(latest["task_type"] or task_type)
                request = str(latest["request"] or request)
            else:
                version = int(latest["version"]) + 1 if latest is not None else 1
                row = connection.execute(
                    """
                    INSERT INTO srcc_outfit_versions
                        (user_id, session_id, outfit_id, version, source_run_id,
                         task_type, request, snapshot_json, content_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING created_at
                    """,
                    (
                        user_id,
                        session_id,
                        outfit_id,
                        version,
                        source_run_id,
                        task_type,
                        request,
                        snapshot_json,
                        content_hash,
                    ),
                ).fetchone()
                created_at = str(row["created_at"] if row is not None else "")
        return OutfitVersionRecord(
            user_id=user_id,
            session_id=session_id,
            outfit_id=outfit_id,
            version=version,
            snapshot=snapshot,
            content_hash=content_hash,
            source_run_id=source_run_id,
            task_type=task_type,
            request=request,
            created_at=created_at,
        )

    def get_outfit_version(
        self,
        *,
        user_id: str,
        session_id: str,
        outfit_id: str,
        version: int | None = None,
    ) -> OutfitVersionRecord | None:
        if not user_id or not session_id or not outfit_id:
            return None
        params: list[Any] = [user_id, session_id, outfit_id]
        version_sql = ""
        if version is not None:
            version_sql = " AND version = %s"
            params.append(int(version))
        with database_session(self.dsn) as connection:
            row = connection.execute(
                f"""
                SELECT outfit_id, version, source_run_id, task_type, request,
                       snapshot_json, content_hash, created_at
                FROM srcc_outfit_versions
                WHERE user_id = %s AND session_id = %s AND outfit_id = %s
                {version_sql}
                ORDER BY version DESC LIMIT 1
                """,
                tuple(params),
            ).fetchone()
        if row is None:
            return None
        try:
            snapshot = json.loads(str(row["snapshot_json"]))
        except (TypeError, ValueError):
            return None
        if not isinstance(snapshot, dict):
            return None
        return OutfitVersionRecord(
            user_id=user_id,
            session_id=session_id,
            outfit_id=str(row["outfit_id"]),
            version=int(row["version"]),
            snapshot=snapshot,
            content_hash=str(row["content_hash"]),
            source_run_id=str(row["source_run_id"] or ""),
            task_type=str(row["task_type"] or ""),
            request=str(row["request"] or ""),
            created_at=str(row["created_at"] or ""),
        )
