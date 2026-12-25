"""Real StyleForge API adapter for Benchmark v1.0 pilot conversations."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import replace
from datetime import date
from typing import Any, Mapping

from fastapi.testclient import TestClient

from evals.wardrobe_fixtures import fixture_item_id, seed_fixture
from styleforge.core.config import Settings
from styleforge.llm.client import workflow_client_from_settings
from styleforge.models.agentic_contract import WebSearchHit, WebSearchResult
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.repositories.database import connect, database_session, initialize_database
from styleforge.repositories.chat_repository import (
    append_message,
    get_chat_session_context,
    list_messages,
    set_chat_session_context,
)
from styleforge.services.wardrobe_retrieval import WardrobeHybridRetriever
from styleforge.tools.weather.schemas import ResolvedLocation, WeatherDay, WeatherFacts
from evals.benchmark_v1.pilot.wardrobe_policy import EvalMultiTaskWorkflow


class FrozenBenchmarkWebSearchProvider:
    """Replay one case-bound event-search fixture without network access."""

    name = "frozen-benchmark-web"
    available = True

    def __init__(self, fixture: Mapping[str, Any]) -> None:
        self.fixture = dict(fixture)

    def search(
        self,
        query: str,
        *,
        topic: str = "general",
        include_answer: bool = False,
    ) -> WebSearchResult:
        payload = dict(self.fixture.get("event_search") or {})
        record = {"tool":"event_search","query":query,"status":"unmatched"}
        if hasattr(self,"observations"):
            self.observations.append(record)
        activity = (self.fixture.get("activity") or {}).get("name") or ""
        location = self.fixture.get("location") or {}
        tokens = [activity, location.get("venue"), *re.findall(r"《([^》]+)》", activity)]
        def normalized(text: str) -> str:
            return re.sub(r"\W+", "", text).casefold()
        terms = [normalized(t) for t in tokens if t and normalized(t)]
        if not terms or not any(t in normalized(query) for t in terms):
            return WebSearchResult(query=query, results=[], answer="")
        status = str(payload.get("status") or "no_results")
        record["status"] = status
        results = [
            WebSearchHit(
                title=str(row.get("title") or ""),
                url=str(row.get("url") or ""),
                content=str(row.get("content") or ""),
            )
            for row in payload.get("results") or ()
        ]
        answer = ""
        if include_answer and status == "available" and results:
            answer = results[0].content
        if status == "no_results":
            return WebSearchResult(query=query, results=[], answer="")
        return WebSearchResult(query=query, results=results, answer=answer)


class FrozenBenchmarkWeatherProvider:
    """Replay a frozen near-term or out-of-range weather result."""

    name = "frozen-benchmark-weather"

    def __init__(self, fixture: Mapping[str, Any]) -> None:
        self.fixture = dict(fixture)
        raw = dict((self.fixture.get("weather") or {}).get("resolved_location") or {})
        self.location = ResolvedLocation(
            name=str(raw.get("name") or "测试地点"),
            country=str(raw.get("country") or "中国"),
            admin1=str(raw.get("admin1") or ""),
            latitude=float(raw.get("latitude") or 0.0),
            longitude=float(raw.get("longitude") or 0.0),
            timezone=str(raw.get("timezone") or "Asia/Shanghai"),
            source="frozen_benchmark",
            accuracy_bucket="high",
        )

    def current_date(self, timezone_name: str) -> date:
        value = str(self.fixture.get("reference_datetime") or "")
        return date.fromisoformat(value[:10])

    def resolve_location(self, query: str) -> ResolvedLocation | None:
        location = self.fixture.get("location") or {}
        keys = (location.get("city"), location.get("venue"), self.location.name)
        if any(key and key.casefold() in query.strip().casefold() for key in keys):
            return self.location.model_copy(deep=True)
        return None

    def forecast(self, location: ResolvedLocation, target_date: date) -> WeatherFacts:
        return self.forecast_range(location, target_date, target_date)

    def forecast_range(
        self,
        location: ResolvedLocation,
        start_date: date,
        end_date: date,
        *,
        granularity: str = "daily",
        period: str | None = None,
    ) -> WeatherFacts:
        raw = dict(self.fixture.get("weather") or {})
        requested = start_date.isoformat()
        record = {"tool":"weather","date":requested,"city":location.name,"status":"unmatched"}
        if hasattr(self,"observations"):
            self.observations.append(record)
        if (location.name != self.location.name or end_date != start_date
                or requested != (raw.get("requested_date") or raw.get("forecast_date") or requested)):
            return WeatherFacts.unavailable(
                requested_location=location.name, requested_date=requested,
                error_code="forecast_unavailable", error_message="请求地点或日期未命中冻结天气记录",
            )
        record["status"] = raw.get("error_code") or raw.get("status")
        if raw.get("status") != "available":
            return WeatherFacts.unavailable(
                requested_location=str(raw.get("requested_location") or location.name),
                requested_date=requested,
                error_code=str(raw.get("error_code") or "forecast_unavailable"),
                error_message=str(raw.get("error_message") or "天气数据不可用"),
            )
        day = WeatherDay(
            date=str(raw.get("forecast_date") or requested),
            temperature_min_c=raw.get("temperature_min_c"),
            temperature_max_c=raw.get("temperature_max_c"),
            precipitation_probability_percent=raw.get("precipitation_probability_percent"),
            wind_speed_kmh=raw.get("wind_speed_kmh"),
            condition=str(raw.get("condition") or ""),
        )
        return WeatherFacts(
            status="available",
            source="frozen_benchmark_weather",
            requested_location=str(raw.get("requested_location") or location.name),
            resolved_location=self.location.model_copy(deep=True),
            requested_date=requested,
            forecast_date=day.date,
            start_date=day.date,
            end_date=day.date,
            days=[day],
            temperature_min_c=day.temperature_min_c,
            temperature_max_c=day.temperature_max_c,
            precipitation_probability_percent=day.precipitation_probability_percent,
            wind_speed_kmh=day.wind_speed_kmh,
            condition=day.condition,
        )

    def reverse_geocode(
        self,
        latitude: float,
        longitude: float,
    ) -> ResolvedLocation | None:
        return self.location.model_copy(deep=True)


class ApiPilotExecutor:
    """Execute one pilot case against the isolated current production runtime."""

    def __init__(
        self,
        *,
        base_dsn: str,
        artifacts: Mapping[str, Any],
        visual_attributes: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        if not base_dsn.strip():
            raise ValueError("Pilot API runtime requires STYLEFORGE_DATABASE_DSN")
        self.base_dsn = base_dsn
        self.artifacts = artifacts
        self.visual_attributes = visual_attributes
        self.visual_items_seeded = 0
        self.image_vectors_seeded = 0
        self.context_observations = []
        self._public_vectors = None
        self.prior_business_history = []
        self.settings = Settings.from_env()
        self.schema = f"benchmark_v1_pilot_{uuid.uuid4().hex[:12]}"
        self.dsn = self._scoped_dsn(base_dsn, self.schema)
        self.case: Mapping[str, Any] | None = None
        self.user_id = ""
        self.session_id = ""
        self.turn_index = 0
        self.workflow: EvalMultiTaskWorkflow | None = None
        self.client: TestClient | None = None
        self.restart_log: list[dict[str, Any]] = []
        self._api_module: Any | None = None
        self._previous_api_state: tuple[Any, Any, Any] | None = None
        self._schema_created = False
        self._baseline_state: dict[str, Any] = {}

    @staticmethod
    def _scoped_dsn(dsn: str, schema: str) -> str:
        separator = "&" if "?" in dsn else "?"
        return f"{dsn}{separator}options=-csearch_path%3D{schema}"

    def start(self, case: Mapping[str, Any]) -> None:
        self.case = case
        self.user_id = f"pilot-{uuid.uuid5(uuid.NAMESPACE_URL, str(case['case_id']))}"
        admin = connect(self.base_dsn)
        try:
            admin.execute(f'CREATE SCHEMA "{self.schema}"')
            admin.commit()
            self._schema_created = True
        finally:
            admin.close()
        try:
            initialize_database(self.dsn)
            fixture_name = self._fixture_name(case)
            with database_session(self.dsn) as connection:
                seeded = seed_fixture(connection, fixture_name, user_id=self.user_id,
                                      visual_attributes=self.visual_attributes)
                if fixture_name == "real_public":
                    from evals.benchmark_v1.public582.vectors import public_vector_store
                    self._public_vectors = public_vector_store(seeded.items)
                    self.image_vectors_seeded = len(self._public_vectors.item_ids)
                snapshot = next(s for s in self.artifacts["closet_snapshots"]
                                if s["snapshot_id"] == case["environment"]["closet_snapshot_id"])
                frozen_items = {row["item_id"]: row for row in snapshot["items"]}
                if len(frozen_items) != len(snapshot["items"]) or set(seeded.item_ids) != set(frozen_items):
                    raise ValueError("Seeded item IDs differ from frozen closet")
                for item in seeded.items:
                    frozen_item = frozen_items[item.item_id]
                    for key in ("name", "item_type", "color", "description", "dataset_item_id", "source", "features"):
                        actual = list(item.features) if key == "features" else getattr(item, key)
                        if key in frozen_item and actual != frozen_item[key]:
                            raise ValueError(f"Frozen wardrobe mismatch: {item.item_id} {key}")
                if self.visual_attributes is not None:
                    expected = [i.item_id for i in seeded.items if i.source == "polyvore"]
                    if expected:
                        self.visual_items_seeded = connection.execute(
                            "SELECT count(*) AS n FROM catalog_items WHERE item_id = ANY(%s) "
                            "AND attributes_json::jsonb -> 'vision_analysis' -> 'attributes' <> '{}'::jsonb",
                            (expected,),
                        ).fetchone()["n"]
                        if self.visual_items_seeded != len(expected):
                            raise ValueError("Incomplete visual coverage for Polyvore items")
            self._open_runtime()
            if self.client is None:
                raise RuntimeError("Pilot API client was not initialized")
            response = self.client.post(
                f"/users/{self.user_id}/chat-sessions",
                json={"title": f"Benchmark pilot {case['case_id']}"},
            )
            if response.status_code != 201:
                raise RuntimeError(
                    f"Failed to create pilot chat session: HTTP {response.status_code}"
                )
            self.session_id = str(response.json().get("session_id") or "")
            if not self.session_id:
                raise RuntimeError("Pilot chat session response lacks session_id")
            self._seed_case_context()
            self._baseline_state = self._state_snapshot()
        except Exception:
            self.close()
            raise

    def execute_turn(self, message: str) -> dict[str, Any]:
        if self.case is None or self.client is None:
            raise RuntimeError("Pilot API runtime has not been started")
        self.turn_index += 1
        execution = dict(self.case["execution_input"])
        state_patch = self._execution_state().get("execution_input_patch") or {}
        for key, value in state_patch.items():
            current = execution.get(key)
            if current is None or current == "" or current == []:
                execution[key] = value
        use_explicit_context = self.turn_index == 1
        body: dict[str, Any] = {
            "user_id": self.user_id,
            "request": message,
            "max_results": execution["max_results"],
            "current_outfit_id": (
                execution["current_outfit_id"] or ""
                if use_explicit_context else ""
            ),
            "current_item_ids": [
                fixture_item_id(key) for key in execution["current_item_keys"]
            ] if use_explicit_context else [],
            "target_slot": (
                execution["target_slot"] or "" if use_explicit_context else ""
            ),
            "session_id": self.session_id,
            "idempotency_key": f"{self.case['case_id']}:turn:{self.turn_index}",
        }
        anchor = execution.get("anchor_item_key") if use_explicit_context else None
        if anchor:
            anchor_id = fixture_item_id(str(anchor))
            body["item_id"] = anchor_id
            body["selected_item_id"] = anchor_id
        candidate_reference = (
            execution.get("candidate_fact_reference") if use_explicit_context else None
        )
        if candidate_reference:
            body["candidate_item"] = self._candidate_item(str(candidate_reference))
        response = self.client.post("/tasks/execute", json=body)
        try:
            payload = response.json()
        except ValueError:
            payload = {"detail": response.text}
        if response.status_code != 200:
            return {
                "task_type": "",
                "status": "http_error",
                "result": {},
                "http_status": response.status_code,
                "http_error": payload,
                "internal_failure": self._latest_task_failure(),
            }
        payload["http_status"] = response.status_code
        return payload

    def _latest_task_failure(self) -> dict[str, Any]:
        """Preserve isolated-run diagnostics before the schema is dropped."""
        with database_session(self.dsn) as connection:
            row = connection.execute(
                """
                SELECT run_id, task_type, status, error_message, diagnostics_json
                FROM task_runs
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (self.user_id,),
            ).fetchone()
        if row is None:
            return {}
        diagnostics = json.loads(row["diagnostics_json"] or "{}")
        return {
            "run_id": str(row["run_id"] or ""),
            "task_type": str(row["task_type"] or ""),
            "status": str(row["status"] or ""),
            "error_message": str(row["error_message"] or ""),
            "diagnostics": diagnostics,
        }

    def restart(self, checkpoint: str, state_fixture_id: str) -> None:
        if self.case is None:
            raise RuntimeError("Pilot API runtime has not been started")
        durable_context: dict[str, Any]
        with database_session(self.dsn) as connection:
            durable_context = get_chat_session_context(
                connection,
                self.user_id,
                self.session_id,
            )
        self._close_client_and_workflow()
        self._open_runtime()
        self.restart_log.append(
            {
                "checkpoint": checkpoint,
                "restart_scope": "between_http_turns",
                "internal_checkpoint_injected": False,
                "state_fixture_id": state_fixture_id,
                "durable_context_present": bool(durable_context),
                "durable_context_keys": sorted(durable_context),
            }
        )

    def observe_state(self) -> dict[str, Any]:
        """Capture explicit before/after state for executable state oracles."""
        if self.workflow is not None:
            self.workflow.wait_for_background_tasks(timeout=30.0)
        return {
            "before": dict(self._baseline_state),
            "after": self._state_snapshot(),
        }

    def close(self) -> None:
        self._close_client_and_workflow()
        self._restore_api_state()
        if self._schema_created and re.fullmatch(
            r"benchmark_v1_pilot_[a-f0-9]{12}", self.schema
        ):
            admin = connect(self.base_dsn)
            try:
                admin.execute(f'DROP SCHEMA IF EXISTS "{self.schema}" CASCADE')
                admin.commit()
            finally:
                admin.close()
            self._schema_created = False

    def _open_runtime(self) -> None:
        llm = workflow_client_from_settings(self.settings)
        if llm is None:
            raise RuntimeError("Pilot API runtime requires DEEPSEEK_API_KEY")
        retriever = WardrobeHybridRetriever(
            embedding_dir=self.settings.embedding_dir,
            model_dir=self.settings.artifact_root / "models",
            catalog_store_factory=(lambda: self._public_vectors) if self._public_vectors is not None else None,
        )
        context_fixture = self._context_fixture()
        web_provider = (
            FrozenBenchmarkWebSearchProvider(context_fixture)
            if context_fixture is not None
            else None
        )
        weather_provider = (
            FrozenBenchmarkWeatherProvider(context_fixture)
            if context_fixture is not None
            else None
        )
        for provider in (weather_provider,web_provider):
            if provider is not None:
                provider.observations = self.context_observations
        self.workflow = EvalMultiTaskWorkflow(
            database_path=self.dsn,
            knowledge_root=self.settings.knowledge_root,
            llm_client=llm,
            wardrobe_retriever=retriever,
            web_search_provider=web_provider,
            weather_provider=weather_provider,
            today_provider=(lambda: weather_provider.current_date("Asia/Shanghai")) if weather_provider else None,
            skills_root=self.settings.knowledge_root / "skills",
            default_location=self.settings.weather_default_location,
            defer_memory_extraction=True,
            semantic_router=LlmTaskRouter(llm),
            # Benchmark runs use the same opt-in as the production API. This
            # makes SRCC measurable through the real conversation workflow
            # without changing the process-wide default.
            state_aware_context=bool(self.settings.state_aware_context),

            artifact_root=self.settings.artifact_root,
            agent_model_call_limit=self.settings.agent_model_call_limit,
            agent_time_budget_seconds=self.settings.agent_time_budget_seconds,
            agent_model_call_timeout_seconds=(
                self.settings.agent_model_call_timeout_seconds
            ),
        )
        from styleforge import api as api_module

        if self._api_module is None:
            self._api_module = api_module
            self._previous_api_state = (
                api_module.settings,
                api_module.get_multi_task_workflow,
                api_module._redis_client,
            )
        api_module.settings = replace(
            api_module.settings,
            database_dsn=self.dsn,
            redis_enabled=False,
            web_search_enabled=False,
            weather_enabled=False,
        )
        api_module.get_multi_task_workflow = lambda: self.workflow
        api_module._redis_client = None
        self.client = TestClient(api_module.app)

    def _close_client_and_workflow(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.workflow is not None:
            self.workflow.wait_for_background_tasks(timeout=30.0)
            self.workflow = None

    def _restore_api_state(self) -> None:
        if self._api_module is None or self._previous_api_state is None:
            return
        settings, workflow_getter, redis_client = self._previous_api_state
        self._api_module.settings = settings
        self._api_module.get_multi_task_workflow = workflow_getter
        self._api_module._redis_client = redis_client
        self._api_module = None
        self._previous_api_state = None

    def _fixture_name(self, case: Mapping[str, Any]) -> str:
        snapshot_id = case["environment"]["closet_snapshot_id"]
        for snapshot in self.artifacts.get("closet_snapshots") or ():
            if snapshot.get("snapshot_id") == snapshot_id:
                return str(snapshot["fixture_name"])
        raise KeyError(f"Missing closet snapshot artifact: {snapshot_id}")

    def _candidate_item(self, reference: str) -> dict[str, Any]:
        if self.case is None:
            raise RuntimeError("Pilot API runtime has not been started")
        evidence_id = self.case["environment"]["evidence_bundle_id"]
        for bundle in self.artifacts.get("evidence_bundles") or ():
            if bundle.get("evidence_bundle_id") != evidence_id:
                continue
            for fact in bundle.get("facts") or ():
                if fact.get("reference") != reference:
                    continue
                value = fact.get("payload") or {}
                payload = value.get("payload") if isinstance(value, dict) else {}
                payload = payload if isinstance(payload, dict) else {}
                fact_id = str(value.get("fact_id") or reference.split(":", 1)[-1])
                return {
                    "item_id": f"pilot-candidate-{fact_id}",
                    "name": str(payload.get("name") or payload.get("title") or fact_id),
                    "item_type": str(
                        payload.get("item_type") or payload.get("category") or "unknown"
                    ),
                    "color": str(payload.get("color") or ""),
                    "description": json.dumps(payload, ensure_ascii=False)[:1000],
                }
        candidate = (self._execution_state().get("session_context") or {}).get(
            "candidate_item"
        )
        if isinstance(candidate, Mapping) and candidate.get("reference") == reference:
            return {
                "item_id": str(candidate.get("item_id") or ""),
                "name": str(candidate.get("name") or ""),
                "item_type": str(candidate.get("item_type") or "unknown"),
                "color": str(candidate.get("color") or ""),
                "description": json.dumps(dict(candidate), ensure_ascii=False)[:1000],
            }
        raise KeyError(f"Missing candidate fact artifact: {reference}")

    def _execution_state(self) -> dict[str, Any]:
        if self.case is None:
            return {}
        case_id = str(self.case["case_id"])
        states = self.artifacts.get("execution_states") or {}
        if isinstance(states, Mapping):
            value = states.get(case_id)
            return dict(value) if isinstance(value, Mapping) else {}
        for value in states:
            if isinstance(value, Mapping) and value.get("case_id") == case_id:
                return dict(value)
        return {}

    def _context_fixture(self) -> dict[str, Any] | None:
        if self.case is None:
            return None
        context = (self.case.get("scenario") or {}).get("context") or {}
        fixture_id = str(context.get("context_fixture_id") or "")
        if not fixture_id:
            return None
        fixtures = self.artifacts.get("context_fixtures") or {}
        if isinstance(fixtures, Mapping):
            value = fixtures.get(fixture_id)
            return dict(value) if isinstance(value, Mapping) else None
        for value in fixtures:
            if isinstance(value, Mapping) and value.get("fixture_id") == fixture_id:
                return dict(value)
        return None

    @staticmethod
    def _item_ids(keys: Any) -> list[str]:
        return [fixture_item_id(str(key)) for key in (keys or ())]

    def _materialize_result_json(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self._materialize_result_json(item) for item in value]
        if not isinstance(value, Mapping):
            return value
        materialized = {
            str(key): self._materialize_result_json(item)
            for key, item in value.items()
            if key != "item_keys"
        }
        if "item_keys" in value:
            materialized["item_ids"] = self._item_ids(value.get("item_keys"))
        return materialized

    def _seed_case_context(self) -> None:
        """Persist authored history and task state before the measured turn."""
        if self.case is None:
            return
        state = self._execution_state()
        history = state.get("prior_turns") or self.case["conversation"].get("prior_turns") or []
        self.prior_business_history = [
            {"role": turn["role"], "content": str(turn.get("content") or "")}
            for turn in history if turn.get("role") in {"user", "assistant"}
        ]
        raw_context = dict(state.get("session_context") or {})
        execution = self.case.get("execution_input") or {}
        current_keys = raw_context.pop("current_item_keys", None)
        if current_keys is None:
            current_keys = execution.get("current_item_keys") or []
        current_outfit_id = raw_context.get("current_outfit_id")
        if current_outfit_id is None:
            current_outfit_id = execution.get("current_outfit_id") or ""
        context = dict(raw_context)
        context["current_outfit_id"] = str(current_outfit_id or "")
        context["current_item_ids"] = self._item_ids(current_keys)
        if "locked_item_keys" in context:
            context["locked_item_ids"] = self._item_ids(context.pop("locked_item_keys"))
        if "selected_item_keys" in context:
            context["selected_item_ids"] = self._item_ids(
                context.pop("selected_item_keys")
            )
        if "adjustment_ledger" in context:
            context["adjustment_ledger"] = self._materialize_result_json(
                context["adjustment_ledger"]
            )
        candidates = []
        for candidate in context.get("current_candidates") or []:
            materialized = dict(candidate)
            if "item_keys" in materialized:
                materialized["item_ids"] = self._item_ids(materialized.pop("item_keys"))
            candidates.append(materialized)
        if candidates:
            context["current_candidates"] = candidates
        with database_session(self.dsn) as connection:
            for index, turn in enumerate(history, start=1):
                role = str(turn.get("role") or "")
                content = str(turn.get("content") or "").strip()
                if role not in {"user", "assistant"} or not content:
                    continue
                append_message(
                    connection,
                    session_id=self.session_id,
                    user_id=self.user_id,
                    role=role,
                    content=content,
                    task_type=str(turn.get("task_type") or ""),
                    run_id=str(turn.get("run_id") or f"seed-{self.case['case_id']}-{index}"),
                    result_json=(
                        self._materialize_result_json(turn["result_json"])
                        if isinstance(turn.get("result_json"), Mapping)
                        else None
                    ),
                )
            set_chat_session_context(
                connection, self.user_id, self.session_id, context
            )

    def _state_snapshot(self) -> dict[str, Any]:
        """Return stable business-state fields only, excluding timestamps."""
        with database_session(self.dsn) as connection:
            wardrobe_item_ids = sorted(
                str(row["item_id"])
                for row in connection.execute(
                    "SELECT item_id FROM wardrobe_items WHERE user_id = %s",
                    (self.user_id,),
                ).fetchall()
            )
            legacy_preferences = [
                str(row["preference_json"])
                for row in connection.execute(
                    "SELECT preference_json FROM user_preferences WHERE user_id = %s",
                    (self.user_id,),
                ).fetchall()
            ]
            long_term_preferences = [
                {
                    key: row[key]
                    for key in (
                        "dimension", "attribute", "value", "polarity", "scope_json",
                        "confidence", "support_count", "contradiction_count",
                    )
                }
                for row in connection.execute(
                    """
                    SELECT dimension, attribute, value, polarity, scope_json,
                           confidence, support_count, contradiction_count
                    FROM preference_model
                    WHERE user_id = %s AND lifecycle = 'long_term'
                    ORDER BY dimension, attribute, value, polarity, scope_json
                    """,
                    (self.user_id,),
                ).fetchall()
            ]
            task_run_count = int(connection.execute(
                "SELECT COUNT(*) AS count FROM task_runs WHERE user_id = %s",
                (self.user_id,),
            ).fetchone()["count"])
            chat_message_count = int(connection.execute(
                "SELECT COUNT(*) AS count FROM chat_messages WHERE session_id = %s",
                (self.session_id,),
            ).fetchone()["count"])
            session_context = get_chat_session_context(
                connection, self.user_id, self.session_id
            )
            messages = list_messages(connection, self.session_id)
        return {
            "wardrobe_item_ids": wardrobe_item_ids,
            "long_term_preferences": {
                "legacy": legacy_preferences,
                "model": long_term_preferences,
            },
            "task_run_count": task_run_count,
            "chat_message_count": chat_message_count,
            "message_history": [
                {
                    "role": row["role"],
                    "content": row["content"],
                    "task_type": row["task_type"],
                    "run_id": row["run_id"],
                    "has_result": isinstance(row.get("result"), dict),
                }
                for row in messages
            ],
            "session_context": session_context,
        }
