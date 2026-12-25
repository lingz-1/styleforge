"""FastAPI application for wardrobe management and multi-agent recommendations."""

from __future__ import annotations

import base64
import binascii
import asyncio
import json
import logging
import os
from time import perf_counter
import re
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from styleforge import __version__
from styleforge.common.task_events import progress, public_recovery, stream_task
from styleforge.core.config import Settings
from styleforge.core import model_api
from styleforge.repositories import task_recovery as recovery
from styleforge.common.resilience import classify,AgentTimeout,OpenCircuit,TurnExhausted
from styleforge.agentic.context.prompt_security import redact_response
from styleforge.security.principal import authenticate, check_resource, current
from styleforge.common.errors import (
    ErrorCode,
    StyleForgeError,
    error_code_for_status,
    error_payload,
    is_retryable_status,
)
from styleforge.common.observability import observability, observability_context
from styleforge.core.taxonomy import build_taxonomy
from styleforge.llm.client import (
    LlmInvalidJson,
    LlmSchemaViolation,
    LlmUnavailable,
    llm_client_from_settings,
    workflow_client_from_settings,
    llm_request_deadline,
)
from styleforge.llm.extension_prompts import EXTENSION_PROMPT_VERSION
from styleforge.integrations.embeddings.text_embedder import TextEmbedder
from styleforge.integrations.vectorstores.chroma_store import ChromaStore
from styleforge.integrations.mcp.telemetry import mcp_runtime
from styleforge.integrations.mcp.weather import build_mcp_weather_provider
from styleforge.mcp_server import build_styleforge_mcp, server_status as mcp_server_status
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.supervisor import history_lookup, turn_context, resume_state
from styleforge.models.task_session import bind_task_session, reduce_task_session
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.business_pool import database_pool, pool_metrics, pool_snapshot
from styleforge.repositories.wardrobe_repository import list_visible_item_rows
from styleforge.security.egress import request_source
from styleforge.tools.weather.schemas import (
    WeatherFacts,
    WeatherToolInput,
)
from styleforge.tools.weather import OpenMeteoProvider
from styleforge.tools.weather.client import WeatherTool
from styleforge.tools.web_search import TavilySearchProvider
from styleforge.repositories.dataset_source_repository import (
    get_source_image_root,
    list_dataset_sources,
)
from styleforge.repositories.wardrobe_import_repository import (
    commit_import_rows,
    create_import_preview,
    get_import_batch,
    list_import_rows,
    personal_image_root,
)
from styleforge.repositories.user_preferences_repository import (
    get_evaluation_weights,
    save_evaluation_weights,
)
from styleforge.repositories.chat_repository import (
    append_message,
    create_chat_session,
    delete_chat_session,
    get_chat_session,
    get_chat_session_context,
    lock_session_revision,
    list_chat_sessions,
    list_messages,
    rename_chat_session,
    set_chat_session_context,
)
from styleforge.repositories.interaction_event_repository import record_event
from styleforge.repositories.saved_outfit_repository import (
    delete_saved_outfit,
    list_saved_outfits,
    save_outfit,
)
from styleforge.repositories.preference_scope import lock_user
from styleforge.repositories.preference_model_repository import (
    get_preference,
    get_preference_by_key,
    list_preferences,
    soft_forget,
)
from styleforge.repositories.personal_embedding_repository import (
    list_retryable_personal_item_ids,
)
from styleforge.services.catalog_attributes import effective_catalog_facts
from styleforge.services.memory_aggregator import apply_evidence
from styleforge.services.memory_extractor import validate_event_scope, validate_manual_preference
from styleforge.services.memory_consolidation import consolidate_session
from styleforge.services.memory_evidence import behavior_evidence_from_event
from styleforge.repositories.task_run_repository import (
    fail_stale_task_runs,
    find_task_run_by_idempotency,
    get_task_run,
    save_task_response,
)
from styleforge.core.redis import (
    delete_session_outfit_cache,
    get_session_outfit_cache,
    redis_client_from_settings,
    set_session_outfit_cache,
)
from styleforge.agentic.context.grounding import update_thread_grounding
from styleforge.agentic.context.thread_preferences import update_thread_preferences
from styleforge.services.chat_service import (
    assistant_summary,
    cache_session_outfit,
    delivered_outfits_from_payload,
    get_session_outfit_context,
    outfit_context_from_payload,
    OUTFIT_BINDINGS_RESET_KEY,
    trim_message_payload,
)
from styleforge.repositories.srcc_repository import PostgresSRCCStore
from styleforge.services.dialogue_policy import (
    is_regenerate_outfit_request,
    reset_outfit_bindings,
)
from styleforge.services.order_import import parse_order_workbook
from styleforge.services.personal_embeddings import embed_personal_items
from styleforge.services.recommend_result_contract import (
    OUTFIT_RECOMMEND_RESULT_SCHEMA,
)
from styleforge.services.wardrobe_retrieval import WardrobeHybridRetriever
from styleforge.services.recognition_batch import (
    batch_input_path,
    delete_batch,
    get_batch,
    list_batches,
    resume_incomplete_batches,
    retry_batch,
    retry_batch_embedding,
    start_batch,
)
from styleforge.services.personal_images import bind_personal_image
from styleforge.services.wardrobe_item_service import (
    create_photo_item,
    update_personal_item,
)
from styleforge.vision.clothing_analysis import (
    attributes_to_dict,
    build_analysis_prompt,
    is_reliable_analysis,
    map_ai_type_to_item_fields,
    parse_attributes,
)
from styleforge.vision.vision_client import (
    VisionInvalidJson,
    VisionUnavailable,
    vision_client_from_settings,
)
from styleforge.workflow.task_workflow import MultiTaskWorkflow


logger = logging.getLogger(__name__)
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class TaskRoutingRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    request: str = Field(min_length=1, max_length=2000)
    current_outfit_id: str = Field(default="", max_length=128)
    has_candidate_item: bool = False
    has_anchor_item: bool = False
    has_current_items: bool = False
    task_type: TaskType | None = None


class SaveOutfitRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    outfit_id: str = Field(min_length=1, max_length=128)
    item_ids: list[str] = Field(default_factory=list, max_length=12)
    source_run_id: str = Field(default="", max_length=128)


class WardrobeItemRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=128)


class OrderWorkbookUpload(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1, max_length=30_000_000)
    default_audience: str = Field(default="", max_length=16)


class WardrobeImportSelection(BaseModel):
    row_id: str = Field(min_length=1, max_length=128)
    item_type: str | None = Field(default=None, max_length=64)
    subtype: str | None = Field(default=None, max_length=64)
    color: str | None = Field(default=None, max_length=64)
    size: str | None = Field(default=None, max_length=64)
    audience: str | None = Field(default=None, max_length=16)


class WardrobeImportCommitRequest(BaseModel):
    selections: list[WardrobeImportSelection] = Field(min_length=1, max_length=2000)
    auto_embed: bool = True


class PersonalImageUpload(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1, max_length=30_000_000)


class EvaluationWeightsRequest(BaseModel):
    weights: dict[str, float]


class PhotoItemRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1, max_length=30_000_000)
    item_type: str = Field(min_length=1, max_length=64)
    name: str = Field(default="", max_length=128)
    subtype: str = Field(default="", max_length=64)
    color: str = Field(default="", max_length=64)
    gender: str = Field(default="women", max_length=16)
    size: str = Field(default="", max_length=16)
    attributes: dict | None = None


class BatchRecognitionRequest(BaseModel):
    images: list[PersonalImageUpload] = Field(min_length=1, max_length=30)
    default_gender: str = Field(default="women", max_length=16)
    auto_embed: bool = True


class RetryPersonalEmbeddingsRequest(BaseModel):
    item_ids: list[str] = Field(default_factory=list, max_length=200)


class UpdateItemRequest(BaseModel):
    name: str | None = Field(default=None, max_length=128)
    item_type: str | None = Field(default=None, max_length=64)
    subtype: str | None = Field(default=None, max_length=64)
    color: str | None = Field(default=None, max_length=64)
    gender: str | None = Field(default=None, max_length=16)
    size: str | None = Field(default=None, max_length=16)
    attributes: dict | None = None


class ChatSessionCreate(BaseModel):
    title: str = Field(default="", max_length=128)


class ChatSessionRename(BaseModel):
    title: str = Field(min_length=1, max_length=128)


class MemoryCreate(BaseModel):
    """An explicit preference statement: a dimensioned claim the user confirms.

    Persisted as strong explicit evidence (source=explicit_statement) and
    aggregated into the preference model, which promotes it to long-term.
    """

    dimension: str = Field(default="shopping", max_length=32)
    attribute: str = Field(min_length=1, max_length=32)
    value: str = Field(min_length=1, max_length=64)
    polarity: str = Field(default="positive", pattern="^(positive|negative)$")
    strength: float = Field(default=0.9, ge=0.0, le=1.0)


class MemoryUpdate(BaseModel):
    """Direct edit of a preference row (the model is the current hypothesis)."""

    dimension: str | None = Field(default=None, min_length=1, max_length=32)
    attribute: str | None = Field(default=None, min_length=1, max_length=32)
    value: str | None = Field(default=None, min_length=1, max_length=64)
    polarity: str | None = Field(default=None, pattern="^(positive|negative)$")
    lifecycle: str | None = Field(
        default=None,
        pattern="^(short_term|long_term_candidate|long_term)$",
    )


class BehaviorEventCreate(BaseModel):
    """A raw user behavior event reported by the front end / instrumentation."""

    event_type: str = Field(min_length=1, max_length=40)
    item_id: str = Field(default="", max_length=128)
    context: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, Any] = Field(default_factory=dict)


_model_defaults = Settings.from_env()
settings = model_api.apply(_model_defaults, model_api.read())
API_STARTED_AT = datetime.now(timezone.utc).isoformat()
initialize_database(settings.database_dsn)
_wardrobe_retriever = WardrobeHybridRetriever(
    embedding_dir=settings.embedding_dir,
    model_dir=settings.artifact_root / "models",
)
# Optional Redis session-outfit cache (disabled/unreachable -> None, degraded).
_redis_client = redis_client_from_settings(settings)
_recovered_database_dsns: set[str] = set()
_direct_weather_provider = (
    OpenMeteoProvider(timeout=settings.weather_timeout)
    if settings.weather_enabled and settings.weather_provider == "open-meteo"
    else None
)
_weather_provider = (
    build_mcp_weather_provider(settings)
    if _direct_weather_provider is not None
    and settings.mcp_enabled
    and settings.mcp_weather_enabled
    else _direct_weather_provider
)
_styleforge_mcp = build_styleforge_mcp()
_styleforge_mcp.settings.streamable_http_path = "/"
_styleforge_mcp_http_app = _styleforge_mcp.streamable_http_app()
_mcp_lifespan_started = False


def _renew_mcp_http_runtime(_app: FastAPI) -> None:
    """Replace a consumed MCP session manager before an app restart.

    MCP session managers intentionally run only once. Production normally has
    one lifespan, while tests, embedded ASGI hosts, and local reloaders may
    start the same FastAPI object more than once. A fresh FastMCP instance
    preserves that supported lifecycle without weakening the SDK guard.
    """
    global _styleforge_mcp, _styleforge_mcp_http_app

    _styleforge_mcp = build_styleforge_mcp()
    _styleforge_mcp.settings.streamable_http_path = "/"
    _styleforge_mcp_http_app = _styleforge_mcp.streamable_http_app()
    for route in _app.routes:
        if getattr(route, "path", "") == "/mcp":
            route.app = _styleforge_mcp_http_app
            return


def _sweep_interrupted(dsn):
    with database_session(dsn) as connection:
        fail_stale_task_runs(connection)
        recovery.sweep(connection)


async def _recovery_watch(dsn):
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.to_thread(_sweep_interrupted,dsn)
        except Exception as exc:
            logger.warning("task_recovery_scan_failed error_type=%s",type(exc).__name__)


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    global _mcp_lifespan_started

    if _mcp_lifespan_started:
        _renew_mcp_http_runtime(_app)
    _mcp_lifespan_started = True
    async with AsyncExitStack() as stack:
        stack.enter_context(database_pool(settings.database_dsn))
        await stack.enter_async_context(_styleforge_mcp.session_manager.run())
        if settings.database_dsn not in _recovered_database_dsns:
            with database_session(settings.database_dsn) as connection:
                recovered_task_count = fail_stale_task_runs(connection)
                recovery.sweep(connection)
            if recovered_task_count:
                logger.warning(
                    "stale_task_runs_failed count=%s", recovered_task_count
                )
            resume_incomplete_batches(
                vision_client=vision_client_from_settings(settings),
                database_path=settings.database_dsn,
                artifact_root=settings.artifact_root,
                model_dir=settings.artifact_root / "models",
            )
            _recovered_database_dsns.add(settings.database_dsn)
        if settings.preload_fashionclip:
            warmup = await asyncio.to_thread(_wardrobe_retriever.warmup)
            if warmup.get("ready"):
                logger.info("fashionclip_warmup_complete duration_ms=%s", warmup["warmup_ms"])
            else:
                logger.warning(
                    "fashionclip_warmup_degraded errors=%s",
                    warmup.get("warmup_errors") or [warmup.get("last_error")],
                )
        watcher = asyncio.create_task(_recovery_watch(settings.database_dsn))
        try:
            yield
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


app = FastAPI(
    dependencies=[Depends(check_resource)],
    title="StyleForge API",
    version=__version__,
    description="Local-first multi-agent personal wardrobe styling API.",
    lifespan=_app_lifespan,
)


def _local_model_access(request: Request):
    from urllib.parse import urlsplit
    origin = request.headers.get("origin")
    hosts = {"127.0.0.1", "localhost", "::1"}
    if request.client and request.client.host == "testclient":
        hosts.add("testserver")
    if (current.get().mode != "local" or request.url.hostname not in hosts
            or request.headers.get("X-StyleForge-Settings") != "1"
            or request.headers.get("sec-fetch-site") == "cross-site"
            or (origin and urlsplit(origin).hostname not in hosts)):
        raise HTTPException(403, "模型配置仅允许本机本地模式访问")


@app.get("/settings/models", dependencies=[Depends(_local_model_access)])
def get_model_settings():
    with model_api.LOCK:
        return model_api.describe(_model_defaults, settings, model_api.read())


@app.post("/settings/models/test", dependencies=[Depends(_local_model_access)])
def test_model_connection(payload: model_api.Selection):
    try:
        picked = model_api.select(_model_defaults, settings, payload)
        kind=payload.kind.removesuffix("_backup")
        candidate = model_api.apply(_model_defaults, {kind: picked})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    try:
        passed = model_api.probe(candidate, kind)
    except Exception as exc:
        status = getattr(getattr(exc.__cause__, "response", None), "status_code", None)
        message = {401:"密钥无效", 403:"服务拒绝访问，请检查权限和计费", 429:"请求受限，请检查配额"}.get(
            status, "连接失败，请检查地址、密钥、模型权限与服务状态")
        raise HTTPException(502, message) from None
    if not passed:
        raise HTTPException(502, "服务已响应，但模型没有通过功能测试")
    return {"ok": True}


def _change_model(kind, payload=None):
    global settings
    with model_api.LOCK:
        data = model_api.read()
        try:
            if payload is None:
                data.pop(kind, None)
            else:
                data[kind] = model_api.select(_model_defaults, settings, payload)
            candidate = model_api.apply(_model_defaults, data)
            if payload is not None:
                role=kind.removesuffix("_backup")
                primary=model_api.config(candidate, role)
                backup=model_api.config(candidate, role+"_backup")
                if (backup["base_url"] and backup["base_url"].rstrip("/")==primary["base_url"].rstrip("/")
                        and backup["model"]==primary["model"]):
                    raise ValueError("主备模型必须使用不同的服务地址或模型名称")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        model_api.write(data)
        settings = candidate
        get_multi_task_workflow.cache_clear()
        return model_api.describe(_model_defaults, settings, data)


@app.put("/settings/models", dependencies=[Depends(_local_model_access)])
def save_model_settings(payload: model_api.Selection):
    return _change_model(payload.kind, payload)


@app.delete("/settings/models/{kind}", dependencies=[Depends(_local_model_access)])
def reset_model_settings(kind: str):
    if kind not in {"vision", "text","vision_backup","text_backup"}:
        raise HTTPException(404, "未知模型类型")
    return _change_model(kind)


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", "")
    return value if value else uuid.uuid4().hex


def _error_response(
    request: Request,
    *,
    status_code: int,
    detail: Any,
    code: ErrorCode | str,
    message: str,
    retryable: bool,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    request_id = _request_id(request)
    code_value = code.value if isinstance(code, ErrorCode) else str(code)
    observability.record_error(
        code=code_value,
        component="api",
        retryable=retryable,
        request_id=request_id,
        method=request.method,
        path=getattr(request.scope.get("route"), "path", "unmatched"),
        status_code=status_code,
    )
    return JSONResponse(
        status_code=status_code,
        content=error_payload(
            detail=detail,
            code=code,
            message=message,
            request_id=request_id,
            retryable=retryable,
            details=details,
        ),
        headers={"X-Request-ID": request_id},
    )


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """Attach one safe correlation id to every response and server log."""
    incoming = request.headers.get("X-Request-ID", "").strip()
    request.state.request_id = (
        incoming if _REQUEST_ID_PATTERN.fullmatch(incoming) else uuid.uuid4().hex
    )
    started_at = perf_counter()
    observability.request_started()
    try:
        with observability_context(request_id=request.state.request_id):
            response = await call_next(request)
    except Exception:
        observability.request_finished(
            status_code=500,
            duration_ms=(perf_counter() - started_at) * 1000.0,
        )
        raise
    observability.request_finished(
        status_code=response.status_code,
        duration_ms=(perf_counter() - started_at) * 1000.0,
    )
    response.headers["X-Request-ID"] = request.state.request_id
    return response


@app.middleware("http")
async def authenticate_request(request: Request, call_next):
    try:
        principal = authenticate(request)
    except HTTPException as error:
        logging.getLogger(__name__).warning("security.deny status=%s", error.status_code)
        return JSONResponse({"detail": error.detail}, status_code=error.status_code,
                            headers=error.headers)
    binding = current.set(principal)
    try:
        return await call_next(request)
    finally:
        current.reset(binding)


@app.exception_handler(StyleForgeError)
async def styleforge_error_handler(request: Request, error: StyleForgeError) -> JSONResponse:
    details = dict(error.details)
    observed_usage = getattr(error.__cause__, "llm_usage", None)
    if isinstance(observed_usage, dict):
        # Public errors expose aggregate costs only, never prompts, model
        # responses, validation inputs, trace examples, or provider secrets.
        counts = {key: value for key in ("logical_calls", "provider_attempts", "provider_retries",
                                         "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms")
                  if isinstance(value := observed_usage.get(key), (int, float)) and not isinstance(value, bool)}
        counts["provider_diagnostics_complete"] = observed_usage.get("provider_diagnostics_complete") is True
        details["llm_usage"] = {"foreground": counts}
    if error.status_code >= 500:
        logger.warning(
            "request_failed request_id=%s code=%s path=%s status=%s",
            _request_id(request),
            error.code.value,
            request.url.path,
            error.status_code,
        )
    return _error_response(
        request,
        status_code=error.status_code,
        detail=error.message,
        code=error.code,
        message=error.message,
        retryable=error.retryable,
        details=details,
    )


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(
    request: Request,
    error: StarletteHTTPException,
) -> JSONResponse:
    code = error_code_for_status(error.status_code)
    message = error.detail if isinstance(error.detail, str) else "请求处理失败"
    return _error_response(
        request,
        status_code=error.status_code,
        detail=error.detail,
        code=code,
        message=message,
        retryable=is_retryable_status(error.status_code),
    )


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    return _error_response(
        request,
        status_code=422,
        detail=[{"loc": e["loc"], "type": e["type"]} for e in error.errors()],
        code=ErrorCode.VALIDATION_ERROR,
        message="请求参数不合法",
        retryable=False,
    )


@app.exception_handler(psycopg.IntegrityError)
async def database_integrity_error_handler(
    request: Request,
    error: psycopg.IntegrityError,
) -> JSONResponse:
    logger.warning(
        "database_integrity_error request_id=%s path=%s error_type=%s",
        _request_id(request),
        request.url.path,
        type(error).__name__,
    )
    return _error_response(
        request,
        status_code=409,
        detail="数据状态冲突",
        code=ErrorCode.CONFLICT,
        message="数据状态冲突",
        retryable=False,
    )


@app.exception_handler(psycopg.OperationalError)
async def database_operational_error_handler(
    request: Request,
    error: psycopg.OperationalError,
) -> JSONResponse:
    logger.error(
        "database_unavailable request_id=%s path=%s error_type=%s",
        _request_id(request),
        request.url.path,
        type(error).__name__,
        exc_info=(type(error), error, error.__traceback__),
    )
    return _error_response(
        request,
        status_code=503,
        detail="数据库暂时不可用，请稍后重试",
        code=ErrorCode.DATABASE_ERROR,
        message="数据库暂时不可用，请稍后重试",
        retryable=True,
    )


@app.exception_handler(psycopg.DatabaseError)
async def database_error_handler(
    request: Request,
    error: psycopg.DatabaseError,
) -> JSONResponse:
    logger.error(
        "database_request_failed request_id=%s path=%s error_type=%s",
        _request_id(request),
        request.url.path,
        type(error).__name__,
        exc_info=(type(error), error, error.__traceback__),
    )
    return _error_response(
        request,
        status_code=500,
        detail="数据库操作失败，请使用请求编号排查",
        code=ErrorCode.DATABASE_ERROR,
        message="数据库操作失败，请使用请求编号排查",
        retryable=False,
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, error: Exception) -> JSONResponse:
    request_id = _request_id(request)
    if isinstance(error, TimeoutError):
        status_code = 504
        code = ErrorCode.UPSTREAM_TIMEOUT
        message = "依赖服务响应超时，请稍后重试"
        retryable = True
    elif isinstance(error, ConnectionError):
        status_code = 503
        code = ErrorCode.DEPENDENCY_UNAVAILABLE
        message = "依赖服务暂时不可用，请稍后重试"
        retryable = True
    else:
        status_code = 500
        code = ErrorCode.INTERNAL_ERROR
        message = "系统内部错误，请使用请求编号排查"
        retryable = False
    logger.error(
        "unhandled_request_error request_id=%s code=%s path=%s",
        request_id,
        code.value,
        request.url.path,
        exc_info=(type(error), error, error.__traceback__),
    )
    return _error_response(
        request,
        status_code=status_code,
        detail=message,
        code=code,
        message=message,
        retryable=retryable,
    )


_knowledge_chroma: dict[str, Any] = {}


def _ensure_knowledge_chroma() -> tuple[Any, Any] | None:
    """Lazily build the Chroma store + text embedder; ``None`` on any failure.

    Mirrors ``_ensure_vision``: a missing/empty index or a model-load failure
    degrades knowledge retrieval to keyword matching rather than failing the
    request. Text embedding prefers CUDA and falls back to CPU.
    """
    if _knowledge_chroma.get("attempted"):
        return _knowledge_chroma.get("value")
    _knowledge_chroma["attempted"] = True
    try:
        store = ChromaStore(settings.chroma_dir)
        try:
            embedder = TextEmbedder(
                settings.artifact_root / "models", device="cuda", precision="float16"
            )
        except Exception as error:
            logger.warning("knowledge_embedder_cuda_fallback error_type=%s", type(error).__name__)
            embedder = TextEmbedder(
                settings.artifact_root / "models", device="cpu", precision="float32"
            )
        value: tuple[Any, Any] | None = (store, embedder)
    except Exception as error:
        logger.warning("knowledge_vector_retrieval_disabled error_type=%s", type(error).__name__)
        value = None
    _knowledge_chroma["value"] = value
    return value


@lru_cache(maxsize=1)
def get_multi_task_workflow() -> MultiTaskWorkflow:
    chroma = _ensure_knowledge_chroma()
    if chroma is not None:
        _wardrobe_retriever.attach_text_embedder(chroma[1])
    llm = workflow_client_from_settings(settings)
    vision = vision_client_from_settings(settings)
    return MultiTaskWorkflow(
        database_path=settings.database_dsn,
        knowledge_root=settings.knowledge_root,
        llm_client=llm,
        chroma_store=chroma[0] if chroma else None,
        text_embedder=chroma[1] if chroma else None,
        wardrobe_retriever=_wardrobe_retriever,
        web_search_provider=(
            TavilySearchProvider(
                api_key=settings.tavily_api_key,
                timeout=settings.web_search_timeout,
                max_results=settings.web_search_max_results,
            )
            if settings.web_search_enabled
            else None
        ),
        # Agentic recommend ``get_weather`` tool + Task Skill root (mirrors the
        # legacy graph's weather gating; ``WeatherTool`` is not needed here).
        weather_provider=_weather_provider,
        skills_root=settings.knowledge_root / "skills",
        # H3a-3 grounding: the global default city (used when neither device nor
        # profile pins the user's location) mirrors the legacy weather gate.
        default_location=settings.weather_default_location,
        defer_memory_extraction=True,
        semantic_router=LlmTaskRouter(llm) if llm is not None else None,

        vision_client=vision,
        image_root=settings.image_root,
        artifact_root=settings.artifact_root,
        agent_model_call_limit=settings.agent_model_call_limit,
        state_aware_context=settings.state_aware_context,
        agent_time_budget_seconds=settings.agent_time_budget_seconds,
        agent_model_call_timeout_seconds=settings.agent_model_call_timeout_seconds,
    )


def _catalog_row_to_dict(row) -> dict[str, Any]:
    from styleforge.repositories.lookup_profile import read_profile
    facts = effective_catalog_facts(color=row["color"], features=json.loads(row["features_json"] or "[]"),
                                    attributes_json=row["attributes_json"])
    return {
        "item_id": row["item_id"],
        "source": row["source"],
        "gender": row["gender"],
        "item_type": row["item_type"],
        "main_category": row["main_category"],
        "name": row["name"],
        "color": facts.color,
        "color_source": facts.color_source,
        "attribute_confidence": facts.confidence,
        "description": row["description"],
        "visual_description": facts.visual_description,
        "visual_description_source": "image_inference_not_functional_proof",
        "features": list(facts.features),
        "feature_sources": facts.feature_sources,
        "relative_image_path": row["relative_image_path"],
        "image_status": row["image_status"],
        "embedding_status": row["embedding_status"],
        "attributes": facts.attributes,
        "lookup_profile": read_profile(row),
        "image_url": f"/items/{row['item_id']}/image",
    }


def _decode_base64(content: str, *, maximum_bytes: int) -> bytes:
    try:
        payload = base64.b64decode(content, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(status_code=422, detail="Invalid base64 payload") from error
    if len(payload) > maximum_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file is too large")
    return payload


@app.get("/health")
def health() -> dict[str, Any]:
    embedding_manifest = settings.embedding_dir / "manifest.json"
    index_manifest = settings.index_dir / "manifest.json"
    model_root = settings.artifact_root / "models"
    with database_session(settings.database_dsn) as connection:
        catalog_count = connection.execute("SELECT COUNT(*) FROM catalog_items").fetchone()[0]
        ready_count = connection.execute(
            "SELECT COUNT(*) FROM catalog_items WHERE embedding_status = 'ready'"
        ).fetchone()[0]
        personal_embedding_count = connection.execute(
            "SELECT COUNT(*) FROM personal_item_embeddings"
        ).fetchone()[0]
        source_counts = {
            row["source"]: row["count"]
            for row in connection.execute(
                "SELECT source, COUNT(*) AS count FROM catalog_items GROUP BY source"
            )
        }
        image_sources = {
            row["source"]: {
                "image_root": row["image_root"],
                "available": Path(row["image_root"]).is_dir(),
            }
            for row in list_dataset_sources(connection)
        }
        if settings.image_root is not None and "polyvore" not in image_sources:
            image_sources["polyvore"] = {
                "image_root": str(settings.image_root),
                "available": settings.image_root.is_dir(),
                "configuration": "environment_fallback",
            }
    wardrobe_retrieval = {
        **_wardrobe_retriever.runtime_status(),
        "model_artifacts_available": (
            (model_root / "config.json").is_file()
            and (model_root / "model.safetensors").is_file()
        ),
        "catalog_embeddings_available": embedding_manifest.is_file(),
        "catalog_embedding_items": ready_count,
        "personal_embedding_items": personal_embedding_count,
    }
    wardrobe_retrieval["semantic_artifacts_available"] = bool(
        wardrobe_retrieval["model_artifacts_available"]
        and (
            wardrobe_retrieval["catalog_embeddings_available"]
            or personal_embedding_count > 0
        )
    )
    return {
        "status": "ok",
        "api_started_at": API_STARTED_AT,
        "extension_prompt_version": EXTENSION_PROMPT_VERSION,
        "outfit_recommend_result_schema": OUTFIT_RECOMMEND_RESULT_SCHEMA,
        "weather": {
            "enabled": settings.weather_enabled,
            "provider": getattr(_weather_provider, "name", settings.weather_provider),
            "mcp_primary": bool(
                settings.mcp_enabled
                and settings.mcp_weather_enabled
                and _weather_provider is not None
            ),
            "default_location_configured": bool(
                settings.weather_default_location
            ),
            "location_max_age_seconds": settings.location_max_age_seconds,
            "location_max_accuracy_m": settings.location_max_accuracy_m,
            "reverse_geocode_configured": bool(
                settings.reverse_geocode_endpoint
            ),
        },
        "mcp": {
            "client": mcp_runtime.snapshot(),
            "server": mcp_server_status(),
        },
        "database": {"backend": "postgresql", "status": "connected"},
        "database_pool": pool_snapshot(settings.database_dsn),
        "observability": observability.snapshot(),
        "wardrobe_retrieval": wardrobe_retrieval,
        "catalog_items": catalog_count,
        "embedding_ready_items": ready_count,
        "personal_embedding_items": personal_embedding_count,
        "catalog_items_by_source": source_counts,
        "image_sources": image_sources,
        "embedding_manifest_available": embedding_manifest.is_file(),
        "index_manifest_available": index_manifest.is_file(),
        "image_root_configured": bool(image_sources),
    }


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> PlainTextResponse:
    """Expose process-local, low-cardinality metrics for Prometheus scraping."""
    queue_metrics = ""
    try:
        with database_session(settings.database_dsn) as c:
            queue_metrics = recovery.metrics(c)
    except Exception:
        logger.warning("recovery_metrics_unavailable")
    return PlainTextResponse(
        observability.render_prometheus() + "\n" + queue_metrics + "\n" + pool_metrics(settings.database_dsn),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/mcp/status")
def mcp_status() -> dict[str, Any]:
    """Safe MCP client/server topology and bounded call telemetry."""
    return {
        "client": mcp_runtime.snapshot(),
        "server": mcp_server_status(),
    }


@app.get("/weather/now")
def weather_now(
    location: str | None = Query(default=None, max_length=160),
    latitude: float | None = Query(default=None, ge=-90, le=90),
    longitude: float | None = Query(default=None, ge=-180, le=180),
) -> dict[str, Any]:
    """Today's weather for the device location, a named location, or the default city.

    The home card fetches this on load: device coordinates (when the user has
    granted geolocation) take priority, then an explicit city name, then the
    configured default city. An honest ``unavailable`` payload is returned
    instead of a 500 when nothing is resolvable.
    """
    has_location = bool((location or "").strip())
    has_lat = latitude is not None
    has_lon = longitude is not None
    if has_location and (has_lat or has_lon):
        raise HTTPException(
            status_code=422, detail="location 与坐标互斥，只能提供其中一种"
        )
    if has_lat != has_lon:
        raise HTTPException(
            status_code=422, detail="latitude 和 longitude 必须同时提供"
        )

    today_iso = date.today().isoformat()
    provider = get_multi_task_workflow().weather_provider
    tool = None if provider is None else WeatherTool(provider)
    if tool is None:
        return WeatherFacts.unavailable(
            requested_location="",
            requested_date=today_iso,
            error_code="weather_disabled",
            error_message="天气功能未启用",
        ).model_dump(mode="json")

    if has_location:
        tool_input = WeatherToolInput(location=location.strip(), date=today_iso)
    elif has_lat:
        tool_input = WeatherToolInput(
            latitude=latitude,
            longitude=longitude,
            date=today_iso,
        )
    elif settings.weather_default_location:
        tool_input = WeatherToolInput(
            location=settings.weather_default_location,
            date=today_iso,
        )
    else:
        return WeatherFacts.unavailable(
            requested_location="",
            requested_date=today_iso,
            error_code="location_required",
            error_message="未提供地点，也未配置默认城市（STYLEFORGE_DEFAULT_LOCATION）",
        ).model_dump(mode="json")

    facts = tool(tool_input)
    return facts.model_dump(mode="json")


@app.get("/preferences/{user_id}/evaluation")
def get_user_evaluation_weights(user_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        weights = get_evaluation_weights(connection, user_id)
    return {"user_id": user_id, "weights": weights}


@app.put("/preferences/{user_id}/evaluation")
def put_user_evaluation_weights(
    user_id: str,
    request: EvaluationWeightsRequest,
) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        normalized = save_evaluation_weights(connection, user_id, request.weights)
    # Weak explicit signal: which dimensions the user emphasizes.
    _try_behavior_event(
        user_id=user_id,
        event_type="explicit_preference",
        features={
            "dimension": "shopping",
            "attribute": "evaluation_weight",
            "value": ",".join(sorted(request.weights)),
            "polarity": "positive",
            "strength": 0.3,
        },
    )
    return {"user_id": user_id, "weights": normalized}


def _fold_behavior_event(
    connection,
    user_id: str,
    event_type: str,
    *,
    item_id: str = "",
    context: dict[str, Any] | None = None,
    features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record one raw behavior event, then fold its evidence into the model."""
    event = record_event(
        connection,
        user_id,
        event_type,
        item_id=item_id,
        context=context,
        features=features,
    )
    evidence = behavior_evidence_from_event(connection, event)
    apply_evidence(
        connection, user_id, evidence, observed_at=event["created_at"],
        origin_id=f"event:{event['event_id']}",
    )
    return event


def _try_behavior_event(
    *,
    user_id: str,
    event_type: str,
    item_id: str = "",
    context: dict[str, Any] | None = None,
    features: dict[str, Any] | None = None,
) -> None:
    """Best-effort instrumentation: memory recording never breaks the request."""
    try:
        with database_session(settings.database_dsn) as connection:
            _fold_behavior_event(
                connection,
                user_id,
                event_type,
                item_id=item_id,
                context=context,
                features=features,
            )
    except Exception as error:
        logger.warning(
            "behavior_event_dropped user_id=%s event_type=%s error_type=%s",
            user_id,
            event_type,
            type(error).__name__,
        )


@app.get("/preferences/{user_id}/memories")
def list_user_memories(
    user_id: str,
    lifecycle: str | None = Query(default=None, max_length=32),
) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        preferences = list_preferences(connection, user_id, lifecycle=lifecycle, limit=None)
    return {"user_id": user_id, "count": len(preferences), "memories": preferences}


@app.post("/preferences/{user_id}/memories", status_code=201)
def create_user_memory(user_id: str, request: MemoryCreate) -> dict[str, Any]:
    """Record a user-confirmed wardrobe preference."""
    try:
        validate_manual_preference(
            request.dimension.strip().lower(), request.attribute.strip().lower(),
            request.value.strip().lower(),
        )
        with database_session(settings.database_dsn) as connection:
            event = _fold_behavior_event(
                connection,
                user_id,
                "explicit_preference",
                features={
                    "dimension": request.dimension.strip().lower(),
                    "attribute": request.attribute.strip().lower(),
                    "value": request.value.strip().lower(),
                    "polarity": request.polarity,
                    "strength": request.strength,
                },
            )
            preference = get_preference_by_key(
                connection,
                user_id,
                request.dimension.strip().lower(),
                request.attribute.strip().lower(),
                request.value.strip().lower(),
                scope={"type": "global"},
            )
            if preference is None:
                raise ValueError("无法保存该偏好")
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"event_id": event["event_id"], "preference": preference}


@app.patch("/preferences/{user_id}/memories/{preference_id}")
def update_user_memory(
    user_id: str,
    preference_id: int,
    request: MemoryUpdate,
) -> dict[str, Any]:
    """Record explicit corrections so that consolidation cannot undo an edit."""
    try:
        with database_session(settings.database_dsn) as connection:
            lock_user(connection, user_id)
            preference = get_preference(connection, user_id, preference_id)
            if not preference or not preference["active"]:
                raise HTTPException(status_code=404, detail="Memory not found")
            dimension = (request.dimension or preference["dimension"]).strip().lower()
            attribute = (request.attribute or preference["attribute"]).strip().lower()
            value = (request.value or preference["value"]).strip().lower()
            if attribute == "item":
                from styleforge.services.memory_evidence import validate_item_references
                validate_item_references(connection, user_id, [value])
                if dimension != "garment":
                    raise ValueError("无效的衣物偏好")
            else:
                validate_manual_preference(dimension, attribute, value)
            scope = preference["scope"]
            apply_evidence(connection, user_id, [{
                "dimension": dimension, "attribute": attribute, "value": value,
                "polarity": request.polarity or preference["polarity"], "scope": scope,
                "strength": 1.0, "source": "explicit_correction",
                "lifecycle_override": request.lifecycle or "",
            }], origin_id=f"correction:{uuid.uuid4()}")
            updated = get_preference_by_key(
                connection, user_id, dimension, attribute, value, scope=scope,
            )
            if updated is None:
                raise ValueError("无法保存该偏好")
            if updated["preference_id"] != preference_id:
                soft_forget(connection, user_id, preference_id)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return updated


@app.delete("/preferences/{user_id}/memories/{preference_id}")
def forget_user_memory(user_id: str, preference_id: int) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        if not soft_forget(connection, user_id, preference_id):
            raise HTTPException(status_code=404, detail="Memory not found")
    return {"preference_id": preference_id, "forgotten": True}


@app.post("/users/{user_id}/events", status_code=201)
def record_user_event(user_id: str, request: BehaviorEventCreate) -> dict[str, Any]:
    """Record one raw behavior event and fold its deterministic evidence in.

    Front-end interaction buttons (adopt / replace / reject / feedback) and the
    existing endpoints' instrumentation both go through this path.
    """
    try:
        features, context = dict(request.features), dict(request.context)
        fields = {"occasions", "seasons", "formality", "conditions"}
        if fields.intersection(context):
            clean = validate_event_scope({k: context[k] for k in fields if k in context})
            context.update({k: clean[k] for k in fields if k in context})
        if request.event_type == "explicit_preference":
            features = {
                key: features[key] for key in (
                    "dimension", "attribute", "value", "polarity", "strength", "scope"
                ) if key in features
            }
            dimension = str(features.get("dimension") or "shopping").strip().lower()
            attribute = str(features.get("attribute") or "").strip().lower()
            value = str(features.get("value") or "").strip().lower()
            validate_manual_preference(dimension, attribute, value)
            features.update(dimension=dimension, attribute=attribute, value=value)
            features["scope"] = validate_event_scope(features.get("scope", {}))
            context = {}
        with database_session(settings.database_dsn) as connection:
            return _fold_behavior_event(
                connection,
                user_id,
                request.event_type,
                item_id=request.item_id,
                context=context,
                features=features,
            )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/users/{user_id}/chat-sessions", status_code=201)
def create_user_chat_session(
    user_id: str,
    request: ChatSessionCreate,
) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        title = request.title.strip()
        if not title:
            session_count = connection.execute(
                "SELECT COUNT(*) FROM chat_sessions WHERE user_id = %s",
                (user_id,),
            ).fetchone()[0]
            title = f"会话 {session_count + 1}"
        session = create_chat_session(connection, user_id=user_id, title=title)
    return session


@app.get("/users/{user_id}/chat-sessions")
def list_user_chat_sessions(user_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        sessions = list_chat_sessions(connection, user_id)
    return {"user_id": user_id, "count": len(sessions), "sessions": sessions}


@app.get("/chat-sessions/{session_id}")
def get_user_chat_session(
    session_id: str,
    user_id: str = Query(min_length=1, max_length=128),
) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        session = get_chat_session(connection, user_id, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Chat session not found")
        messages = list_messages(connection, session_id)
    return redact_response({**session, "messages": messages})


@app.patch("/chat-sessions/{session_id}")
def rename_user_chat_session(
    session_id: str,
    request: ChatSessionRename,
    user_id: str = Query(min_length=1, max_length=128),
) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        session = rename_chat_session(connection, user_id, session_id, request.title)
    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return session


@app.delete("/chat-sessions/{session_id}")
def delete_user_chat_session(
    session_id: str,
    user_id: str = Query(min_length=1, max_length=128),
) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        if not delete_chat_session(connection, user_id, session_id):
            raise HTTPException(status_code=404, detail="Chat session not found")
    # Session ended: fold the accumulated evidence into a consistent model.
    try:
        with database_session(settings.database_dsn) as connection:
            consolidate_session(connection, user_id, session_id)
    except Exception as error:
        logger.warning(
            "session_consolidation_failed session_id=%s error_type=%s",
            session_id,
            type(error).__name__,
        )
    delete_session_outfit_cache(_redis_client, session_id)
    return {"session_id": session_id, "deleted": True}


@app.post("/tasks/route")
def route_task(request: TaskRoutingRequest) -> dict[str, Any]:
    """Classify one request with the same LLM semantic router used in production."""
    _check_body_owner(request.user_id)
    try:
        workflow = get_multi_task_workflow()
        router = workflow.semantic_router
        if router is None:
            raise LlmUnavailable("semantic task routing requires an LLM client")
        with llm_request_deadline(workflow.agent_model_call_timeout_seconds):
            outcome = router.route(
                request=request.request,
                current_outfit_id=request.current_outfit_id,
                has_candidate_item=request.has_candidate_item,
                has_anchor_item=request.has_anchor_item,
                has_current_items=request.has_current_items,
                requested_task_type=request.task_type,
                max_calls=workflow.agent_model_call_limit,
            )
        return {
            "user_id": request.user_id,
            "request": request.request,
            "task_type": outcome.route.task_type.value,
            "selected_subgraph": outcome.route.subgraph,
            "status": "routed",
            "route": outcome.route.to_dict(),
            "required_capabilities": list(outcome.route.required_capabilities),
            "extracted": dict(outcome.route.extracted),
            "llm_call_count": int(outcome.llm_usage.get("logical_calls") or 1),
            "llm_usage": {"foreground": outcome.llm_usage},
        }
    except LlmUnavailable as error:
        raise StyleForgeError(
            code=ErrorCode.LLM_UNAVAILABLE,
            status_code=503,
            message="模型服务不可用",
            retryable=classify(error).retryable,
        ) from error
    except (LlmInvalidJson, LlmSchemaViolation, ValueError) as error:
        raise StyleForgeError(
            code=ErrorCode.UPSTREAM_INVALID_RESPONSE,
            status_code=502,
            message="模型语义解析未通过结构校验，请重试",
            retryable=True,
        ) from error


def _resolve_session_turn(request: TaskExecutionInput) -> dict[str, Any] | None:
    """Verify session ownership and persist the user message up front.

    Returns the session's current outfit context so a follow-up can reuse the
    produced outfit; a missing session is a 404 before any task work starts.
    """
    if not request.session_id:
        return None
    with database_session(settings.database_dsn) as connection:
        revision = lock_session_revision(connection, request.user_id, request.session_id)
        if revision is None:
            raise HTTPException(status_code=404, detail="Chat session not found")
        cached = get_session_outfit_cache(_redis_client, request.session_id)
        if isinstance(cached, dict) and cached.get("_context_revision") == revision:
            context = {k: v for k, v in cached.items() if k != "_context_revision"}
        else:
            context = get_session_outfit_context(connection, request.user_id, request.session_id)
        append_message(
            connection,
            session_id=request.session_id,
            user_id=request.user_id,
            role="user",
            content=request.request,
        )
        context = _merged_thread_views(request, context)
        set_chat_session_context(connection, request.user_id, request.session_id, context)
    set_session_outfit_cache(
        _redis_client, request.session_id, {**context, "_context_revision": revision + 1},
        settings.redis_ttl,
    )
    return context


def _merged_thread_views(
    request: TaskExecutionInput,
    session_context: dict[str, Any],
) -> dict[str, Any]:
    """Preserve transient constraints even if the turn fails after admission."""
    updated = {
        **session_context,
        "thread_preferences": update_thread_preferences(
            session_context.get("thread_preferences") or {}, request.request
        ),
        "thread_grounding": update_thread_grounding(
            session_context.get("thread_grounding") or {}, request.request
        ),
    }
    if is_regenerate_outfit_request(request.request):
        # A fresh-slate request retires the old outfit at turn acceptance, not
        # only when a replacement is delivered. Otherwise a failed/empty
        # regeneration leaves the previous look addressable by later edits.
        updated = reset_outfit_bindings(updated) or {}
        updated[OUTFIT_BINDINGS_RESET_KEY] = True
    return updated


def _update_thread_views(request, session_context):
    updated = _merged_thread_views(request, session_context)
    if request.session_id:
        with database_session(settings.database_dsn) as connection:
            revision = lock_session_revision(connection, request.user_id, request.session_id)
            set_chat_session_context(connection, request.user_id, request.session_id, updated)
        if revision is not None:
            set_session_outfit_cache(
                _redis_client, request.session_id, {**updated, "_context_revision": revision + 1},
                settings.redis_ttl,
            )
    return updated


def _append_chat_success(request: TaskExecutionInput, payload: dict[str, Any]) -> str:
    if not request.session_id:
        return ""
    with database_session(settings.database_dsn) as connection:
        message_id, snapshot = _write_chat_success(connection, request, payload)
    if snapshot is not None:
        cache_session_outfit(_redis_client, request.session_id, snapshot, settings.redis_ttl)
    return message_id


def _write_chat_success(connection, request, payload):
    """Return the cache snapshot for publication only after a successful commit."""
    if not request.session_id:
        return "", None
    revision = lock_session_revision(connection, request.user_id, request.session_id)
    if revision is None:
        raise HTTPException(404, "Chat session not found")
    if payload.get("task_type") in {"unknown", "general_chat", "out_of_scope", "wardrobe_lookup"}:
        snapshot = None
        if _merge_pending_field({}, payload):
            state = get_chat_session_context(connection, request.user_id, request.session_id)
            _merge_pending_field(state, payload)
            set_chat_session_context(connection, request.user_id, request.session_id, state)
            snapshot = {**state, "_context_revision": revision + 1}
        return append_message(
            connection, session_id=request.session_id, user_id=request.user_id,
            role="assistant", content=assistant_summary(payload),
            task_type=payload["task_type"], run_id=payload["run_id"],
            result_json=trim_message_payload(payload),
        ), snapshot
    children = (payload.get("result") or {}).get("tasks", []) if payload.get("task_type") == "multi_task" else []
    active = next((part for part in children if part["status"] == "needs_clarification"),
                  children[-1] if children else payload)
    produced_context = outfit_context_from_payload(payload)
    durable = get_chat_session_context(
        connection, request.user_id, request.session_id
    )
    if is_regenerate_outfit_request(request.request):
        # Also cover direct callers that did not pass through
        # _update_thread_views, and guard against a stale cache/DB view.
        durable = reset_outfit_bindings(durable) or {}
        durable[OUTFIT_BINDINGS_RESET_KEY] = True
    outfit_context = (
        {**durable, **produced_context}
        if produced_context.get("current_item_ids")
        else {**produced_context, **durable}
    )
    if produced_context.get("current_item_ids"):
        # Only a newly delivered/looked-up outfit clears the reset marker;
        # a successful non-outfit response must not revive older looks.
        outfit_context.pop(OUTFIT_BINDINGS_RESET_KEY, None)
    outfit_context = bind_task_session(
        outfit_context,
        reduce_task_session(
            outfit_context,
            active,
            request=active.get("request") or request.request,
            fallback_max_results=request.max_results,
            selected_item_id=request.item_id or request.selected_item_id,
            candidate_input=(
                request.candidate_item.model_dump(mode="json") if request.candidate_item else None
            ),
        ),
    )
    if revision == 0 and not durable:
        # A pre-migration session may have thread views only in its old cache.
        legacy = get_session_outfit_cache(_redis_client, request.session_id)
        if isinstance(legacy, dict) and "_context_revision" not in legacy:
            for field in ("thread_preferences", "thread_grounding"):
                if field in legacy:
                    outfit_context[field] = legacy[field]
    _merge_pending_field(outfit_context, payload)
    if settings.state_aware_context:
        srcc_store = PostgresSRCCStore(settings.database_dsn)
        for source, delivered in ((part, look) for part in children or [payload]
                                  for look in delivered_outfits_from_payload(part)):
            task_type = str(source.get("task_type") or "")
            try:
                with connection.transaction():
                    srcc_store.record_outfit_version(
                        transaction_connection=connection,
                        user_id=request.user_id,
                        session_id=request.session_id,
                        outfit_id=str(delivered["outfit_id"]),
                        snapshot=delivered,
                        task_type=task_type,
                        request=request.request,
                        source_run_id=str(payload.get("run_id") or ""),
                    )
            except Exception as error:
                # Version history is recoverable auxiliary state.  A
                # history-store outage must not turn an already produced
                # user response into an API failure or double-delivery.
                logger.warning(
                    "srcc.outfit_version_record_failed error_type=%s",
                    type(error).__name__,
                )
    message_id = append_message(
        connection,
        session_id=request.session_id,
        user_id=request.user_id,
        role="assistant",
        content=assistant_summary(payload),
        task_type=str(payload.get("task_type", "")),
        run_id=str(payload.get("run_id", "")),
        result_json={
            **trim_message_payload(payload),
            "outfit_context": outfit_context,
        },
    )
    set_chat_session_context(connection, request.user_id, request.session_id, outfit_context)
    return message_id, {**outfit_context, "_context_revision": revision + 1}


def _merge_pending_field(context: dict, payload: dict) -> bool:
    outcome = payload.get("agentic_outcome")
    if isinstance(outcome, list):
        outcome = next(
            (part for part in outcome if isinstance(part, dict)
             and part.get("status") == "needs_clarification"), None
        )
    if not isinstance(outcome, dict) or outcome.get("status") != "needs_clarification":
        return False
    thread = outcome.get("thread_context")
    grounding = thread.get("thread_grounding") if isinstance(thread, dict) else None
    if not isinstance(grounding, dict) or not grounding.get("pending_field"):
        return False
    context["thread_grounding"] = {
        **(context.get("thread_grounding") or {}), "pending_field": grounding["pending_field"]
    }
    return True


def _persist_clarification_pending_field(request: TaskExecutionInput, payload: dict) -> None:
    """Handle a standalone clarification outside a full task delivery."""
    if not request.session_id or not _merge_pending_field({}, payload):
        return
    with database_session(settings.database_dsn) as connection:
        revision = lock_session_revision(connection, request.user_id, request.session_id)
        context = get_chat_session_context(connection, request.user_id, request.session_id)
        if revision is None:
            return
        _merge_pending_field(context, payload)
        set_chat_session_context(connection, request.user_id, request.session_id, context)
        context = {**context, "_context_revision": revision + 1}
    set_session_outfit_cache(_redis_client, request.session_id, context, settings.redis_ttl)


def _append_chat_failure(request: TaskExecutionInput, detail: str) -> None:
    """Record the failure as an assistant message so the chain stays complete."""
    if not request.session_id:
        return
    try:
        with database_session(settings.database_dsn) as connection:
            append_message(
                connection,
                session_id=request.session_id,
                user_id=request.user_id,
                role="assistant",
                content=detail,
                result_json={
                    "request": request.request,
                    "task_type": (
                        request.requested_task_type.value
                        if request.requested_task_type is not None
                        else ""
                    ),
                    "status": "failed",
                    "error": detail,
                },
            )
    except Exception as error:
        # Failure journaling is secondary and must not mask the root failure.
        logger.exception(
            "chat_failure_journal_failed session_id=%s error_type=%s",
            request.session_id,
            type(error).__name__,
        )


_TASK_TYPE_EVENTS = {
    "style_advice": "style_requested",
    "item_advice": "style_requested",
    "wardrobe_compatibility": "compatibility_checked",
    # OUTFIT_MODIFY is recorded inside task_workflow where the replaced
    # item ids are known (item_replaced).
}


def _record_task_event(connection, request: TaskExecutionInput, payload: dict[str, Any]) -> None:
    event_type = _TASK_TYPE_EVENTS.get(str(payload.get("task_type") or "").lower())
    if event_type:
        _fold_behavior_event(
            connection, user_id=request.user_id, event_type=event_type,
            context={"run_id": payload.get("run_id"), "outfit_id": payload.get("outfit_id") or ""},
        )


@app.post("/tasks/execute/stream")
async def execute_task_stream(
    request: TaskExecutionInput, native_stream: bool = False,
) -> StreamingResponse:
    _check_body_owner(request.user_id)
    if not request.idempotency_key.strip():
        raise HTTPException(status_code=422, detail="流式任务需要幂等键")
    return StreamingResponse(
        stream_task(execute_task, request, _public_stream_provider(native_stream)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


def _public_stream_provider(requested: bool):
    policy = os.getenv("STYLEFORGE_NATIVE_ANSWER_STREAM")
    if policy == "1" or (policy is None and requested):
        client = llm_client_from_settings(settings)
        if client:
            return client.stream_approved
    return None


@app.post("/tasks/execute")
def execute_task(request: TaskExecutionInput) -> dict[str, Any]:
    """Route and execute one complete StyleForge task subgraph."""
    _check_body_owner(request.user_id)
    principal = current.get(None)
    if principal and principal.owner:
        ids = {*request.current_item_ids, request.item_id, request.selected_item_id} - {""}
        if ids:
            with database_session(settings.database_dsn) as connection:
                for item_id in ids:
                    _check_item_owner(connection, item_id, principal.owner)
    if request.idempotency_key:
        with database_session(settings.database_dsn) as connection:
            existing = find_task_run_by_idempotency(
                connection,
                user_id=request.user_id,
                idempotency_key=request.idempotency_key,
            )
        if existing is not None:
            if existing.get("request_fingerprint") != request.request_fingerprint():
                raise StyleForgeError(
                    code=ErrorCode.CONFLICT,
                    status_code=409,
                    message="同一幂等键不能用于不同请求",
                )
            if isinstance(existing.get("response"), dict):
                return redact_response(existing["response"])
            if existing.get("status") in {
                "completed",
                "infeasible",
                "needs_clarification",
            }:
                return redact_response({
                    "run_id": existing["run_id"],
                    "user_id": existing["user_id"],
                    "request": existing["request"],
                    "task_type": existing["task_type"],
                    "status": existing["status"],
                    "context_pack": existing["context_pack"],
                    "result": existing["result"],
                    "diagnostics": existing["diagnostics"],
                    "image_endpoint_template": "/items/{item_id}/image",
                    "recovered_from_task_run": True,
                    "session_id": request.session_id,
                    "message_id": "",
                })
            raise StyleForgeError(
                code=ErrorCode.CONFLICT,
                status_code=409,
                message="相同任务仍在执行或上次执行未产生可恢复响应",
                retryable=existing.get("status") == "running",
                details={
                    "run_id": existing["run_id"],
                    "status": existing["status"],
                },
            )
    with database_session(settings.database_dsn) as connection:
        ticket = recovery.begin(connection, request)
    return _run_tracked(request, ticket)


@app.get("/recovery/{user_id}")
def recovery_queue(user_id: str):
    _check_body_owner(user_id)
    with database_session(settings.database_dsn) as c:
        return recovery.listing(c, user_id)


@app.post("/recovery/{user_id}/{job_id}/{action}")
def recover_task(user_id: str, job_id: str, action: str):
    _check_body_owner(user_id)
    with database_session(settings.database_dsn) as c:
        if action != "retry":
            recovery.manage(c,user_id,job_id,action)
            return {"ok":True}
        ticket, request, saved = recovery.claim(c,user_id,job_id)
        principal=current.get(None)
        if principal and principal.owner:
            for item_id in {*request.current_item_ids, request.item_id, request.selected_item_id} - {""}:
                _check_item_owner(c,item_id,principal.owner)
    return _run_tracked(request,ticket,saved)


def _run_tracked(request,ticket,saved=None):
    token=recovery.current_ticket.set(ticket)
    try:
        try:
            with request_source(request.user_id, request.request):
                payload = _execute_turn(request, saved)
        except Exception as error:
            fault=classify(error.__cause__ or error)
            try:
                with database_session(settings.database_dsn) as connection:
                    recovery.settle(connection,ticket,fault.kind,fault.retryable)
            except Exception:
                logger.error("recovery_update_failed job_id=%s",ticket.job_id)
            raise
        return payload
    finally:
        recovery.current_ticket.reset(token)


def _execute_turn(request: TaskExecutionInput, recovery_state=None):
    progress("route")
    session_context = _resolve_session_turn(request)
    try:
        recent = []
        history = []
        if request.session_id:
            with database_session(settings.database_dsn) as connection:
                rows = connection.execute(
                    """SELECT role, left(content, 600) AS content FROM chat_messages
                       WHERE user_id = %s AND session_id = %s
                       ORDER BY created_at DESC, message_seq DESC LIMIT 77""",
                    (request.user_id, request.session_id),
                ).fetchall()
                recent = [dict(row) for row in reversed(rows)]
                if recent and recent[-1] == {"role": "user", "content": request.request[:600]}:
                    recent.pop()

                history = recent[:-12]
                recent = recent[-12:]

        def search_older_messages(term):
            with database_session(settings.database_dsn) as connection:
                matches = connection.execute(
                    """SELECT role, left(content, 600) AS content FROM (
                           SELECT role, content, message_seq FROM chat_messages
                           WHERE user_id = %s AND session_id = %s
                           ORDER BY message_seq DESC OFFSET 13
                       ) AS older WHERE strpos(lower(content), lower(%s)) > 0
                       ORDER BY message_seq DESC LIMIT 5""",
                    (request.user_id, request.session_id, term),
                ).fetchall()
                return [dict(row) for row in reversed(matches)]

        conversation = {"recent": recent} if recent else {}
        if history:
            from styleforge.orchestration.history import recall
            conversation.update(recall(history, request.request, _ensure_knowledge_chroma()))
        saved = (session_context or {}).get("master_pending")
        continuing = saved and not request.requested_task_type and (
            request.request.strip().startswith(("继续", "重试", "接着"))
            or (saved.get("question") and (request.selected_item_id or request.item_id)))
        lookup_token = history_lookup.set(search_older_messages if len(recent) >= 12 else None)
        resume_token = resume_state.set(recovery_state or (saved if continuing else None))
        token = turn_context.set(conversation or None)
        try:
            payload = get_multi_task_workflow().execute(
                request, session_context=session_context
            )
        finally:
            turn_context.reset(token)
            history_lookup.reset(lookup_token)
            resume_state.reset(resume_token)
    except (AgentTimeout, OpenCircuit, TurnExhausted) as error:
        fault=classify(error)
        message="任务暂时不可用，请稍后重试" if fault.retryable else "当前任务预算已用尽"
        _append_chat_failure(request,message)
        raise StyleForgeError(
            code=ErrorCode.AGENT_BUDGET_EXHAUSTED if not fault.retryable else
                 ErrorCode.DEPENDENCY_UNAVAILABLE if isinstance(error,OpenCircuit) else ErrorCode.UPSTREAM_TIMEOUT,
            status_code=504 if isinstance(error,AgentTimeout) else 503,
            message=message,retryable=fault.retryable,details={"fault":fault.kind},
        ) from error
    except LlmUnavailable as error:
        message = "Agent workflow execution unavailable"
        _append_chat_failure(request, message)
        raise StyleForgeError(
            code=ErrorCode.LLM_UNAVAILABLE,
            status_code=503,
            message=message,
            retryable=classify(error).retryable,
        ) from error
    except (LlmInvalidJson, LlmSchemaViolation) as error:
        message = "Agent workflow execution returned invalid output"
        _append_chat_failure(request, message)
        raise StyleForgeError(
            code=ErrorCode.UPSTREAM_INVALID_RESPONSE,
            status_code=502,
            message=message,
            retryable=True,
        ) from error
    except ValueError as error:
        logger.warning("task_validation_failed error_type=%s", type(error).__name__)
        message = "任务语义或结果结构校验失败，请检查输入后重试"
        _append_chat_failure(request, message)
        raise StyleForgeError(
            code=ErrorCode.VALIDATION_ERROR,
            status_code=422,
            message=message,
        ) from error
    except Exception as error:
        message = "任务执行失败，请使用请求编号排查"
        _append_chat_failure(request, message)
        logger.exception(
            "task_execution_failed user_id=%s session_id=%s error_type=%s",
            request.user_id,
            request.session_id,
            type(error).__name__,
        )
        raise StyleForgeError(
            code=ErrorCode.AGENT_EXECUTION_FAILED,
            status_code=500,
            message=message,
        ) from error
    payload = redact_response(jsonable_encoder(payload))
    progress("save")
    return _commit_delivery(request, payload)


def _commit_delivery(request, payload):
    """Commit delivery and recovery state together, outside any model call."""
    ticket = recovery.current_ticket.get()
    with database_session(settings.database_dsn) as connection:
        message_id, snapshot = _write_chat_success(connection, request, payload)
        response = {**payload, "session_id": request.session_id, "message_id": message_id}
        _record_task_event(connection, request, payload)
        save_task_response(
            connection, run_id=str(payload.get("run_id") or ""), response=jsonable_encoder(response),
        )
        if ticket:
            result = payload.get("result") or {}
            if result.get("degraded") and result.get("tasks"):
                failed = [p for p in result["tasks"] if p.get("status") == "failed"]
                retryable = bool(failed) and all(p.get("can_retry") for p in failed)
                recovery.settle(connection, ticket, "partial", retryable)
            else:
                recovery.settle(connection, ticket)
    if snapshot is not None:
        cache_session_outfit(_redis_client, request.session_id, snapshot, settings.redis_ttl)
    return response


@app.post("/outfits/save", status_code=201)
def save_outfit_endpoint(request: SaveOutfitRequest) -> dict[str, Any]:
    """SaveOutfit command: persist an outfit snapshot into the saved collection.

    Part of the Agentic contract (Stage 1 grounding): saving is a command/event,
    not a long-lived ``confirmed_outfit`` state. The outfit is materialised as
    its own row so it can be revisited later; the confirm event also feeds the
    preference-memory pipeline (``outfit_selected``).
    """
    _check_body_owner(request.user_id)
    if not request.item_ids:
        raise HTTPException(
            status_code=422,
            detail="item_ids are required to materialise a saved outfit",
        )
    with database_session(settings.database_dsn) as connection:
        for item_id in request.item_ids:
            _check_item_owner(connection, item_id, request.user_id)
        save_outfit(
            connection,
            request.user_id,
            request.outfit_id,
            request.item_ids,
            request.source_run_id,
        )
    _try_behavior_event(
        user_id=request.user_id,
        event_type="outfit_selected",
        context={
            "request": "",
            "outfit_id": request.outfit_id,
            "item_ids": request.item_ids,
        },
    )
    return {
        "status": "saved",
        "outfit_id": request.outfit_id,
        "item_ids": request.item_ids,
    }


@app.get("/users/{user_id}/saved-outfits")
def list_saved_outfits_endpoint(user_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        outfits = list_saved_outfits(connection, user_id)
    return {"outfits": outfits}


@app.delete("/users/{user_id}/saved-outfits/{outfit_id}", status_code=204)
def delete_saved_outfit_endpoint(user_id: str, outfit_id: str) -> None:
    with database_session(settings.database_dsn) as connection:
        delete_saved_outfit(connection, user_id, outfit_id)
    return None


@app.get("/tasks/{user_id}/{run_id}")
def read_task_run(user_id: str, run_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        payload = get_task_run(connection, user_id=user_id, run_id=run_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Task run not found")
    return redact_response(payload)


@app.get("/task-requests/{user_id}/{idempotency_key}")
def read_task_request(user_id: str, idempotency_key: str, public_only: bool = False) -> dict[str, Any]:
    """Resolve a timed-out client request without submitting it again."""
    with database_session(settings.database_dsn) as connection:
        payload = find_task_run_by_idempotency(
            connection,
            user_id=user_id,
            idempotency_key=idempotency_key,
        )
    if payload is None:
        raise HTTPException(status_code=404, detail="Task request not found")
    return redact_response(public_recovery(payload) if public_only else payload)


@app.get("/wardrobes/{user_id}")
def get_wardrobe(user_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        rows = list_visible_item_rows(connection, user_id, by_type=True)
        items = []
        for row in rows:
            item = _catalog_row_to_dict(row)
            if item["image_status"] == "available":
                try:
                    image_path = _resolve_image_path(
                        connection,
                        source=row["source"],
                        relative_image_path=row["relative_image_path"],
                        item_id=row["item_id"],
                    )
                    if not image_path.is_file():
                        item["image_status"] = "missing"
                        item["image_url"] = ""
                except HTTPException:
                    item["image_status"] = "missing"
                    item["image_url"] = ""
            items.append(item)
    return {"user_id": user_id, "count": len(items), "items": items}


@app.post("/wardrobes/{user_id}/imports", status_code=201)
def preview_wardrobe_import(
    user_id: str,
    request: OrderWorkbookUpload,
) -> dict[str, Any]:
    if not request.filename.lower().endswith(".xlsx"):
        raise HTTPException(status_code=422, detail="Only .xlsx order exports are supported")
    payload = _decode_base64(request.content_base64, maximum_bytes=20 * 1024 * 1024)
    try:
        workbook = parse_order_workbook(
            payload,
            default_audience=request.default_audience,
        )
        with database_session(settings.database_dsn) as connection:
            batch_id, created, refreshed = create_import_preview(
                connection,
                user_id=user_id,
                source_filename=request.filename,
                workbook=workbook,
            )
            batch = get_import_batch(connection, user_id=user_id, batch_id=batch_id)
            rows = list_import_rows(
                connection,
                user_id=user_id,
                batch_id=batch_id,
                limit=2000,
            )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "batch": batch,
        "created": created,
        "refreshed": refreshed,
        "count": len(rows),
        "rows": rows,
    }


@app.get("/wardrobes/{user_id}/imports/{batch_id}")
def get_wardrobe_import(user_id: str, batch_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        batch = get_import_batch(connection, user_id=user_id, batch_id=batch_id)
        if batch is None:
            raise HTTPException(status_code=404, detail="Wardrobe import batch not found")
        rows = list_import_rows(
            connection,
            user_id=user_id,
            batch_id=batch_id,
            limit=2000,
        )
    return {"batch": batch, "count": len(rows), "rows": rows}


@app.post("/wardrobes/{user_id}/embeddings/retry")
def retry_personal_wardrobe_embeddings(
    user_id: str,
    request: RetryPersonalEmbeddingsRequest,
) -> dict[str, Any]:
    """Regenerate this user's pending/failed vectors after any process restart."""
    requested = list(dict.fromkeys(item_id.strip() for item_id in request.item_ids if item_id.strip()))
    with database_session(settings.database_dsn) as connection:
        item_ids = list_retryable_personal_item_ids(
            connection,
            user_id=user_id,
            requested_item_ids=requested,
            limit=200,
        )
    if not item_ids:
        return {
            "status": "completed",
            "user_id": user_id,
            "requested_items": len(requested),
            "eligible_items": 0,
            "embedded_items": 0,
            "message": "没有需要补齐的检索向量",
        }
    try:
        result = embed_personal_items(
            database_path=settings.database_dsn,
            item_ids=item_ids,
            model_dir=settings.artifact_root / "models",
            device="cuda",
        )
    except Exception as error:
        logger.exception(
            "personal_embedding_retry_failed user_id=%s item_count=%s error_type=%s",
            user_id,
            len(item_ids),
            type(error).__name__,
        )
        raise StyleForgeError(
            code=ErrorCode.DEPENDENCY_UNAVAILABLE,
            message="检索向量生成失败，请稍后重试",
            status_code=503,
            retryable=True,
            details={"eligible_items": len(item_ids)},
        ) from error
    return {
        **result,
        "user_id": user_id,
        "eligible_items": len(item_ids),
        "item_ids": item_ids,
    }


@app.post("/wardrobes/{user_id}/imports/{batch_id}/commit")
def commit_wardrobe_import(
    user_id: str,
    batch_id: str,
    request: WardrobeImportCommitRequest,
) -> dict[str, Any]:
    image_root = personal_image_root(settings.artifact_root, user_id)
    image_root.mkdir(parents=True, exist_ok=True)
    try:
        with database_session(settings.database_dsn) as connection:
            item_ids = commit_import_rows(
                connection,
                user_id=user_id,
                batch_id=batch_id,
                selections=[
                    selection.model_dump(exclude_none=True)
                    for selection in request.selections
                ],
                image_root=image_root,
            )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    embedding: dict[str, Any] | None = None
    if request.auto_embed:
        try:
            embedding = embed_personal_items(
                database_path=settings.database_dsn,
                item_ids=item_ids,
                model_dir=settings.artifact_root / "models",
                device="cuda",
            )
        except Exception as error:
            logger.exception(
                "personal_embedding_failed batch_id=%s item_count=%s error_type=%s",
                batch_id,
                len(item_ids),
                type(error).__name__,
            )
            embedding = {
                "status": "failed",
                "error_code": "PERSONAL_EMBEDDING_FAILED",
                "error": "衣物已保存，但向量生成失败，可稍后重试",
                "retryable": True,
                "wardrobe_commit_preserved": True,
            }
    return {
        "batch_id": batch_id,
        "user_id": user_id,
        "committed_item_count": len(item_ids),
        "item_ids": item_ids,
        "embedding": embedding,
    }


@app.post("/wardrobes/{user_id}/items/{item_id}/image")
def upload_personal_item_image(
    user_id: str,
    item_id: str,
    request: PersonalImageUpload,
) -> dict[str, Any]:
    payload = _decode_base64(request.content_base64, maximum_bytes=20 * 1024 * 1024)
    try:
        return bind_personal_image(
            vision_client=vision_client_from_settings(settings),
            database_path=settings.database_dsn,
            artifact_root=settings.artifact_root,
            user_id=user_id,
            item_id=item_id,
            image_bytes=payload,
            model_dir=settings.artifact_root / "models",
            device="cuda",
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=422, detail="无法读取图片，请检查格式和文件内容") from error


@app.post("/wardrobes/{user_id}/items/photo", status_code=201)
def create_wardrobe_photo_item(
    user_id: str,
    request: PhotoItemRequest,
) -> dict[str, Any]:
    payload = _decode_base64(request.content_base64, maximum_bytes=20 * 1024 * 1024)
    try:
        return create_photo_item(
            vision_client=vision_client_from_settings(settings),
            database_path=settings.database_dsn,
            artifact_root=settings.artifact_root,
            user_id=user_id,
            image_bytes=payload,
            model_dir=settings.artifact_root / "models",
            device="cuda",
            name=request.name,
            item_type=request.item_type,
            subtype=request.subtype,
            color=request.color,
            gender=request.gender,
            size=request.size,
            attributes=request.attributes,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=422, detail="无法读取图片，请检查格式和文件内容") from error


@app.post("/wardrobes/{user_id}/items/analyze")
def analyze_wardrobe_photo(
    user_id: str,
    request: PersonalImageUpload,
) -> dict[str, Any]:
    """Multi-modal recognition of one clothing photo, without persisting."""
    payload = _decode_base64(request.content_base64, maximum_bytes=20 * 1024 * 1024)
    client = vision_client_from_settings(settings)
    if client is None:
        raise HTTPException(status_code=503, detail="Vision recognition is disabled")
    try:
        raw = client.analyze_image(payload, build_analysis_prompt())
    except VisionUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except VisionInvalidJson as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=422, detail="无法读取图片，请检查格式和文件内容") from error
    attributes = parse_attributes(raw)
    item_type, subtype = map_ai_type_to_item_fields(
        attributes.type, attributes.subtype
    )
    return {
        "status": "available",
        "recognized": is_reliable_analysis(attributes),
        "item_type": item_type,
        "subtype": subtype,
        "color": attributes.primary_color,
        "name": attributes.description[:32] if attributes.description else "",
        "description": attributes.description,
        "confidence": attributes.confidence,
        "attributes": attributes_to_dict(attributes),
    }


BATCH_TOTAL_MAX_BYTES = 64 * 1024 * 1024


@app.post("/wardrobes/{user_id}/items/batch-recognize", status_code=202)
def start_wardrobe_photo_batch(
    user_id: str,
    request: BatchRecognitionRequest,
) -> dict[str, Any]:
    """Kick off background multi-modal recognition for many photos at once.

    Returns immediately with a ``batch_id``; the client polls
    ``GET /wardrobes/{user_id}/recognition-batches/{batch_id}`` for progress.
    Reliable recognitions are written straight into the user's wardrobe,
    failures are reported per-image so the front end can offer a manual add.
    """
    client = vision_client_from_settings(settings)
    if client is None:
        raise HTTPException(status_code=503, detail="Vision recognition is disabled")

    images: list[tuple[str, bytes]] = []
    total_bytes = 0
    for upload in request.images:
        payload = _decode_base64(
            upload.content_base64, maximum_bytes=20 * 1024 * 1024
        )
        total_bytes += len(payload)
        if total_bytes > BATCH_TOTAL_MAX_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Batch upload is too large (limit 64 MiB)",
            )
        images.append((upload.filename, payload))

    batch = start_batch(
        user_id=user_id,
        images=images,
        default_gender=request.default_gender,
        vision_client=client,
        database_path=settings.database_dsn,
        artifact_root=settings.artifact_root,
        model_dir=settings.artifact_root / "models",
        auto_embed=request.auto_embed,
    )
    return batch


@app.get("/wardrobes/{user_id}/recognition-batches")
def list_wardrobe_photo_batches(
    user_id: str,
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Recent recognition batches for a user, newest first (for the wardrobe page)."""
    batches = list_batches(settings.database_dsn, user_id, limit)
    return {"user_id": user_id, "count": len(batches), "batches": batches}


@app.get("/wardrobes/{user_id}/recognition-batches/{batch_id}")
def get_wardrobe_photo_batch(user_id: str, batch_id: str) -> dict[str, Any]:
    """Poll progress for one batch recognition task."""
    batch = get_batch(settings.database_dsn, batch_id)
    if batch is None or batch["user_id"] != user_id:
        raise HTTPException(status_code=404, detail="Recognition batch not found")
    return batch


@app.delete("/wardrobes/{user_id}/recognition-batches/{batch_id}")
def delete_wardrobe_photo_batch(user_id: str, batch_id: str) -> dict[str, Any]:
    """Remove a finished batch record once the user handled its results."""
    batch = get_batch(settings.database_dsn, batch_id)
    terminal_statuses = {"completed", "partial_failed", "interrupted", "cancelled"}
    if (
        batch is not None
        and batch["user_id"] == user_id
        and batch["status"] not in terminal_statuses
    ):
        raise HTTPException(status_code=409, detail="Recognition batch is still running")
    if not delete_batch(
        user_id=user_id,
        batch_id=batch_id,
        database_path=settings.database_dsn,
        artifact_root=settings.artifact_root,
    ):
        raise HTTPException(status_code=404, detail="Recognition batch not found")
    return {"batch_id": batch_id, "deleted": True}


@app.post("/wardrobes/{user_id}/recognition-batches/{batch_id}/retry-embedding", status_code=202)
def retry_wardrobe_photo_batch_embedding(
    user_id: str,
    batch_id: str,
) -> dict[str, Any]:
    """Retry vector generation without repeating recognition or item creation."""
    batch = retry_batch_embedding(
        user_id=user_id,
        batch_id=batch_id,
        database_path=settings.database_dsn,
        model_dir=settings.artifact_root / "models",
    )
    if batch is None:
        existing = get_batch(settings.database_dsn, batch_id)
        if existing is None or existing["user_id"] != user_id:
            raise HTTPException(status_code=404, detail="Recognition batch not found")
        raise HTTPException(status_code=409, detail="Embedding is not retryable")
    return batch


@app.post(
    "/wardrobes/{user_id}/recognition-batches/{batch_id}/retry",
    status_code=202,
)
def retry_wardrobe_photo_batch(user_id: str, batch_id: str) -> dict[str, Any]:
    """Retry failed recognition items without duplicating saved clothes."""
    client = vision_client_from_settings(settings)
    if client is None:
        raise HTTPException(status_code=503, detail="Vision recognition is disabled")
    batch = retry_batch(
        user_id=user_id,
        batch_id=batch_id,
        vision_client=client,
        database_path=settings.database_dsn,
        artifact_root=settings.artifact_root,
        model_dir=settings.artifact_root / "models",
    )
    if batch is None:
        existing = get_batch(settings.database_dsn, batch_id)
        if existing is None or existing["user_id"] != user_id:
            raise HTTPException(status_code=404, detail="Recognition batch not found")
        raise HTTPException(status_code=409, detail="Recognition batch is not retryable")
    return batch


@app.get(
    "/wardrobes/{user_id}/recognition-batches/{batch_id}/items/{item_index}/image"
)
def get_wardrobe_photo_batch_input(
    user_id: str,
    batch_id: str,
    item_index: int,
) -> FileResponse:
    """Return one staged input preview owned by this user's durable batch."""
    path = batch_input_path(
        user_id=user_id,
        batch_id=batch_id,
        item_index=item_index,
        database_path=settings.database_dsn,
        artifact_root=settings.artifact_root,
    )
    if path is None:
        raise HTTPException(status_code=404, detail="Recognition image not found")
    return FileResponse(path)


@app.put("/wardrobes/{user_id}/items/{item_id}")
def update_wardrobe_item(
    user_id: str,
    item_id: str,
    request: UpdateItemRequest,
) -> dict[str, Any]:
    try:
        return update_personal_item(
            database_path=settings.database_dsn,
            user_id=user_id,
            item_id=item_id,
            model_dir=settings.artifact_root / "models",
            device="cuda",
            name=request.name,
            item_type=request.item_type,
            subtype=request.subtype,
            color=request.color,
            gender=request.gender,
            size=request.size,
            attributes=request.attributes,
        )
    except ValueError as error:
        status_code = 404 if "not found" in str(error) else 422
        raise HTTPException(status_code=status_code, detail=str(error)) from error


@app.post("/wardrobes/{user_id}/items", status_code=201)
def add_wardrobe_item(user_id: str, request: WardrobeItemRequest) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        _check_item_owner(connection, request.item_id, user_id)
        row = connection.execute(
            "SELECT * FROM catalog_items WHERE item_id = %s",
            (request.item_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Catalog item not found")
        if row["image_status"] != "available":
            raise HTTPException(status_code=409, detail="Catalog item image is unavailable")
        connection.execute(
            "INSERT INTO wardrobe_items(user_id, item_id, active, favorite, notes, added_at) "
            "VALUES (%s, %s, 1, 0, '', %s) "
            "ON CONFLICT(user_id, item_id) DO UPDATE SET active = 1",
            (user_id, request.item_id, datetime.now(timezone.utc).isoformat()),
        )
    _try_behavior_event(
        user_id=user_id,
        event_type="wardrobe_adopted",
        item_id=request.item_id,
        features={"category": row["main_category"], "color": row["color"]},
    )
    return {"user_id": user_id, "item": _catalog_row_to_dict(row)}


@app.delete("/wardrobes/{user_id}/items/{item_id}")
def remove_wardrobe_item(user_id: str, item_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        cursor = connection.execute(
            "UPDATE wardrobe_items SET active = 0 WHERE user_id = %s AND item_id = %s",
            (user_id, item_id),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Wardrobe item not found")
    _try_behavior_event(user_id=user_id, event_type="wardrobe_removed", item_id=item_id)
    return {"user_id": user_id, "item_id": item_id, "active": False}


@app.get("/catalog/search")
def search_catalog(
    q: str = Query(default="", max_length=200),
    item_type: str | None = Query(default=None, max_length=64),
    audience: str | None = Query(default=None, max_length=32),
    source: str | None = Query(default=None, max_length=32),
    limit: int = Query(default=24, ge=1, le=100),
) -> dict[str, Any]:
    clauses = ["image_status = 'available'", "source NOT ILIKE 'personal-%'"]
    parameters: list[Any] = []
    if q.strip():
        clauses.append("(name ILIKE %s OR color ILIKE %s OR description ILIKE %s)")
        pattern = f"%{q.strip()}%"
        parameters.extend((pattern, pattern, pattern))
    if item_type:
        clauses.append("item_type = %s")
        parameters.append(item_type)
    if audience:
        clauses.append("gender = %s")
        parameters.append(audience)
    if source:
        clauses.append("source = %s")
        parameters.append(source)
    parameters.append(limit)
    sql = (
        "SELECT * FROM catalog_items WHERE "
        + " AND ".join(clauses)
        + " ORDER BY item_id LIMIT %s"
    )
    with database_session(settings.database_dsn) as connection:
        rows = connection.execute(sql, parameters).fetchall()
    return {"count": len(rows), "items": [_catalog_row_to_dict(row) for row in rows]}


@app.get("/catalog/taxonomy")
def catalog_taxonomy() -> dict[str, Any]:
    """Bilingual category tree for upload forms: main category required,
    subtype optional."""
    return {"categories": build_taxonomy()}


def _check_body_owner(user_id: str) -> None:
    principal = current.get(None) or authenticate(None)
    principal.require(user_id)


def _check_item_owner(connection, item_id: str, owner: str | None = None) -> None:
    if owner is None:
        owner = (current.get(None) or authenticate(None)).owner
    if owner is None:
        return
    item = connection.execute(
        "SELECT c.source, p.user_id FROM catalog_items c "
        "LEFT JOIN personal_wardrobe_items p ON p.item_id = c.item_id "
        "WHERE c.item_id = %s", (item_id,),
    ).fetchone()
    if item and (item["user_id"] is not None or item["source"].lower().startswith("personal-")):
        if item["user_id"] != owner:
            raise HTTPException(404, "Catalog item not found")


@app.get("/items/{item_id}")
def get_item(item_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        _check_item_owner(connection, item_id)
        row = connection.execute(
            "SELECT * FROM catalog_items WHERE item_id = %s",
            (item_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Catalog item not found")
    return _catalog_row_to_dict(row)


def _resolve_image_path(
    connection,
    *,
    source: str,
    relative_image_path: str,
    item_id: str | None = None,
) -> Path:
    """Resolve an image file, preferring the dataset root then the personal root.

    Uploaded and bound photos are stored under ``personal_image_root`` while
    the catalog row may still carry a dataset ``source`` (e.g. polyvore) whose
    image root is not configured. Fall back to the item owner's personal image
    root so those images remain reachable. Raises 404 when no root or file
    exists (an absent image, not a server error).
    """
    roots: list[Path] = []
    image_root = get_source_image_root(connection, source)
    if image_root is None and source == "polyvore":
        image_root = settings.image_root
    if image_root is not None:
        roots.append(image_root)
    if item_id is not None:
        owner = (current.get(None) or authenticate(None)).owner
        user_row = connection.execute(
            "SELECT user_id FROM wardrobe_items "
            "WHERE item_id = %s AND active = 1 "
            "AND (%s::text IS NULL OR user_id = %s) LIMIT 1",
            (item_id, owner, owner),
        ).fetchone()
        if user_row is not None:
            roots.append(personal_image_root(settings.artifact_root, user_row["user_id"]))
    if not roots:
        raise HTTPException(status_code=404, detail="Item image not found")

    relative_path = PurePosixPath(relative_image_path)
    for root in roots:
        resolved_root = root.resolve()
        candidate = resolved_root.joinpath(*relative_path.parts).resolve()
        if not candidate.is_relative_to(resolved_root):
            raise HTTPException(status_code=400, detail="Invalid image path")
        if candidate.is_file():
            return candidate
    # No file exists under any configured root; return the first candidate so
    # the caller reports 404 instead of falling through to a missing image.
    return roots[0].resolve().joinpath(*relative_path.parts).resolve()


def _image_response(connection, row, *, item_id: str):
    image_path = _resolve_image_path(
        connection,
        source=row["source"],
        relative_image_path=row["relative_image_path"],
        item_id=item_id,
    )
    if row["image_status"] != "available" or not image_path.is_file():
        raise HTTPException(status_code=404, detail="Item image not found")
    return FileResponse(image_path, media_type="image/jpeg", filename=image_path.name)


@app.get("/items/{item_id}/image", response_class=FileResponse)
def get_item_image(item_id: str):
    with database_session(settings.database_dsn) as connection:
        _check_item_owner(connection, item_id)
        row = connection.execute(
            "SELECT source, relative_image_path, image_status "
            "FROM catalog_items WHERE item_id = %s",
            (item_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Catalog item not found")
        return _image_response(connection, row, item_id=item_id)


@app.get("/items/{item_id}/images")
def list_item_images(item_id: str) -> dict[str, Any]:
    with database_session(settings.database_dsn) as connection:
        _check_item_owner(connection, item_id)
        item = connection.execute(
            "SELECT source FROM catalog_items WHERE item_id = %s",
            (item_id,),
        ).fetchone()
        if item is None:
            raise HTTPException(status_code=404, detail="Catalog item not found")
        rows = connection.execute(
            "SELECT position, image_role, image_filename, relative_image_path, "
            "image_status, is_primary FROM catalog_item_images "
            "WHERE item_id = %s ORDER BY position",
            (item_id,),
        ).fetchall()
    return {
        "item_id": item_id,
        "source": item["source"],
        "count": len(rows),
        "images": [
            {
                **dict(row),
                "image_url": f"/items/{item_id}/images/{row['position']}",
            }
            for row in rows
        ],
    }


@app.get("/items/{item_id}/images/{position}", response_class=FileResponse)
def get_item_image_by_position(item_id: str, position: int):
    with database_session(settings.database_dsn) as connection:
        _check_item_owner(connection, item_id)
        row = connection.execute(
            "SELECT c.source, i.relative_image_path, i.image_status "
            "FROM catalog_item_images i "
            "JOIN catalog_items c ON c.item_id = i.item_id "
            "WHERE i.item_id = %s AND i.position = %s",
            (item_id, position),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Item image not found")
        return _image_response(connection, row, item_id=item_id)


def main() -> None:
    import uvicorn

    uvicorn.run("styleforge.api:app", host="127.0.0.1", port=8000, reload=False)


# The MCP ASGI app is mounted last so ordinary API routes retain precedence.
# Its internal path is '/', making the public endpoint /mcp/.
app.mount("/mcp", _styleforge_mcp_http_app)


if __name__ == "__main__":
    main()
