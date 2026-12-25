"""Bind Streamable HTTP sessions to a verified StyleForge principal."""

from __future__ import annotations

import hashlib
import json

from fastapi import HTTPException
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import RequestBodyLimitMiddleware
from mcp.types import InitializeRequest, JSONRPCRequest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from styleforge.security.principal import authenticate


def _error(message: str, status: int = 400, headers=None) -> JSONResponse:
    return JSONResponse(
        {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": message}},
        status_code=status, headers=headers,
    )


class _SessionIdentity:
    """Authenticate every request and reject non-initialize session creation."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive)
        try:
            principal = authenticate(request)
        except HTTPException as error:
            await _error(error.detail, error.status_code, error.headers)(scope, receive, send)
            return
        for header in ("mcp-session-id", "mcp-protocol-version", "authorization", "origin", "host"):
            if len(request.headers.getlist(header)) > 1:
                await _error("Ambiguous session headers")(scope, receive, send)
                return
        session = request.headers.get("mcp-session-id")
        if not session and request.method != "POST":
            await _error("Initialize a session first")(scope, receive, send)
            return
        if request.method == "POST":
            # The outer SDK body limiter buffers one bounded request. Inspect
            # that exact message and forward it unchanged to the SDK.
            first = await receive()
            if first["type"] != "http.request" or first.get("more_body"):
                await _error("Incomplete request")(scope, receive, send)
                return
            try:
                body = json.loads(first.get("body", b""))
                initializing = isinstance(body, dict) and body.get("method") == "initialize"
                if initializing:
                    JSONRPCRequest.model_validate(body)
                    InitializeRequest.model_validate(body)
            except (ValueError, RecursionError):
                await _error("Invalid initialization or request")(scope, receive, send)
                return
            if not session and not initializing:
                await _error("Initialize a session first")(scope, receive, send)
                return
            if session is not None and initializing:
                await _error("Initialize without a session ID")(scope, receive, send)
                return

            original = receive

            async def replay() -> Message:
                nonlocal first
                if first is not None:
                    message, first = first, None
                    return message
                return await original()

            receive = replay

        # The SDK compares client_id, issuer and subject for every session.
        # Use a credential fingerprint so separate tokens for one owner do not
        # share sessions. Never put the raw credential into an SDK token.
        credential = request.headers.get("authorization", "")
        fingerprint = hashlib.sha256(credential.encode()).hexdigest()
        user = AuthenticatedUser(AccessToken(
            token="", client_id=fingerprint, subject=principal.owner, scopes=[],
            claims={"iss": f"styleforge:{principal.mode}"},
        ))
        await self.app({**scope, "user": user}, receive, send)


class StyleForgeMCP(FastMCP):
    def streamable_http_app(self) -> Starlette:
        app = super().streamable_http_app()
        self.session_manager.session_idle_timeout = 900
        app.add_middleware(_SessionIdentity)
        app.add_middleware(
            RequestBodyLimitMiddleware, max_body_size=self.settings.max_request_body_size,
        )
        return app
