"""Bind local or bearer-authenticated requests to an owner before data access."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass
from ipaddress import ip_address

from fastapi import HTTPException, Request

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Principal:
    owner: str | None
    mode: str

    def require(self, user_id: str) -> None:
        if self.owner is not None and user_id != self.owner:
            log.warning("security.deny reason=owner_mismatch")
            raise HTTPException(403, "Resource access denied")


current: ContextVar[Principal] = ContextVar("styleforge_principal")


def authenticate(request: Request | None) -> Principal:
    # Only an absent setting selects local mode. Empty or broken config fails closed.
    raw = os.getenv("STYLEFORGE_TOKEN_DIGESTS")
    if raw is None:
        if request is not None:
            host = request.client.host if request.client else ""
            try:
                local = ip_address(host).is_loopback
            except ValueError:
                local = host == "testclient" and request.scope.get("server", (None,))[0] == "testserver"
            if not local:
                raise HTTPException(403, "Local access only")
        owner = os.getenv("STYLEFORGE_LOCAL_OWNER")
        if owner is not None and not owner.strip():
            raise HTTPException(503, "Invalid local owner")
        return Principal(owner, "local")
    try:
        users = json.loads(raw)
        if not isinstance(users, dict) or not users or not all(
            re.fullmatch(r"[0-9a-f]{64}", digest)
            and isinstance(owner, str) and 0 < len(owner) <= 128 and owner.strip() == owner
            for digest, owner in users.items()
        ):
            raise ValueError
    except ValueError:
        raise HTTPException(503, "Invalid authentication configuration") from None
    headers = request.headers.getlist("authorization") if request is not None else []
    if len(headers) == 1:
        scheme, _, token = headers[0].partition(" ")
        if scheme.lower() == "bearer" and token and not any(c.isspace() for c in token):
            owner = users.get(hashlib.sha256(token.encode()).hexdigest())
            if owner:
                return Principal(owner, "bearer")
    raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})


def check_resource(request: Request) -> None:
    principal = current.get()
    for owner in (request.path_params.get("user_id"), *request.query_params.getlist("user_id")):
        if owner is not None:
            principal.require(owner)
