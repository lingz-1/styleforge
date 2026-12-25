"""Independently check the principal, data source and host-approved destination."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import os
from typing import Any, Iterator

from styleforge.security.principal import Principal, current


@dataclass(frozen=True)
class _Source:
    principal: Principal
    resource: str
    text: str


# Set only at trusted request or repository boundaries, never from model state.
_source: ContextVar[_Source | None] = ContextVar("outbound_source", default=None)


def _local_host() -> bool:
    principal = current.get(None)
    return (
        (principal is None or principal == Principal(None, "local"))
        and "STYLEFORGE_TOKEN_DIGESTS" not in os.environ
        and "STYLEFORGE_LOCAL_OWNER" not in os.environ
        and "STYLEFORGE_TOOL_GRANTS" not in os.environ
    )


def has_tool_grant(tool: str, resource: str) -> bool:
    """Only explicit host grants apply to requests with a bound owner."""
    if _local_host():
        return True
    principal = current.get(None)
    if (not principal or not principal.owner or principal.mode not in {"local", "bearer"}
            or not tool or not resource):
        return False
    try:
        grants = json.loads(os.getenv("STYLEFORGE_TOOL_GRANTS", "[]"))
    except (ValueError, RecursionError):
        return False
    decision = {
        "mode": principal.mode, "owner": principal.owner, "tool": tool, "resource": resource,
    }
    if not isinstance(grants, list) or not all(
        isinstance(entry, dict) and entry.keys() == decision.keys()
        and entry["mode"] in ("local", "bearer")
        and all(isinstance(value, str) and value.strip() == value and value for value in entry.values())
        for entry in grants
    ):
        return False
    return decision in grants


@contextmanager
def request_source(user_id: str, text: str) -> Iterator[None]:
    """Bind the caller's original text before invoking agents and tools."""
    principal = current.get(None)
    source = None
    if principal and principal.owner:
        principal.require(user_id)
        source = _Source(principal, "request", " ".join(text.split()))
    token = _source.set(source)
    try:
        yield
    finally:
        _source.reset(token)


@contextmanager
def wardrobe_name_source(connection: Any, item_id: str) -> Iterator[str]:
    """Bind a verified active wardrobe item's name for a host-directed search."""
    from styleforge.repositories.wardrobe_repository import visible_item_name

    principal = current.get(None)
    if not principal or not principal.owner:
        raise PermissionError("Missing resource owner")
    name = visible_item_name(connection, principal.owner, item_id)
    if not name or not name.strip():
        raise PermissionError("Resource unavailable")
    token = _source.set(_Source(principal, f"item:{item_id}", " ".join(name.split())))
    try:
        yield name
    finally:
        _source.reset(token)


def authorized_read(tool: str, fields: dict[str, Any]) -> bool:
    if _local_host():
        return True
    source = _source.get()
    if not source or source.principal != current.get(None) or not has_tool_grant(tool, source.resource):
        return False
    if source.resource == "request":
        # Do not let generated or recalled values silently join a public query.
        return bool(source.text) and any(fields.values()) and all(
            isinstance(value, str) and value in source.text for value in fields.values()
        )
    return tool == "search_web" and fields == {"query": source.text}


def permitted_destination(tool: str, fields: dict[str, str]) -> bool:
    raw = os.getenv("STYLEFORGE_PUBLIC_DESTINATIONS")
    if raw is None:
        return _local_host()
    try:
        policy = json.loads(raw)
    except (ValueError, RecursionError):
        return False
    if not isinstance(policy, dict):
        return False
    approved = policy.get(tool)
    # Match the complete normalized payload. Even optional fields must be approved.
    return isinstance(approved, list) and bool(fields) and fields in approved
