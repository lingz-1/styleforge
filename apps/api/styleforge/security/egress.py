"""Restrict provider-bound text to host-approved public values in protected mode."""

import json
import os


def permitted_destination(tool: str, fields: dict[str, str]) -> bool:
    raw = os.getenv("STYLEFORGE_PUBLIC_DESTINATIONS")
    if raw is None:
        return "STYLEFORGE_TOKEN_DIGESTS" not in os.environ and "STYLEFORGE_LOCAL_OWNER" not in os.environ
    try:
        policy = json.loads(raw)
    except ValueError:
        return False
    if not isinstance(policy, dict):
        return False
    approved = policy.get(tool)
    # Match the complete normalized payload. Even optional fields must be approved.
    return isinstance(approved, list) and bool(fields) and fields in approved
