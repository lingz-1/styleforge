"""Optional local scanner. Keep the package off the default import path."""

import logging
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

log = logging.getLogger(__name__)
_lock = Lock()


@lru_cache(maxsize=1)
def _engine():
    from prompt_shield import PromptShieldEngine

    if any(os.getenv(f"PROMPT_SHIELD_{key}_ENABLED", "false").lower() != "false"
           for key in ("VAULT", "FEEDBACK", "CANARY")):
        raise RuntimeError("Conflicting prompt-shield persistence settings")
    root = Path(__file__).resolve().parents[4]
    return PromptShieldEngine(
        data_dir=str(root / "artifacts" / "security" / "shield"),
        config_dict={
            "strict_mode": True,
            "vault": {"enabled": False},
            "feedback": {"enabled": False},
            "history": {"enabled": False},
            "canary": {"enabled": False},
            "alerting": {"enabled": False},
            "detectors": {"d022_semantic_classifier": {"enabled": False}},
        },
    )


def additional_signal(text: str) -> str | None:
    mode = os.getenv("STYLEFORGE_PROMPT_SHIELD", "off").strip().lower()
    if mode == "off":
        return None
    if mode not in {"shadow", "block", "enforce"}:
        return "scanner_unavailable"
    start = perf_counter()
    try:
        with _lock:
            action = _engine().scan(text).action.name
        if action not in {"PASS", "BLOCK", "FLAG", "LOG"}:
            raise ValueError
        result = "shield_detected" if action == "BLOCK" or (
            action == "FLAG" and mode != "block"
        ) else None
    except Exception:
        result = "scanner_unavailable"
    log.log(
        logging.WARNING if result == "scanner_unavailable" else logging.INFO,
        "security.scanner mode=%s result=%s latency_ms=%.2f",
        mode, result or "clean", (perf_counter() - start) * 1000,
    )
    return None if mode == "shadow" else result
