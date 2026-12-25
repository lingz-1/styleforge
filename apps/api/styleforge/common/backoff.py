"""Bounded exponential retry delays shared by model and task recovery."""

import random
import time
from email.utils import parsedate_to_datetime


def delay(attempt, base=0.5, cap=8, jitter=True):
    value = min(cap, base * 2 ** min(max(attempt - 1, 0), 16))
    return random.uniform(value / 2, value) if jitter else value


def retry_after(error):
    response = getattr(error, "response", None)
    raw = getattr(response, "headers", {}).get("retry-after", "")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        try:
            return max(0, parsedate_to_datetime(raw).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 0


def pause(attempt, error):
    from styleforge.common.resilience import check_active
    from styleforge.llm.client import _REQUEST_DEADLINE
    from styleforge.llm.turn_budget import budget

    seconds = max(delay(attempt), retry_after(error))
    deadline = _REQUEST_DEADLINE.get()
    pool = budget.get()
    if (
        seconds > 30
        or (deadline is not None and time.perf_counter() + seconds >= deadline)
        or (pool and time.monotonic() + seconds >= pool.deadline)
    ):
        return False
    check_active()
    time.sleep(seconds)
    check_active()
    return True
