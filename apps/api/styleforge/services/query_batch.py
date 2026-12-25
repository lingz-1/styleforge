"""Coalesce only text already waiting for the same local CLIP encoder."""

from collections import deque
from dataclasses import dataclass
from threading import Condition
from time import perf_counter
from typing import Any


@dataclass
class _Request:
    queries: tuple[str, ...]
    queued: float
    vector: Any = None
    error: Exception | None = None
    start: float = 0.0
    end: float = 0.0
    batch: int = 0


class QueryBatch:
    def __init__(self, size: int = 8):
        self._size = max(1, size)
        self._pending: deque[_Request] = deque()
        self._ready = Condition()
        self._busy = False

    def encode(self, query, encode_many, model_lock):
        """Callers take turns leading a batch. No background thread or cache."""
        vectors, timing = self.encode_group([query], encode_many, model_lock)
        return vectors[0], timing

    def encode_group(self, queries, encode_many, model_lock):
        mine = _Request(tuple(queries), perf_counter())
        with self._ready:
            self._pending.append(mine)
            while True:
                if mine.end:
                    break
                if not self._busy and self._pending[0] is mine:
                    self._busy = True
                    group = [self._pending.popleft()
                             for _ in range(min(len(self._pending), self._size))]
                    break
                self._ready.wait()
        if not mine.end:
            try:
                with model_lock:
                    started = perf_counter()
                    for job in group:
                        job.start = started
                        job.batch = len(group)
                    try:
                        texts = [text for job in group for text in job.queries]
                        vectors = encode_many(texts)
                        if len(vectors) != len(texts):
                            raise ValueError("Text batch length mismatch")
                        offset = 0
                        for job in group:
                            job.vector = vectors[offset:offset + len(job.queries)]
                            offset += len(job.queries)
                    except Exception as error:
                        if len(group) == 1:
                            mine.error = error
                        else:
                            # A malformed request must not degrade every other query.
                            for job in group:
                                try:
                                    job.vector = encode_many(list(job.queries))
                                    if len(job.vector) != len(job.queries):
                                        raise ValueError("Text batch length mismatch")
                                except Exception as single_error:
                                    job.error = single_error
            finally:
                with self._ready:
                    ended = perf_counter()
                    for job in group:
                        job.end = ended
                    self._busy = False
                    self._ready.notify_all()
        if mine.error is not None:
            raise mine.error
        if mine.vector is None:
            raise ValueError("Text encoder did not produce a vector")
        return mine.vector, {
            "batch_size": mine.batch,
            "wait_ms": (mine.start - mine.queued) * 1000,
            "model_ms": (mine.end - mine.start) * 1000,
        }
