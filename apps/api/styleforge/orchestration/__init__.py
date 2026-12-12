"""Task-level routing contracts for the current production workflow."""

from __future__ import annotations

__all__ = ["TaskRoute", "TaskType", "build_task_route"]


def __getattr__(name: str):
    """Load shared routing contracts lazily during package imports."""
    if name in {"TaskRoute", "TaskType", "build_task_route"}:
        from styleforge.orchestration.task_router import TaskRoute, TaskType, build_task_route

        return {
            "TaskRoute": TaskRoute,
            "TaskType": TaskType,
            "build_task_route": build_task_route,
        }[name]
    raise AttributeError(name)
