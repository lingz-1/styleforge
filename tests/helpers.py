"""Shared in-memory factories for tests (no disk, no GPU)."""

from __future__ import annotations

from styleforge.core.schemas import CatalogItem, EmbeddingStatus, ImageStatus
from styleforge.orchestration.semantic_router import SemanticRouteOutcome
from styleforge.orchestration.task_router import TaskType, build_task_route
from tests.llm.fake_llm import fake_diagnostics


class ExplicitSemanticRouter:
    """Test double for the current semantic-routing contract.

    It never parses request text. An explicit route supplied by the workflow
    wins; otherwise the controlled test's declared default is used.
    """

    def __init__(self, default_task_type: TaskType) -> None:
        self.default_task_type = default_task_type

    def route(self, _request: str, *, requested_task_type=None, **_kwargs):
        task_type = (
            TaskType(requested_task_type)
            if requested_task_type is not None
            else self.default_task_type
        )
        return SemanticRouteOutcome(
            route=build_task_route(task_type),
            diagnostics=fake_diagnostics(),
        )


def make_item(
    item_id: str,
    item_type: str,
    name: str = "",
    color: str = "",
    gender: str = "women",
    source: str = "polyvore",
    features: tuple[str, ...] = (),
    description: str = "",
) -> CatalogItem:
    return CatalogItem(
        item_id=item_id,
        source=source,
        gender=gender,
        item_type=item_type,
        main_category=item_type,
        name=name,
        color=color,
        description=description,
        features=tuple(features),
        image_filename="",
        relative_image_path="",
        image_status=ImageStatus.UNBOUND,
        embedding_status=EmbeddingStatus.PENDING,
    )
