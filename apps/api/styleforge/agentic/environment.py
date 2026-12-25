"""Deterministic Environment for the bounded Agent workflow.

The Environment supplies facts and executes tools; it never decides *what the
user wants*. It owns:
  - building ``EnvironmentFacts`` from the immutable request snapshot,
  - the four loop tools (inspect / search / modify / check), where
    ``modify_outfit`` applies a plan to the Agent's *draft*, validates the
    complete resulting state physically, and only then updates the draft.

The draft never touches real session state before the workflow commits a result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from styleforge.core.categories import OUTFIT_SLOTS, infer_slot
from styleforge.models.agentic_contract import (
    CheckEnvironmentResult,
    EnvironmentFacts,
    GarmentLayer,
    InteractionContext,
    ItemSnapshot,
    ModifyPlan,
    OutfitSnapshot,
    Placement,
    SkillResult,
    WardrobeSearchResult,
    WebSearchResult,
)
from styleforge.agentic.context.wardrobe_index import build_wardrobe_index
from styleforge.orchestration.semantic_constraints import item_satisfies_constraints
from styleforge.services.item_evidence import feature_sources
from styleforge.tools.weather.schemas import WeatherFacts
from styleforge.integrations.mcp.telemetry import capture_mcp_traces
from styleforge.models.context import ContextPack
from styleforge.models.task import TaskExecutionInput
from styleforge.repositories.catalog_repository import fetch_items_by_ids
from styleforge.services.wardrobe_retrieval import (
    balanced_keyword_candidate_ids,
    keyword_retrieve_wardrobe,
)
from styleforge.services.catalog_attributes import effective_catalog_facts
from styleforge.services.requirement_evidence import select_product_evidence_candidates
from styleforge.services.retrieval_planning import build_structured_retrieval_plan

from styleforge.agentic.structure import (
    PlacedItem,
    check_structure,
    effective_layer,
    placement_error,
    structure_for,
)


@dataclass
class Draft:
    """The Agent's working copy of the outfit under edit.

    ``outfit.items`` carries each item's physical structure; ``layers`` records
    the layer each added/replaced item was placed on (the Agent's decision).
    Both live inside the shadow — nothing here is ever committed.
    """

    outfit: OutfitSnapshot
    layers: dict[str, GarmentLayer] = field(default_factory=dict)


def _item_snapshot_from_row(row: Any) -> ItemSnapshot:
    explicit_features = tuple(json.loads(row["features_json"] or "[]"))
    facts = effective_catalog_facts(
        color=row["color"] or "",
        features=explicit_features,
        attributes_json=row.get("attributes_json", "{}"),
    )
    return ItemSnapshot(
        item_id=row["item_id"],
        name=row["name"] or "",
        item_type=row["item_type"] or "",
        color=facts.color,
        color_source=(
            "visual_inference" if facts.color_source == "visual_inference" else "catalog"
        ),
        color_confidence=facts.confidence or None,
        description=row["description"] or "",
        features=list(facts.features),
        feature_sources=facts.feature_sources,
        visual_description=facts.visual_description,
        color_conflict=facts.color_conflict,
        structure=structure_for(row["item_type"] or ""),
    )


def _item_snapshot_from_catalog(
    item: Any,
    *,
    visual_color: Any | None = None,
) -> ItemSnapshot:
    return ItemSnapshot(
        item_id=item.item_id,
        name=item.name or "",
        item_type=item.item_type or "",
        color=(visual_color.color if visual_color is not None else item.color) or "",
        color_source=(
            "visual_inference"
            if visual_color is not None or item.color_source == "visual_inference"
            else "catalog"
        ),
        color_confidence=(
            visual_color.margin
            if visual_color is not None
            else (item.attribute_confidence or None)
        ),
        description=item.description or "",
        features=list(item.features),
        feature_sources=feature_sources(item),
        visual_description=getattr(item, "visual_description", ""),
        color_conflict=getattr(item, "color_conflict", False),
        structure=structure_for(item.item_type or ""),
    )


def _load_items(connection: Any, item_ids: list[str]) -> list[ItemSnapshot]:
    if not item_ids:
        return []
    rows = fetch_items_by_ids(connection, item_ids)
    by_id = {row["item_id"]: row for row in rows}
    return [_item_snapshot_from_row(by_id[item_id]) for item_id in item_ids if item_id in by_id]


def _wardrobe_summary(items: list[Any], request: str = "") -> dict[str, Any]:
    """Compact wardrobe capability index (see ``wardrobe_index``).

    The old full item dump (~262 KB for 2080 items) blew ContextGuard's 40 K
    budget and the Stylist got a truncated wardrobe. The prompt carries a
    count-level index plus a bounded request-scoped candidate slate; further
    concrete ids are fetched through ``search_wardrobe`` only when needed.
    """
    return build_wardrobe_index(items, request=request)


def resolve_active_outfit(
    connection: Any,
    task_input: TaskExecutionInput,
    context_pack: ContextPack | None,
) -> OutfitSnapshot | None:
    """Resolve the outfit the user is editing from task input + session context.

    ``current_item_ids`` travels with the request (the frontend session keeps
    it); when only an ``outfit_id`` is given, the environment falls back to the
    latest stored candidate outfit with that id.
    """
    outfit_id = task_input.current_outfit_id or (
        context_pack.outfit_context.current_outfit_id if context_pack else ""
    )
    item_ids = list(task_input.current_item_ids) or list(
        (context_pack.outfit_context.current_item_ids if context_pack else [])
    )
    if not item_ids and outfit_id:
        row = connection.execute(
            """
            SELECT c.item_ids_json
            FROM candidate_outfits AS c
            JOIN styling_runs AS s ON s.run_id = c.run_id
            WHERE c.outfit_id = %s AND s.user_id = %s
            ORDER BY s.created_at DESC
            LIMIT 1
            """,
            (outfit_id, task_input.user_id),
        ).fetchone()
        if row is not None:
            item_ids = json.loads(row["item_ids_json"] or "[]")
    if not outfit_id and not item_ids:
        return None
    return OutfitSnapshot(
        outfit_id=outfit_id or "active_outfit",
        item_ids=item_ids,
        items=_load_items(connection, item_ids),
    )


def recent_visible_outfits(connection: Any, user_id: str, limit: int = 4) -> list[OutfitSnapshot]:
    """The user's most recently generated candidate outfits (conversation view)."""
    rows = connection.execute(
        """
        SELECT c.outfit_id, c.item_ids_json
        FROM candidate_outfits AS c
        JOIN styling_runs AS s ON s.run_id = c.run_id
        WHERE s.user_id = %s AND s.status = 'completed'
        ORDER BY s.created_at DESC, c.rank NULLS LAST
        LIMIT %s
        """,
        (user_id, limit),
    ).fetchall()
    outfits: list[OutfitSnapshot] = []
    for row in rows:
        item_ids = json.loads(row["item_ids_json"] or "[]")
        outfits.append(
            OutfitSnapshot(
                outfit_id=row["outfit_id"],
                item_ids=item_ids,
                items=_load_items(connection, item_ids),
            )
        )
    return outfits


def build_facts(
    connection: Any,
    task_input: TaskExecutionInput,
    context_pack: ContextPack | None,
    wardrobe_items: list[Any],
) -> EnvironmentFacts:
    """Freeze the EnvironmentFacts the Agent may rely on.

    ``context_pack`` is the immutable request snapshot shared by all agents.
    """
    interaction = InteractionContext(
        active_outfit_id=task_input.current_outfit_id or None,
        selected_item_id=task_input.selected_item_id or None,
    )
    active_outfit = resolve_active_outfit(connection, task_input, context_pack)
    selected_item = None
    if task_input.selected_item_id:
        selected = _load_items(connection, [task_input.selected_item_id])
        selected_item = selected[0] if selected else None
    weather = None
    memory_profile: dict[str, Any] = {}
    if context_pack is not None:
        weather = context_pack.environment_context.weather
        preferences = context_pack.user_context.preferences or {}
        raw_memory = preferences.get("memory_profile")
        # ContextPack stores preference evidence as a *list* of
        # records (ContextPackBuilder -> list_preferences); EnvironmentFacts
        # expects a dict snapshot. Normalise at the program boundary so a real
        # user with memories does not trip the contract validation.
        if isinstance(raw_memory, dict):
            memory_profile = raw_memory
        elif isinstance(raw_memory, list) and raw_memory:
            memory_profile = {"preferences": raw_memory}
    return EnvironmentFacts(
        interaction=interaction,
        visible_outfits=recent_visible_outfits(connection, task_input.user_id),
        active_outfit=active_outfit,
        selected_item=selected_item,
        wardrobe_summary=_wardrobe_summary(wardrobe_items, request=task_input.request),
        weather=weather,
        memory_profile=memory_profile,
    )


class Environment:
    """Deterministic tools over the shadow draft. Facts only, no decisions."""

    def __init__(
        self,
        connection: Any,
        wardrobe_items: list[Any],
        facts: EnvironmentFacts,
        *,
        search_limit: int = 12,
        wardrobe_retriever: Any | None = None,
        web_search_provider: Any | None = None,
        weather_provider: Any | None = None,
        skills_root: Path | None = None,
        connection_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.connection = connection
        self.connection_factory = connection_factory
        self.wardrobe_items = wardrobe_items
        self.facts = facts
        self.search_limit = search_limit
        self.wardrobe_retriever = wardrobe_retriever
        self.web_search_provider = web_search_provider
        self.web_search_has_hits: bool | None = None
        self.weather_provider = weather_provider
        self.skills_root = skills_root
        self._wardrobe_by_id = {item.item_id: item for item in wardrobe_items}
        self._visual_colors: dict[str, Any] = {}
        self.wardrobe_search_diagnostics: list[dict[str, Any]] = []
        self.mcp_call_traces: list[dict[str, Any]] = []
        self._weather_cache: dict[tuple[str, str], WeatherFacts] = {}
        self._wardrobe_search_cache: dict[tuple[Any, ...], WardrobeSearchResult] = {}
        # Last ``get_weather`` fact (if any) — surfaced in the recommend payload
        # so the frontend weather block can render what the Agent actually saw.
        self.last_weather_facts: WeatherFacts | None = None

    # --- helpers ---------------------------------------------------------

    def _snapshot_for(self, item_id: str) -> ItemSnapshot | None:
        """Resolve a mutable candidate item strictly from this user's wardrobe."""
        item = self._wardrobe_by_id.get(item_id)
        if item is not None:
            return _item_snapshot_from_catalog(
                item,
                visual_color=self._visual_colors.get(item_id),
            )
        return None

    def wardrobe_items_for(self, item_ids: list[str]) -> list[Any]:
        """Return authoritative catalog records for selected wardrobe ids."""
        resolved: list[Any] = []
        for item_id in item_ids:
            item = self._wardrobe_by_id.get(item_id)
            if item is None:
                continue
            visual_color = self._visual_colors.get(item_id)
            resolved.append(
                replace(item, color=visual_color.color)
                if visual_color is not None
                else item
            )
        return resolved

    def _infer_visual_colors(self, item_ids: list[str]) -> None:
        started_at = perf_counter()
        infer = getattr(self.wardrobe_retriever, "infer_item_colors", None)
        if infer is None:
            return
        items = [
            self._wardrobe_by_id[item_id]
            for item_id in item_ids
            if item_id in self._wardrobe_by_id
        ]
        try:
            if self.connection_factory is not None:
                with self.connection_factory() as connection:
                    outcome = infer(items, connection=connection)
            else:
                outcome = infer(items, connection=self.connection)
        except Exception as error:
            diagnostics = {
                "attempted": len(items),
                "inferred": 0,
                "errors": [type(error).__name__],
                "duration_ms": round((perf_counter() - started_at) * 1000.0, 2),
            }
        else:
            self._visual_colors.update(outcome.predictions)
            diagnostics = {
                "attempted": outcome.attempted,
                "inferred": len(outcome.predictions),
                "min_margin": outcome.min_margin,
                "errors": list(outcome.errors),
                "duration_ms": round((perf_counter() - started_at) * 1000.0, 2),
            }
        if self.wardrobe_search_diagnostics:
            self.wardrobe_search_diagnostics[-1]["visual_color_inference"] = diagnostics

    def snapshot_outfit(
        self,
        outfit_id: str,
        item_ids: list[str],
        *,
        reasoning: str = "",
    ) -> OutfitSnapshot:
        """Build one authoritative snapshot from the exact requested item set.

        Modify orchestration uses this as its sole base-draft constructor. A
        missing id is rejected instead of silently producing a partial or empty
        snapshot whose later diff would claim a false successful change.
        """
        normalized = list(dict.fromkeys(str(item_id) for item_id in item_ids if item_id))
        missing = [item_id for item_id in normalized if item_id not in self._wardrobe_by_id]
        if missing:
            raise ValueError(f"Outfit contains items outside the active wardrobe: {missing[:3]}")
        snapshots = [self._snapshot_for(item_id) for item_id in normalized]
        return OutfitSnapshot(
            outfit_id=outfit_id or "active_outfit",
            item_ids=normalized,
            items=[snapshot for snapshot in snapshots if snapshot is not None],
            reasoning=reasoning,
        )

    def _placed(self, draft: Draft) -> list[PlacedItem]:
        return [
            PlacedItem(
                item_id=item.item_id,
                structure=item.structure,
                assigned_layer=draft.layers.get(item.item_id),
            )
            for item in draft.outfit.items
        ]

    # --- tools -----------------------------------------------------------

    def _record_wardrobe_search(
        self,
        result: WardrobeSearchResult,
        started_at: float,
    ) -> WardrobeSearchResult:
        details = result.diagnostics or {}
        errors = [str(value) for value in details.get("errors") or [] if value]
        fallback_error = str(details.get("fallback_error") or "")
        if fallback_error:
            errors.append(fallback_error)
        self.wardrobe_search_diagnostics.append(
            {
                "query_chars": len(result.query),
                "mode": result.retrieval_mode,
                "matched": result.matched,
                "returned": len(result.results),
                "semantic_available": result.semantic_available,
                "degraded": bool(errors),
                "duration_ms": round(
                    max(0.0, (perf_counter() - started_at) * 1000.0),
                    2,
                ),
                "cache_hit": bool(details.get("cache_hit", False)),
                "requested_slots": list(details.get("requested_slots") or []),
                "errors": sorted(set(errors)),
            }
        )
        return result

    def inspect_outfit(self, outfit_id: str) -> OutfitSnapshot | None:
        """Read a snapshot; only facts that are already grounded."""
        candidates = []
        if self.facts.active_outfit is not None and self.facts.active_outfit.outfit_id == outfit_id:
            candidates.append(self.facts.active_outfit)
        candidates.extend(
            outfit for outfit in self.facts.visible_outfits if outfit.outfit_id == outfit_id
        )
        return candidates[0] if candidates else None

    def search_wardrobe(
        self,
        query: str,
        limit: int | None = None,
        *,
        slot: str = "",
        anchor_item_ids: list[str] | None = None,
        exclude_item_ids: list[str] | None = None,
    ) -> WardrobeSearchResult:
        """Hybrid semantic/keyword search, always scoped and capped at top-K.

        An empty result is a fact — the Agent decides what it means. The user
        may never demand "give me everything": the result is hard-capped.
        """
        started_at = perf_counter()
        cap = self.search_limit
        if limit is not None and limit > 0:
            cap = min(limit, cap)
        normalized_query = " ".join((query or "").strip().casefold().split())
        explicit_slot = slot if slot in OUTFIT_SLOTS else ""
        anchors = tuple(
            dict.fromkeys(
                str(item_id)
                for item_id in (anchor_item_ids or [])
                if str(item_id) in self._wardrobe_by_id
            )
        )
        excluded = frozenset(str(item_id) for item_id in (exclude_item_ids or []))
        scoped_items = [
            item
            for item in self.wardrobe_items
            if str(item.item_id) not in excluded
            and (not explicit_slot or infer_slot(str(item.item_type)) == explicit_slot)
        ]
        anchor_context = "; ".join(
            " ".join(
                str(value or "").strip()
                for value in (item.item_type, item.color, item.name)
                if str(value or "").strip()
            )
            for item_id in anchors
            for item in (self._wardrobe_by_id[item_id],)
        )
        effective_query = " ".join(
            part
            for part in (
                (query or "").strip(),
                f"{explicit_slot} fashion item" if explicit_slot else "",
                f"compatible with {anchor_context}" if anchor_context else "",
            )
            if part
        )[:500]
        cache_key = (
            normalized_query,
            cap,
            explicit_slot,
            anchors,
            tuple(sorted(excluded)),
        )
        cached = self._wardrobe_search_cache.get(cache_key)
        if cached is not None:
            result = cached.model_copy(deep=True)
            result.diagnostics = {**result.diagnostics, "cache_hit": True}
            return self._record_wardrobe_search(result, started_at)
        if self.wardrobe_retriever is not None:
            try:
                search_many = getattr(self.wardrobe_retriever, "search_many", None)
                use_scoped_batch = bool(search_many and (explicit_slot or anchors or excluded))
                if self.connection_factory is not None:
                    with self.connection_factory() as connection:
                        if use_scoped_batch:
                            outcome = search_many(
                                [effective_query],
                                [scoped_items],
                                connection=connection,
                                limit=cap,
                            )[0]
                        else:
                            outcome = self.wardrobe_retriever.search(
                                effective_query,
                                scoped_items,
                                connection=connection,
                                limit=cap,
                            )
                else:
                    if use_scoped_batch:
                        outcome = search_many(
                            [effective_query],
                            [scoped_items],
                            connection=self.connection,
                            limit=cap,
                        )[0]
                    else:
                        outcome = self.wardrobe_retriever.search(
                            effective_query,
                            scoped_items,
                            connection=self.connection,
                            limit=cap,
                        )
                results = [
                    snapshot
                    for item_id in outcome.item_ids
                    if (snapshot := self._snapshot_for(item_id)) is not None
                ]
                result = WardrobeSearchResult(
                    results=results,
                    matched=outcome.matched,
                    query=query,
                    retrieval_mode=outcome.mode,
                    semantic_available=outcome.semantic_available,
                    diagnostics={
                        **outcome.diagnostics,
                        "cache_hit": False,
                        "item_relevance_scores": dict(outcome.final_scores),
                        "explicit_slot": explicit_slot,
                        "anchor_item_ids": list(anchors),
                        "excluded_count": len(excluded),
                    },
                )
                self._wardrobe_search_cache[cache_key] = result.model_copy(deep=True)
                return self._record_wardrobe_search(
                    result,
                    started_at,
                )
            except Exception as error:
                fallback_error = type(error).__name__
        else:
            fallback_error = ""
        fallback = keyword_retrieve_wardrobe(effective_query, scoped_items, limit=cap)
        results = [
            snapshot
            for item_id in fallback.item_ids
            if (snapshot := self._snapshot_for(item_id)) is not None
        ]
        result = WardrobeSearchResult(
            results=results,
            matched=fallback.matched,
            query=query,
            diagnostics={
                **fallback.diagnostics,
                **({"fallback_error": fallback_error} if fallback_error else {}),
                "cache_hit": False,
                "explicit_slot": explicit_slot,
                "anchor_item_ids": list(anchors),
                "excluded_count": len(excluded),
            },
        )
        self._wardrobe_search_cache[cache_key] = result.model_copy(deep=True)
        return self._record_wardrobe_search(
            result,
            started_at,
        )

    def search_wardrobe_many(
        self,
        queries: list[str],
        wardrobe_groups: list[list[Any]],
        *,
        limit: int = 2,
    ) -> list[WardrobeSearchResult]:
        """Batch independent scoped searches through one embedding encode."""

        if len(queries) != len(wardrobe_groups):
            raise ValueError("queries and wardrobe_groups must have equal length")
        if not queries:
            return []
        cap = max(1, min(int(limit), self.search_limit))
        search_many = getattr(self.wardrobe_retriever, "search_many", None)
        outcomes = None
        fallback_error = ""
        if search_many is not None:
            try:
                if self.connection_factory is not None:
                    with self.connection_factory() as connection:
                        outcomes = search_many(
                            queries,
                            wardrobe_groups,
                            connection=connection,
                            limit=cap,
                        )
                else:
                    outcomes = search_many(
                        queries,
                        wardrobe_groups,
                        connection=self.connection,
                        limit=cap,
                    )
            except Exception as error:
                fallback_error = type(error).__name__
                outcomes = None

        results: list[WardrobeSearchResult] = []
        for index, (query, group) in enumerate(zip(queries, wardrobe_groups, strict=True)):
            started_at = perf_counter()
            if outcomes is not None:
                outcome = outcomes[index]
                result = WardrobeSearchResult(
                    results=[
                        snapshot
                        for item_id in outcome.item_ids
                        if (snapshot := self._snapshot_for(str(item_id))) is not None
                    ],
                    matched=outcome.matched,
                    query=query,
                    retrieval_mode=outcome.mode,
                    semantic_available=outcome.semantic_available,
                    diagnostics={
                        **outcome.diagnostics,
                        "item_relevance_scores": dict(outcome.final_scores),
                    },
                )
            else:
                fallback = keyword_retrieve_wardrobe(query, group, limit=cap)
                result = WardrobeSearchResult(
                    results=[
                        snapshot
                        for item_id in fallback.item_ids
                        if (snapshot := self._snapshot_for(str(item_id))) is not None
                    ],
                    matched=fallback.matched,
                    query=query,
                    diagnostics={
                        **fallback.diagnostics,
                        **({"fallback_error": fallback_error} if fallback_error else {}),
                    },
                )
            results.append(self._record_wardrobe_search(result, started_at))
        return results

    def prefetch_request_candidates(
        self,
        query: str,
        *,
        exclude_ids: set[str] | None = None,
        limit: int = 16,
        infer_visual_colors: bool = True,
        semantic_query: str = "",
        required_slots: list[str] | None = None,
        slot_choices: list[Any] | None = None,
        item_constraints: list[Any] | None = None,
        look_briefs: list[Any] | None = None,
        fit_goals: list[Any] | None = None,
        anchor_item_ids: list[str] | None = None,
    ) -> list[ItemSnapshot]:
        """Return a bounded slate using router-owned structured semantics.

        Legacy callers without structured fields retain the previous single
        semantic search.  Production recommendation and modification paths use
        batched per-slot searches so hard constraints and anchor context shape
        the candidate pool before any Stylist call.
        """
        excluded = exclude_ids or set()
        structured = bool(
            required_slots
            or slot_choices
            or item_constraints
            or look_briefs
            or fit_goals
            or anchor_item_ids
        )
        if structured:
            candidates = [
                item
                for item in self.wardrobe_items
                if item.item_id not in excluded
                and item_satisfies_constraints(item, item_constraints)
            ]
            by_slot: dict[str, list[Any]] = {}
            for item in candidates:
                slot = infer_slot(str(item.item_type))
                if slot != "other":
                    by_slot.setdefault(slot, []).append(item)
            anchor_rows = [
                self._wardrobe_by_id[item_id]
                for item_id in anchor_item_ids or []
                if item_id in self._wardrobe_by_id
            ]
            anchor_context = "; ".join(
                " ".join(
                    str(value or "").strip()
                    for value in (item.item_type, item.color, item.name)
                    if str(value or "").strip()
                )
                for item in anchor_rows[:6]
            )
            plan = build_structured_retrieval_plan(
                base_query=semantic_query or query,
                available_slots=by_slot,
                required_slots=required_slots,
                slot_choices=slot_choices,
                look_briefs=look_briefs,
                fit_goals=fit_goals,
                anchor_context=anchor_context,
                candidate_limit=limit,
                per_search_limit=3,
            )
            searches = list(plan.searches)
            # Preserve the proven global relevance ranking as the candidate
            # spine. Slot searches supplement it with required coverage and
            # controlled diversity instead of replacing it.
            batch_results = self.search_wardrobe_many(
                [semantic_query or query, *[search.query for search in searches]],
                [candidates, *[by_slot.get(search.slot, []) for search in searches]],
                limit=self.search_limit,
            )
            global_result = batch_results[0]
            results = batch_results[1:]
            self.request_relevance_scores = {}
            evidence_relevance_scores: dict[str, float] = {}
            rows_by_search: list[list[str]] = []
            for result_index, result in enumerate(batch_results):
                scores = result.diagnostics.get("item_relevance_scores") or {}
                is_evidence_search = (
                    result_index > 0
                    and searches[result_index - 1].brief_id.startswith("evidence-")
                )
                target_scores = (
                    evidence_relevance_scores
                    if is_evidence_search
                    else self.request_relevance_scores
                )
                for item_id, score in scores.items():
                    target_scores[str(item_id)] = max(
                        target_scores.get(str(item_id), 0.0),
                        float(score),
                    )
            for result in results:
                rows_by_search.append([item.item_id for item in result.results])

            evidence_selection = select_product_evidence_candidates(
                items=candidates,
                fit_goals=fit_goals,
                relevance_scores=self.request_relevance_scores,
                per_goal_limit=2,
                total_limit=min(8, plan.candidate_limit),
            )

            selected_ids: list[str] = []
            seen: set[str] = set()

            def take(item_id: str) -> None:
                if item_id in seen or item_id in excluded or item_id not in self._wardrobe_by_id:
                    return
                seen.add(item_id)
                selected_ids.append(item_id)

            # Catalog-verified candidates get a small reserved lane before
            # approximate similarity results consume the bounded slate.
            for item_id in evidence_selection.item_ids:
                take(item_id)
            for item in global_result.results:
                take(item.item_id)
                if len(selected_ids) >= min(self.search_limit, plan.candidate_limit):
                    break
            # User-owned required slots receive guaranteed first-pass coverage.
            for required_slot in plan.required_slots:
                for search, item_ids in zip(searches, rows_by_search, strict=True):
                    if search.slot == required_slot and item_ids:
                        take(item_ids[0])
                    if len(selected_ids) >= plan.candidate_limit:
                        break
            # Guarantee only the structural core. Optional bag/accessory slots
            # enter through relevance or explicit requirements, not quotas.
            for slot in ("top", "bottom", "one_piece", "footwear"):
                for search, item_ids in zip(searches, rows_by_search, strict=True):
                    if search.slot == slot and item_ids:
                        take(item_ids[0])
                        break
            # Round-robin style directions prevents one look from consuming the slate.
            for rank in range(3):
                for item_ids in rows_by_search:
                    if rank < len(item_ids):
                        take(item_ids[rank])
                    if len(selected_ids) >= plan.candidate_limit:
                        break
                if len(selected_ids) >= plan.candidate_limit:
                    break
            if len(selected_ids) < plan.candidate_limit:
                balanced_ids = balanced_keyword_candidate_ids(
                    query,
                    candidates,
                    per_slot=3,
                    limit=plan.candidate_limit,
                )
                for item_id in balanced_ids:
                    take(item_id)
                    if len(selected_ids) >= plan.candidate_limit:
                        break
            selected_ids = selected_ids[: plan.candidate_limit]
            if self.wardrobe_search_diagnostics:
                self.wardrobe_search_diagnostics[-1]["structured_prefetch"] = {
                    "search_count": len(searches),
                    "global_candidate_count": len(global_result.results),
                    "direction_count": len({
                        search.brief_id for search in searches
                        if not search.brief_id.startswith("evidence-")
                    }),
                    "evidence_search_count": sum(
                        search.brief_id.startswith("evidence-") for search in searches
                    ),
                    "slots": list(dict.fromkeys(search.slot for search in searches)),
                    "required_slots": list(plan.required_slots),
                    "candidate_count": len(selected_ids),
                    "anchor_count": len(anchor_rows),
                    "constraint_filtered_count": len(self.wardrobe_items) - len(candidates),
                    "product_evidence": {
                        "pinned_item_ids": list(evidence_selection.item_ids),
                        "qualified_count": len(evidence_selection.item_ids),
                        "evidence_search_scored_count": len(evidence_relevance_scores),
                        "unresolved_requirement_ids": list(
                            evidence_selection.unresolved_requirement_ids
                        ),
                        "groups": [
                            {
                                "requirement_id": group.requirement_id,
                                "source_text": group.source_text,
                                "slot": group.slot,
                                "status": group.status,
                                "item_ids": list(group.item_ids),
                            }
                            for group in evidence_selection.groups
                        ],
                    },
                }
            if infer_visual_colors:
                self._infer_visual_colors(selected_ids)
            elif self.wardrobe_search_diagnostics:
                self.wardrobe_search_diagnostics[-1]["visual_color_inference"] = {
                    "attempted": 0,
                    "inferred": 0,
                    "errors": [],
                    "skipped": True,
                    "reason": "request_fast_path_uses_persisted_attributes",
                    "duration_ms": 0.0,
                }
            return [
                snapshot
                for item_id in selected_ids
                if (snapshot := self._snapshot_for(item_id)) is not None
            ]

        semantic = self.search_wardrobe(semantic_query or query, limit=self.search_limit)
        self.request_relevance_scores = dict(semantic.diagnostics.get("item_relevance_scores") or {})
        balanced_ids = balanced_keyword_candidate_ids(
            query,
            self.wardrobe_items,
            per_slot=3,
            limit=limit,
        )
        # Preserve semantic neighbours first while reserving category coverage.
        # Full local scores supply relevant alternatives beyond the top-K tool.
        ranked_ids = sorted(self.request_relevance_scores,
                            key=lambda uid: -self.request_relevance_scores[uid])
        priority = list(dict.fromkeys([*[item.item_id for item in semantic.results],
                                      *ranked_ids, *balanced_ids]))
        groups: dict[str, list[str]] = {}
        for uid in priority:
            if uid in self._wardrobe_by_id and uid not in excluded:
                groups.setdefault(infer_slot(self._wardrobe_by_id[uid].item_type), []).append(uid)
        ordered_ids = [values[0] for values in groups.values()]
        ordered_ids.extend(uid for uid in priority if uid not in ordered_ids)
        selected_ids = [
            item_id
            for item_id in dict.fromkeys(ordered_ids)
            if item_id in self._wardrobe_by_id and item_id not in excluded
        ][: max(1, limit)]
        if infer_visual_colors:
            self._infer_visual_colors(selected_ids)
        elif self.wardrobe_search_diagnostics:
            self.wardrobe_search_diagnostics[-1]["visual_color_inference"] = {
                "attempted": 0,
                "inferred": 0,
                "errors": [],
                "skipped": True,
                "reason": "request_fast_path_uses_persisted_attributes",
                "duration_ms": 0.0,
            }
        return [
            snapshot
            for item_id in selected_ids
            if (snapshot := self._snapshot_for(item_id)) is not None
        ]

    def search_web(self, query: str) -> WebSearchResult:
        """Web search for outfit / occasion / activity knowledge beyond the
        wardrobe. Results are knowledge references only — never item ids.

        An unconfigured provider degrades to an ``available=False`` fact; a
        failed call carries an ``error``. Either way the Agent keeps working.
        """
        if self.web_search_provider is None:
            result = WebSearchResult(query=query, error="联网搜索未配置", available=False)
        else:
            result = self.web_search_provider.search((query or "").strip()[:200])
        # Track only the availability of sources, never their untrusted text.
        self.web_search_has_hits = bool(
            self.web_search_has_hits or (result.available and not result.error and result.results)
        )
        return result

    def load_skill(self, skill_name: str) -> SkillResult:
        """Load procedural task knowledge (e.g. event_outfit_planning).

        A skill is a SKILL.md under ``skills_root/tasks/{name}/``; the content
        teaches *how to investigate and decide* for a class of tasks, never
        concrete outfit choices. Missing / unconfigured degrades to an
        ``available=False`` fact — the Agent decides on its own.
        """
        name = (skill_name or "").strip().replace(".", "/")
        if not name or self.skills_root is None:
            return SkillResult(name=skill_name, error="技能未配置", available=False)
        candidates = [
            self.skills_root / "tasks" / name / "SKILL.md",
            self.skills_root / "tasks" / f"{name}.md",
        ]
        for path in candidates:
            if path.is_file():
                try:
                    content = path.read_text(encoding="utf-8").strip()
                except OSError as error:
                    return SkillResult(
                        name=skill_name,
                        error=f"技能读取失败：{type(error).__name__}",
                        available=False,
                    )
                if not content:
                    return SkillResult(name=skill_name, error="技能内容为空", available=False)
                return SkillResult(name=name, content=content, available=True)
        return SkillResult(name=skill_name, error=f"未找到技能 {skill_name}", available=False)

    def get_weather(self, location: str, date_expression: str = "") -> WeatherFacts:
        """Resolve a named location and fetch its near-term forecast facts.

        ``date_expression`` is honoured when it is a plain ISO date (single day);
        otherwise the near-3-day default window is used. An unconfigured or
        unresolvable provider returns an ``unavailable`` fact, never raises.
        """
        provider = self.weather_provider
        query = (location or "").strip()
        cache_key = (query.casefold(), date_expression.strip().casefold())
        cached = self._weather_cache.get(cache_key)
        if cached is not None:
            if cached.status == "available":
                self.last_weather_facts = cached
            return cached.model_copy(deep=True)
        if provider is None or not query:
            result = WeatherFacts.unavailable(
                requested_location=query
                or (self.facts.weather or {}).get("requested_location", ""),
                requested_date=date_expression,
                error_code="tool_disabled",
                error_message="天气工具未配置或未提供地点",
            )
            self._weather_cache[cache_key] = result
            return result.model_copy(deep=True)
        with capture_mcp_traces() as mcp_traces:
            resolved = provider.resolve_location(query)
            if resolved is None:
                self.mcp_call_traces.extend(mcp_traces)
                result = WeatherFacts.unavailable(
                    requested_location=query,
                    requested_date=date_expression,
                    error_code="location_unresolved",
                    error_message=f"无法解析地点「{query}」",
                )
                self._weather_cache[cache_key] = result
                return result.model_copy(deep=True)
            local_today = getattr(provider, "current_date", None)
            today = local_today(resolved.timezone) if callable(local_today) else date.today()
            start = today
            end = today + timedelta(days=2)
            expr = date_expression.strip()
            try:
                if expr and len(expr) >= 8 and expr.replace("-", "").isdigit():
                    start = end = date.fromisoformat(expr[:10])
            except ValueError:
                pass  # fall back to the near-3-day window
            result = provider.forecast_range(resolved, start, end)
        self.mcp_call_traces.extend(mcp_traces)
        self._weather_cache[cache_key] = result
        if result.status == "available":
            self.last_weather_facts = result
        return result.model_copy(deep=True)

    def _resolve_placement(
        self,
        snapshot: ItemSnapshot,
        placement: Placement | None,
    ) -> tuple[Placement | None, str | None]:
        """Fill missing region/layer from the garment's structure facts.

        The region is a structural fact (the garment's allowed region) and the
        layer falls back to the garment's effective (lowest) layer; the Agent's
        explicit values win when present. A *wrong* explicit value is still a
        physical error. Returns (placement, None) when resolved, else
        (None, issue).
        """
        if snapshot.structure is None:
            if placement is None or placement.region is None:
                return None, "未知物理结构且未显式指定 placement"
            # UNKNOWN type with an explicit placement: verify it verbatim.
            error = placement_error(None, placement)
            return (placement, None) if error is None else (None, error)
        region = (
            placement.region
            if placement is not None and placement.region is not None
            else snapshot.structure.allowed_region
        )
        layer = (
            placement.layer
            if placement is not None and placement.layer is not None
            else effective_layer(snapshot.structure)
        )
        resolved = Placement(region=region, layer=layer)
        error = placement_error(snapshot.structure, resolved)
        if error is not None:
            return None, error
        return resolved, None

    def modify_outfit(
        self,
        draft: Draft,
        plan: ModifyPlan,
    ) -> tuple[Draft | None, list[str]]:
        """Apply a plan to the draft; on physical failure the draft is untouched.

        Validation is on the *complete resulting state* (never step-wise), so a
        replace (remove+add) is not falsely killed mid-way. Returns the new
        draft when legal, otherwise ``None`` plus the issues for the Agent to
        replan on.
        """
        if not plan.ops:
            return Draft(outfit=draft.outfit, layers=dict(draft.layers)), []

        item_ids = list(draft.outfit.item_ids)
        items = list(draft.outfit.items)
        layers = dict(draft.layers)
        for op in plan.ops:
            if op.action == "remove":
                if op.item_id not in item_ids:
                    return None, [f"无法移除 {op.item_id}：不在当前搭配中"]
                item_ids = [item_id for item_id in item_ids if item_id != op.item_id]
                items = [item for item in items if item.item_id != op.item_id]
                layers.pop(op.item_id, None)
            elif op.action == "add":
                if op.item_id in item_ids:
                    return None, [f"无法添加 {op.item_id}：已在搭配中"]
                snapshot = self._snapshot_for(op.item_id)
                if snapshot is None:
                    return None, [f"无法添加 {op.item_id}：衣橱中不存在该单品"]
                resolved, issue = self._resolve_placement(snapshot, op.placement)
                if issue is not None:
                    return None, [f"单品 {op.item_id}：{issue}"]
                assert resolved is not None
                layers[op.item_id] = resolved.layer
                item_ids.append(op.item_id)
                items.append(snapshot)
            elif op.action == "replace":
                if op.item_id not in item_ids:
                    return None, [f"无法替换 {op.item_id}：不在当前搭配中"]
                replacement = op.replacement_item_id or ""
                if not replacement:
                    return None, ["replace 需要 replacement_item_id"]
                snapshot = self._snapshot_for(replacement)
                if snapshot is None:
                    return None, [f"无法替换为 {replacement}：衣橱中不存在该单品"]
                resolved, issue = self._resolve_placement(snapshot, op.placement)
                if issue is not None:
                    return None, [f"替换单品 {replacement}：{issue}"]
                assert resolved is not None
                layers[replacement] = resolved.layer
                item_ids = [
                    replacement if item_id == op.item_id else item_id for item_id in item_ids
                ]
                items = [item for item in items if item.item_id != op.item_id]
                items.append(snapshot)
        item_ids = list(dict.fromkeys(item_ids))

        check = check_structure(
            [
                PlacedItem(
                    item_id=item.item_id,
                    structure=item.structure,
                    assigned_layer=layers.get(item.item_id),
                )
                for item in items
            ]
        )
        if not check.valid:
            return None, check.issues
        next_draft = Draft(
            outfit=OutfitSnapshot(
                outfit_id=draft.outfit.outfit_id,
                item_ids=item_ids,
                items=items,
                score=draft.outfit.score,
                reasoning=plan.reasoning or draft.outfit.reasoning,
            ),
            layers=layers,
        )
        return next_draft, []

    def check_environment(self, draft: Draft) -> CheckEnvironmentResult:
        """Pure physical legality of the draft's complete resulting state."""
        check = check_structure(self._placed(draft))
        issues = list(check.issues)
        draft_item_ids = list(draft.outfit.item_ids)
        wardrobe_item_ids = set(self._wardrobe_by_id)
        outside_wardrobe = sorted(set(draft_item_ids) - wardrobe_item_ids)
        if outside_wardrobe:
            issues.append("以下单品不属于当前用户衣橱：" + "、".join(outside_wardrobe))
        snapshot_item_ids = {item.item_id for item in draft.outfit.items}
        missing_snapshots = sorted(set(draft_item_ids) - snapshot_item_ids)
        if missing_snapshots:
            issues.append("以下单品缺少可校验快照：" + "、".join(missing_snapshots))
        if check.unknown_item_ids:
            issues.append(f"以下单品物理结构未知：{'、'.join(check.unknown_item_ids)}")
        return CheckEnvironmentResult(valid=check.valid and not issues, issues=issues)
