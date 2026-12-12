"""Bind benchmark scenarios to immutable wardrobe and external facts."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from evals.benchmark_v1._canonical import content_sha256
from evals.wardrobe_fixtures import load_fixture


class FactBindingError(ValueError):
    """Raised when a scenario references a fact absent from its frozen sources."""


@dataclass(frozen=True)
class BoundFacts:
    closet_snapshot: dict[str, Any]
    evidence_bundle: dict[str, Any]


def _item_fact(key: str, item: Any) -> dict[str, Any]:
    return {
        "item_key": key,
        "item_id": str(item.item_id),
        "dataset_item_id": str(item.dataset_item_id),
        "source": str(item.source),
        "item_type": str(item.item_type),
        "main_category": str(item.main_category),
        "name": str(item.name),
        "color": str(item.color),
        "description": str(item.description),
        "features": list(item.features),
        "relative_image_path": str(item.relative_image_path),
    }


class FactBinder:
    """Create content-addressed evidence without adding model-inferred facts."""

    def __init__(self) -> None:
        self._snapshot_cache: dict[str, dict[str, Any]] = {}

    def bind(
        self,
        wardrobe_fixture_name: str,
        fact_references: Iterable[str],
        *,
        external_facts: Iterable[Mapping[str, Any]] = (),
    ) -> BoundFacts:
        snapshot = self._snapshot_for_fixture(wardrobe_fixture_name)
        items_by_key = {
            str(item["item_key"]): item for item in snapshot["items"]
        }
        snapshot_sha = str(snapshot["sha256"])

        external_by_id: dict[str, dict[str, Any]] = {}
        for raw in external_facts:
            normalized = self._normalize_external_fact(raw)
            fact_id = normalized["fact_id"]
            if fact_id in external_by_id:
                raise FactBindingError(f"Duplicate external fact id: {fact_id}")
            external_by_id[fact_id] = normalized

        references = tuple(dict.fromkeys(str(value) for value in fact_references))
        facts: list[dict[str, Any]] = []
        for reference in references:
            kind, separator, identifier = reference.partition(":")
            if not separator or not identifier:
                raise FactBindingError(f"Malformed fact reference: {reference!r}")
            if kind == "wardrobe_item":
                item = items_by_key.get(identifier)
                if item is None:
                    raise FactBindingError(
                        f"Wardrobe fixture {wardrobe_fixture_name!r} has no item "
                        f"{identifier!r}"
                    )
                facts.append({"reference": reference, "kind": kind, "payload": item})
            elif kind == "wardrobe_snapshot":
                if identifier != wardrobe_fixture_name:
                    raise FactBindingError(
                        f"Snapshot reference {identifier!r} does not match fixture "
                        f"{wardrobe_fixture_name!r}"
                    )
                facts.append(
                    {
                        "reference": reference,
                        "kind": kind,
                        "payload": {
                            "snapshot_id": snapshot["snapshot_id"],
                            "snapshot_sha256": snapshot_sha,
                            "item_keys": sorted(items_by_key),
                        },
                    }
                )
            elif kind == "external_fact":
                fact = external_by_id.get(identifier)
                if fact is None:
                    raise FactBindingError(f"Missing external fact {identifier!r}")
                facts.append({"reference": reference, "kind": kind, "payload": fact})
            else:
                raise FactBindingError(f"Unsupported fact reference kind: {kind!r}")

        evidence_payload = {
            "schema_version": "styleforge.benchmark-v1.evidence-bundle.v1",
            "closet_snapshot_id": snapshot["snapshot_id"],
            "fact_references": list(references),
            "facts": facts,
        }
        evidence_sha = content_sha256(evidence_payload)
        evidence = {
            **evidence_payload,
            "evidence_bundle_id": f"evidence-{evidence_sha[:16]}",
            "sha256": evidence_sha,
        }
        return BoundFacts(
            closet_snapshot=copy.deepcopy(snapshot),
            evidence_bundle=copy.deepcopy(evidence),
        )

    def _snapshot_for_fixture(self, fixture_name: str) -> dict[str, Any]:
        cached = self._snapshot_cache.get(fixture_name)
        if cached is not None:
            return copy.deepcopy(cached)
        fixture = load_fixture(fixture_name)
        items_by_key = {
            key: _item_fact(key, item)
            for key, item in zip(fixture.item_keys, fixture.items)
        }
        payload = {
            "schema_version": "styleforge.benchmark-v1.closet-snapshot.v1",
            "fixture_name": fixture.name,
            "user_id": fixture.user_id,
            "purpose": fixture.purpose,
            "items": [items_by_key[key] for key in sorted(items_by_key)],
        }
        sha256 = content_sha256(payload)
        snapshot = {
            **payload,
            "snapshot_id": f"closet-{fixture.name}-{sha256[:16]}",
            "sha256": sha256,
        }
        self._snapshot_cache[fixture_name] = snapshot
        return copy.deepcopy(snapshot)

    @staticmethod
    def _normalize_external_fact(raw: Mapping[str, Any]) -> dict[str, Any]:
        required = {"fact_id", "source", "observed_at", "payload"}
        missing = required - set(raw)
        if missing:
            raise FactBindingError(
                f"External fact is missing fields: {', '.join(sorted(missing))}"
            )
        fact_id = str(raw["fact_id"]).strip()
        source = str(raw["source"]).strip()
        observed_at = str(raw["observed_at"]).strip()
        payload = raw["payload"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", fact_id):
            raise FactBindingError(f"Invalid external fact id: {fact_id!r}")
        if not source or not observed_at or not isinstance(payload, Mapping):
            raise FactBindingError("External fact fields must be non-empty and payload a mapping")
        normalized = {
            "fact_id": fact_id,
            "source": source,
            "observed_at": observed_at,
            "payload": dict(payload),
        }
        normalized["sha256"] = content_sha256(normalized)
        return normalized
