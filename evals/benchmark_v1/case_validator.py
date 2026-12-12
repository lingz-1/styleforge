"""Schema and semantic validation for Benchmark v1.0 cases."""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from jsonschema import Draft202012Validator, FormatChecker

from evals.benchmark_v1._canonical import content_sha256
from evals.benchmark_v1.fact_binder import FactBinder
from evals.benchmark_v1.scenario_builder import BuiltScenario, THREE_OUTFIT_METRICS


SPECS = Path(__file__).with_name("specs")
ROOT = Path(__file__).resolve().parents[2]


class CaseValidationError(ValueError):
    """Raised when a case is not executable under the frozen protocol."""

    def __init__(self, issues: Iterable[str]) -> None:
        self.issues = tuple(issues)
        super().__init__("; ".join(self.issues))


class CaseValidator:
    def __init__(self) -> None:
        case_schema = self._load("case_schema.json")
        oracle_schema = self._load("oracle_schema.json")
        merged_schema = copy.deepcopy(case_schema)
        merged_schema["properties"]["oracle"] = oracle_schema
        self.schema_validator = Draft202012Validator(
            merged_schema,
            format_checker=FormatChecker(),
        )
        self.taxonomy = self._load("task_taxonomy.json")
        self.interactions = self._load("interaction_matrix.json")
        self.splits = self._load("split_protocol.json")
        self.simulator_protocol = self._load("user_simulator_protocol.json")
        self.fact_binder = FactBinder()
        knowledge_entries = json.loads(
            (ROOT / "knowledge" / "index.json").read_text(encoding="utf-8")
        )
        self.style_knowledge_ids = {
            str(entry.get("id"))
            for entry in knowledge_entries
            if entry.get("kind") == "style"
        }

    @staticmethod
    def _load(name: str) -> dict[str, Any]:
        return json.loads((SPECS / name).read_text(encoding="utf-8"))

    def validate(self, built: BuiltScenario) -> None:
        issues: list[str] = []
        case = built.case
        for error in sorted(
            self.schema_validator.iter_errors(case),
            key=lambda item: tuple(str(part) for part in item.absolute_path),
        ):
            path = ".".join(str(part) for part in error.absolute_path) or "<root>"
            issues.append(f"schema:{path}: {error.message}")
        issues.extend(self._artifact_issues(built))
        issues.extend(self._execution_input_issues(built))
        issues.extend(self._metric_issues(case))
        issues.extend(self._style_grounding_issues(case))
        issues.extend(self._interaction_issues(case, built.state_fixture))
        if issues:
            raise CaseValidationError(issues)

    def validate_many(self, scenarios: Iterable[BuiltScenario]) -> None:
        built_cases = list(scenarios)
        issues: list[str] = []
        seen_case_ids: set[str] = set()
        family_splits: dict[str, set[str]] = defaultdict(set)
        contrast_splits: dict[str, set[str]] = defaultdict(set)
        for built in built_cases:
            try:
                self.validate(built)
            except CaseValidationError as exc:
                issues.extend(
                    f"{built.case.get('case_id', '<unknown>')}:{issue}"
                    for issue in exc.issues
                )
            case_id = str(built.case.get("case_id") or "")
            if case_id in seen_case_ids:
                issues.append(f"duplicate case_id: {case_id}")
            seen_case_ids.add(case_id)
            family_splits[str(built.case.get("scenario_family_id") or "")].add(
                str(built.case.get("split") or "")
            )
            contrast_id = built.case.get("contrast_pair_id")
            if contrast_id:
                contrast_splits[str(contrast_id)].add(str(built.case.get("split") or ""))
        for family_id, splits in sorted(family_splits.items()):
            if len(splits) > 1:
                issues.append(
                    f"scenario family {family_id!r} leaks across splits: {sorted(splits)}"
                )
        for contrast_id, splits in sorted(contrast_splits.items()):
            if len(splits) > 1:
                issues.append(
                    f"contrast pair {contrast_id!r} leaks across splits: {sorted(splits)}"
                )
        if issues:
            raise CaseValidationError(issues)

    def validate_distribution(
        self,
        scenarios: Iterable[BuiltScenario],
        *,
        task_counts: Mapping[str, int],
        interaction_counts: Mapping[str, int],
        complexity_counts: Mapping[str, int],
        split_counts: Mapping[str, int],
    ) -> None:
        built_cases = list(scenarios)
        self.validate_many(built_cases)
        expected_total = sum(task_counts.values())
        dimensions = {
            "task": (
                Counter(str(item.case["task_type"]) for item in built_cases),
                task_counts,
            ),
            "interaction": (
                Counter(str(item.case["interaction_type"]) for item in built_cases),
                interaction_counts,
            ),
            "complexity": (
                Counter(str(item.case["complexity"]) for item in built_cases),
                complexity_counts,
            ),
            "split": (
                Counter(str(item.case["split"]) for item in built_cases),
                split_counts,
            ),
        }
        issues: list[str] = []
        if len(built_cases) != expected_total:
            issues.append(
                f"dataset contains {len(built_cases)} cases; expected {expected_total}"
            )
        for label, (actual, expected) in dimensions.items():
            if dict(actual) != dict(expected):
                issues.append(
                    f"{label} distribution differs: actual={dict(actual)}, "
                    f"expected={dict(expected)}"
                )
        if issues:
            raise CaseValidationError(issues)

    def validate_formal_dataset(
        self,
        scenarios: Iterable[BuiltScenario],
        *,
        require_human_approved: bool = True,
    ) -> None:
        built_cases = list(scenarios)
        split_defs = self.splits["splits"]
        self.validate_distribution(
            built_cases,
            task_counts={
                name: int(value["case_count"])
                for name, value in self.taxonomy["tasks"].items()
            },
            interaction_counts=self.interactions["interaction_types"],
            complexity_counts=self.taxonomy["complexity_distribution"],
            split_counts={
                name: int(value["case_count"])
                for name, value in split_defs.items()
            },
        )
        issues: list[str] = []
        actual_matrix: dict[str, Counter[str]] = defaultdict(Counter)
        actual_split_tasks: dict[str, Counter[str]] = defaultdict(Counter)
        for built in built_cases:
            case = built.case
            if case.get("dataset_stage") != "formal":
                issues.append(f"{case['case_id']}: formal freeze requires dataset_stage=formal")
            actual_matrix[str(case["task_type"])][str(case["interaction_type"])] += 1
            actual_split_tasks[str(case["split"])][str(case["task_type"])] += 1
            if require_human_approved and case.get("review_status") != "human_approved":
                issues.append(f"{case['case_id']}: formal freeze requires human_approved")
        for task_type, expected in self.interactions["task_matrix"].items():
            if dict(actual_matrix[task_type]) != expected:
                issues.append(f"formal interaction matrix differs for {task_type}")
        for split_name, split in split_defs.items():
            if dict(actual_split_tasks[split_name]) != split["task_counts"]:
                issues.append(f"formal split task allocation differs for {split_name}")
        if issues:
            raise CaseValidationError(issues)

    def _artifact_issues(self, built: BuiltScenario) -> list[str]:
        issues: list[str] = []
        case = built.case
        environment = case.get("environment") or {}
        snapshot = built.closet_snapshot
        evidence = built.evidence_bundle
        state = built.state_fixture

        snapshot_payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {"snapshot_id", "sha256"}
        }
        snapshot_sha = content_sha256(snapshot_payload)
        if snapshot.get("sha256") != snapshot_sha:
            issues.append("closet snapshot content hash mismatch")
        if environment.get("closet_snapshot_sha256") != snapshot_sha:
            issues.append("case closet snapshot hash does not match artifact")
        if environment.get("closet_snapshot_id") != snapshot.get("snapshot_id"):
            issues.append("case closet snapshot id does not match artifact")

        evidence_payload = {
            key: value
            for key, value in evidence.items()
            if key not in {"evidence_bundle_id", "sha256"}
        }
        evidence_sha = content_sha256(evidence_payload)
        if evidence.get("sha256") != evidence_sha:
            issues.append("evidence bundle content hash mismatch")
        if environment.get("evidence_bundle_sha256") != evidence_sha:
            issues.append("case evidence bundle hash does not match artifact")
        if environment.get("evidence_bundle_id") != evidence.get("evidence_bundle_id"):
            issues.append("case evidence bundle id does not match artifact")
        if evidence.get("closet_snapshot_id") != snapshot.get("snapshot_id"):
            issues.append("evidence bundle is bound to a different closet snapshot")

        state_payload = {
            "fixture_id": state.get("fixture_id"),
            "semantic_checkpoint": state.get("semantic_checkpoint"),
            "state": state.get("state"),
        }
        state_sha = content_sha256(state_payload)
        if state.get("sha256") != state_sha:
            issues.append("state fixture content hash mismatch")
        if environment.get("initial_state_fixture_sha256") != state_sha:
            issues.append("case state fixture hash does not match artifact")
        if environment.get("initial_state_fixture_id") != state.get("fixture_id"):
            issues.append("case state fixture id does not match artifact")

        declared_refs = set((case.get("scenario") or {}).get("fact_references") or ())
        evidence_refs = set(evidence.get("fact_references") or ())
        actual_refs = {
            str(fact.get("reference")) for fact in evidence.get("facts") or ()
        }
        if declared_refs != evidence_refs or evidence_refs != actual_refs:
            issues.append("scenario fact references do not exactly match bound evidence")
        snapshot_keys = {
            str(item.get("item_key")) for item in snapshot.get("items") or ()
        }
        snapshot_items = {
            str(item.get("item_key")): item for item in snapshot.get("items") or ()
        }
        for fact in evidence.get("facts") or ():
            if fact.get("kind") != "wardrobe_item":
                continue
            item_key = str((fact.get("payload") or {}).get("item_key") or "")
            if item_key not in snapshot_keys:
                issues.append(f"evidence invents wardrobe item {item_key!r}")
            elif fact.get("payload") != snapshot_items[item_key]:
                issues.append(f"evidence changes frozen wardrobe facts for {item_key!r}")
        fixture_name = str(snapshot.get("fixture_name") or "")
        try:
            source_snapshot = self.fact_binder.bind(fixture_name, ()).closet_snapshot
        except (KeyError, ValueError) as exc:
            issues.append(f"cannot resolve source wardrobe fixture {fixture_name!r}: {exc}")
        else:
            if source_snapshot != snapshot:
                issues.append("closet snapshot differs from its source wardrobe fixture")
        return issues

    @staticmethod
    def _execution_input_issues(built: BuiltScenario) -> list[str]:
        case = built.case
        task_type = str(case.get("task_type") or "")
        execution = case.get("execution_input") or {}
        snapshot_keys = {
            str(item.get("item_key"))
            for item in built.closet_snapshot.get("items") or ()
        }
        evidence_refs = set(built.evidence_bundle.get("fact_references") or ())
        current_keys = set(execution.get("current_item_keys") or ())
        issues: list[str] = []
        unknown_current = current_keys - snapshot_keys
        if unknown_current:
            issues.append(f"execution input references unknown current items: {sorted(unknown_current)}")
        anchor = execution.get("anchor_item_key")
        if anchor is not None and anchor not in snapshot_keys:
            issues.append(f"execution input references unknown anchor item: {anchor!r}")
        candidate = execution.get("candidate_fact_reference")
        if candidate is not None and candidate not in evidence_refs:
            issues.append("candidate fact reference is absent from the evidence bundle")
        count = (case.get("output_contract") or {}).get("required_candidate_count")
        expected_max_results = count or 1
        if execution.get("max_results") != expected_max_results:
            issues.append("execution max_results differs from the output contract")
        if task_type == "outfit_modify":
            if not current_keys or not execution.get("target_slot"):
                issues.append("outfit_modify requires current items and a target slot")
        elif current_keys or execution.get("target_slot") or execution.get("current_outfit_id"):
            issues.append("only outfit_modify may declare current outfit mutation inputs")
        if task_type == "item_advice":
            if not anchor:
                issues.append("item_advice requires an anchor item")
        elif anchor is not None:
            issues.append("only item_advice may declare an anchor item")
        if task_type == "wardrobe_compatibility":
            if not candidate:
                issues.append("wardrobe_compatibility requires a candidate fact reference")
        elif candidate is not None:
            issues.append("only wardrobe_compatibility may declare a candidate fact reference")
        return issues

    def _metric_issues(self, case: Mapping[str, Any]) -> list[str]:
        task_type = str(case.get("task_type") or "")
        task = self.taxonomy["tasks"].get(task_type)
        if task is None:
            return []
        output = case.get("output_contract") or {}
        applicable = bool(output.get("three_outfit_metrics_applicable"))
        expected = list(task["quality_metrics"])
        if not applicable:
            expected = [metric for metric in expected if metric not in THREE_OUTFIT_METRICS]
        actual = list((case.get("evaluation") or {}).get("task_quality_metrics") or ())
        issues: list[str] = []
        if actual != expected:
            issues.append(
                f"task quality metrics differ from output contract: expected={expected}, "
                f"actual={actual}"
            )
        count = output.get("required_candidate_count")
        if applicable and count != 3:
            issues.append("three-outfit metrics require required_candidate_count=3")
        if not applicable and set(actual) & THREE_OUTFIT_METRICS:
            issues.append("inapplicable three-outfit metrics are present")
        return issues

    def _style_grounding_issues(self, case: Mapping[str, Any]) -> list[str]:
        task_type = str(case.get("task_type") or "")
        grounding = (case.get("oracle") or {}).get("style_grounding")
        if task_type != "style_advice":
            return [] if grounding is None else ["non-style task contains style grounding oracle"]
        if not isinstance(grounding, Mapping):
            return ["style_advice lacks style grounding oracle"]
        expected = set(grounding.get("expected_knowledge_ids") or ())
        contrast = set(grounding.get("contrast_knowledge_ids") or ())
        issues: list[str] = []
        unknown = (expected | contrast) - self.style_knowledge_ids
        if unknown:
            issues.append(f"style oracle references unknown knowledge IDs: {sorted(unknown)}")
        overlap = expected & contrast
        if overlap:
            issues.append(f"target and contrast style IDs overlap: {sorted(overlap)}")
        required_operations = set(
            (case.get("tool_policy") or {}).get("required_operations") or ()
        )
        if "retrieve_style_knowledge" not in required_operations:
            issues.append("style_advice must require style knowledge retrieval")
        return issues

    def _interaction_issues(
        self, case: Mapping[str, Any], state_fixture: Mapping[str, Any]
    ) -> list[str]:
        interaction_type = str(case.get("interaction_type") or "")
        conversation = case.get("conversation") or {}
        simulator = case.get("user_simulator") or {}
        issues: list[str] = []
        frozen_limit = self.simulator_protocol["turn_limits"].get(interaction_type)
        if frozen_limit is not None and int(simulator.get("max_turns") or 0) > frozen_limit:
            issues.append("user simulator exceeds frozen turn limit")
        checkpoint = conversation.get("interrupt_after_semantic_checkpoint")
        if checkpoint != state_fixture.get("semantic_checkpoint"):
            issues.append("conversation checkpoint differs from state fixture")
        recovery = (case.get("oracle") or {}).get("recovery")
        if interaction_type == "business_resume":
            if not checkpoint or not conversation.get("resume_user_message"):
                issues.append("business_resume lacks checkpoint or resume message")
            if not isinstance(recovery, Mapping):
                issues.append("business_resume lacks executable recovery oracle")
        elif checkpoint is not None or recovery is not None:
            issues.append("non-recovery case contains recovery-only state")
        return issues
