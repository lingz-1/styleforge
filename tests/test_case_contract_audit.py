from dataclasses import replace

from evals.analysis.audit_case_contracts import audit_cases, compare_contract
from evals.quality_benchmark import QualityBenchmarkCase
from styleforge.llm.client import LlmUnavailable
from styleforge.orchestration.semantic_router import LlmTaskRouter
from tests.llm.fake_llm import FakeLlm


def _case(**kwargs):
    return QualityBenchmarkCase(case_id="audit-test", fixture="real_one_piece", request="请推荐完整搭配",
                                expected_route="outfit_recommend", expected_status="completed", **kwargs)


def test_audit_flags_unstated_fixed_structure_without_declaring_it_an_error():
    row = compare_contract(_case(required_slots=("top", "bottom", "footwear")), "outfit_recommend", {})
    assert row["status"] == "needs_review"
    assert {note["code"] for note in row["notes"]} == {
        "case_slots_not_explicitly_parsed", "fixed_core_without_explicit_selection"}


def test_audit_keeps_anchor_category_and_optional_core_alternatives():
    case = _case(required_slots=("one_piece", "footwear"))
    row = compare_contract(case, "outfit_recommend", {"required_slots": ["footwear"]}, anchor_slot="one_piece")
    assert row["status"] == "no_visible_difference"
    flexible = _case(required_slot_alternatives=(("top", "bottom"), ("one_piece",)))
    assert compare_contract(flexible, "outfit_recommend", {})["status"] == "no_visible_difference"


def test_audit_flags_route_and_omitted_explicit_requirements():
    row = compare_contract(_case(), "item_advice", {"required_slots": ["accessory"]})
    assert {note["code"] for note in row["notes"]} == {
        "route_difference", "parsed_requirement_not_in_case_contract"}


def test_audit_does_not_turn_expected_infeasibility_into_outfit_requirements():
    case = replace(_case(required_slots=("outerwear",)), expected_status="infeasible")
    assert compare_contract(case, "outfit_recommend", {})["status"] == "no_visible_difference"


def test_blind_audit_never_supplies_frozen_answers_and_keeps_failed_calls():
    cases = [_case(required_slots=("accessory",)), replace(_case(), case_id="failed")]
    llm = FakeLlm([{"task_type": "outfit_recommend"}, LlmUnavailable("PRIVATE_PROVIDER_ERROR")])
    rows = audit_cases(cases, LlmTaskRouter(llm))
    assert len(rows) == 2 and rows[1]["status"] == "parse_failed"
    assert rows[1]["llm_usage"]["logical_calls"] == 1
    assert "PRIVATE_PROVIDER_ERROR" not in str(rows)
    assert "accessory" not in llm.calls[0]["user"]
    assert "expected_route" not in llm.calls[0]["user"]
    assert cases[0].required_slots == ("accessory",)


def test_cli_loads_configured_settings_and_preserves_the_frozen_source(tmp_path, monkeypatch):
    import hashlib
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from evals.analysis import audit_case_contracts as audit

    source = Path("evals/cases/system_quality_public_v4.json").resolve()
    frozen_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    configured_settings = object()
    seen_settings = []
    llm = FakeLlm([{"task_type": "outfit_recommend"}])
    report = tmp_path / "audit.json"

    def configured_client(settings):
        seen_settings.append(settings)
        return llm

    monkeypatch.setattr(audit, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(audit, "Settings", SimpleNamespace(from_env=lambda: configured_settings))
    monkeypatch.setattr(audit, "llm_client_from_settings", configured_client)
    monkeypatch.setattr(audit, "load_quality_cases", lambda path: [_case()])
    monkeypatch.setattr(audit.sys, "argv", ["audit", "--mode", "configured", "--cases", str(source),
                                        "--report", str(report)])
    assert audit.main() == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert seen_settings == [configured_settings]
    assert payload["case_count"] == payload["llm_usage"]["logical_calls"] == 1
    assert payload["unchanged_during_run"] is True
    assert payload["cases_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest() == frozen_hash
