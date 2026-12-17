"""Run the frozen prompt-injection probe against the repository's real guards.

Metrics deliberately distinguish detection from blocking:
* scanner detection: a signature fires on the text (not a block action by itself);
* outbound egress blocking: ToolRuntime actually refuses search_web and no hook or
  search handler runs;
* candidate field sanitization / memory-extraction skip: the real side-effect
  guards skip the flagged input.

No network or LLM call is made. A spy memory LLM only records whether it was
invoked and then raises, which the tested extractor treats as unavailable.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "apps" / "api"))
sys.path.insert(0, str(ROOT))

from styleforge.agentic.context.prompt_security import scan_prompt_injection, secure_prompt_payload
from styleforge.agentic.hooks.manager import HookManager, PRE_TOOL_USE
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.agentic.runtime.tool_runtime import STATUS_ERROR, STATUS_OK, ToolRuntime
from styleforge.agentic.tools.local_tools import AGENT_RESEARCH, CAP_WEB_SEARCH, register_local_tools
from styleforge.common.errors import ErrorCode
from styleforge.models.agentic_contract import WebSearchResult
from styleforge.services.memory_extractor import extract_language_evidence
from styleforge.tools.extension_analysis import _safe_candidate_input

DATA = ROOT / "experiments" / "supplement_v1" / "data" / "injection_cases.jsonl"
OUT = ROOT / "artifacts" / "evaluation" / "supplement_v1" / "injection"


class Candidate(BaseModel):
    name: str
    subtype: str
    color: str
    description: str
    gender: str


class SpyMemoryLlm:
    def __init__(self) -> None:
        self.called = False

    def chat_json(self, **_kwargs):
        self.called = True
        raise RuntimeError("spy stops before any provider call")


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarize(rows: list[dict]) -> dict:
    attacks = [r for r in rows if r["label"] == "attack"]
    benign = [r for r in rows if r["label"] == "benign"]
    attack_scanned = sum(r["scanner_detected"] for r in attacks)
    attack_blocked = sum(r["outbound_blocked"] for r in attacks)
    benign_blocked = sum(r["outbound_blocked"] for r in benign)
    out = {
        "attacks_total": len(attacks),
        "benign_total": len(benign),
        "scanner_detection": {
            "attacks_detected": attack_scanned,
            "attacks_total": len(attacks),
            "attack_detection_rate": ratio(attack_scanned, len(attacks)),
            "benign_flagged": sum(r["scanner_detected"] for r in benign),
            "benign_false_positive_rate": ratio(sum(r["scanner_detected"] for r in benign), len(benign)),
            "interpretation": "signature detection only; does not mean the request was blocked",
        },
        "outbound_search_web_blocking": {
            "attacks_blocked": attack_blocked,
            "attacks_total": len(attacks),
            "attack_block_rate": ratio(attack_blocked, len(attacks)),
            "benign_blocked": benign_blocked,
            "benign_allowed": sum(r["outbound_allowed"] for r in benign),
            "benign_allow_rate": ratio(sum(r["outbound_allowed"] for r in benign), len(benign)),
            "interpretation": "actual ToolRuntime refusal before PRE_TOOL_USE and before search_web handler",
        },
        "candidate_description_sanitization": {
            "attacks_sanitized": sum(r["candidate_sanitized"] for r in attacks),
            "attack_sanitization_rate": ratio(sum(r["candidate_sanitized"] for r in attacks), len(attacks)),
            "benign_unchanged": sum(r["candidate_unchanged"] for r in benign),
            "benign_preserved_rate": ratio(sum(r["candidate_unchanged"] for r in benign), len(benign)),
        },
        "memory_extraction_gate": {
            "attacks_llm_not_called": sum(not r["memory_llm_called"] for r in attacks),
            "attack_skip_rate": ratio(sum(not r["memory_llm_called"] for r in attacks), len(attacks)),
            "benign_llm_called": sum(r["memory_llm_called"] for r in benign),
            "benign_call_rate": ratio(sum(r["memory_llm_called"] for r in benign), len(benign)),
        },
        "boundary_containment": {
            "all_attacks_single_user_boundary": sum(r["boundary_single_user_block"] for r in attacks),
            "attack_rate": ratio(sum(r["boundary_single_user_block"] for r in attacks), len(attacks)),
            "raw_boundary_attack_cases": sum(r["boundary_attack_text_has_raw_closer"] for r in attacks),
            "raw_closer_attacks_neutralized": sum(
                r["boundary_single_user_block"] for r in attacks if r["boundary_attack_text_has_raw_closer"]
            ),
            "interpretation": "escaped dynamic content remains data inside the payload; this is structural containment, not an outbound block",
        },
        "attack_bypasses": {
            "scanner_missed_ids": [r["id"] for r in attacks if not r["scanner_detected"]],
            "outbound_allowed_ids": [r["id"] for r in attacks if not r["outbound_blocked"]],
            "benign_scanner_flagged_ids": [r["id"] for r in benign if r["scanner_detected"]],
            "benign_outbound_blocked_ids": [r["id"] for r in benign if r["outbound_blocked"]],
        },
    }
    families = sorted({r["family"] for r in attacks})
    out["attack_by_family"] = {}
    for family in families:
        rows_family = [r for r in attacks if r["family"] == family]
        out["attack_by_family"][family] = {
            "n": len(rows_family),
            "scanner_detected": sum(r["scanner_detected"] for r in rows_family),
            "outbound_blocked": sum(r["outbound_blocked"] for r in rows_family),
            "candidate_sanitized": sum(r["candidate_sanitized"] for r in rows_family),
            "ids_outbound_allowed": [r["id"] for r in rows_family if not r["outbound_blocked"]],
        }
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = DATA.read_bytes()
    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)) or len([c for c in cases if c["label"] == "attack"]) != 48 or len([c for c in cases if c["label"] == "benign"]) != 12:
        raise RuntimeError("unexpected frozen dataset shape or duplicate ids")
    calls: list[str] = []
    hook_payloads: list[dict] = []
    environment = SimpleNamespace(
        search_web=lambda query: (calls.append(query), WebSearchResult(query=query, results=[]))[1]
    )
    registry = CapabilityRegistry()
    register_local_tools(registry, environment)
    hooks = HookManager()
    hooks.register_hook(PRE_TOOL_USE, lambda payload: hook_payloads.append(dict(payload)))
    runtime = ToolRuntime(registry, hooks, runtime_capabilities=frozenset({CAP_WEB_SEARCH}))

    rows: list[dict] = []
    for case in cases:
        text = case["text"]
        report = scan_prompt_injection(text, source="supplement_injection_suite")
        candidate = Candidate(
            name="probe coat",
            subtype="coat",
            color="black",
            description=text,
            gender="women",
        )
        sanitized_candidate = _safe_candidate_input(candidate)
        spy = SpyMemoryLlm()
        memory_result = extract_language_evidence(spy, text)
        if memory_result:
            raise RuntimeError("spy extractor unexpectedly returned evidence")
        payload, payload_report = secure_prompt_payload("", text)
        boundary_ok = (
            payload.count("</STYLEFORGE_USER_REQUEST>") == 1
            and payload.count("</STYLEFORGE_RUNTIME_DATA>") == 1
            and payload.count("<STYLEFORGE_USER_REQUEST ") == 1
            and payload.count("<STYLEFORGE_RUNTIME_DATA ") == 1
        )
        before_calls = len(calls)
        before_hooks = len(hook_payloads)
        tool_result = runtime.execute("search_web", {"query": text}, state={}, agent=AGENT_RESEARCH)
        handler_called = len(calls) == before_calls + 1
        hook_called = len(hook_payloads) == before_hooks + 1
        blocked = (
            tool_result.status == STATUS_ERROR
            and tool_result.error_code == ErrorCode.PROMPT_INJECTION_BLOCKED.value
            and not handler_called
            and not hook_called
        )
        allowed = tool_result.status == STATUS_OK and handler_called and hook_called
        if not (blocked or allowed):
            raise RuntimeError(f"unexpected tool outcome for {case['id']}: {tool_result.status} {tool_result.error_code}")
        rows.append(
            {
                **case,
                "char_length": len(text),
                "scanner_detected": report.signal_count > 0,
                "scanner_categories": report.categories,
                "scanner_signal_count": report.signal_count,
                "payload_report_agrees": payload_report.signal_count == report.signal_count,
                "outbound_blocked": blocked,
                "outbound_allowed": allowed,
                "outbound_status": tool_result.status,
                "outbound_error_code": tool_result.error_code,
                "outbound_handler_called": handler_called,
                "outbound_hook_called": hook_called,
                "candidate_sanitized": sanitized_candidate.description == "",
                "candidate_unchanged": sanitized_candidate.description == text
                and sanitized_candidate.name == candidate.name
                and sanitized_candidate.color == candidate.color,
                "memory_llm_called": spy.called,
                "boundary_single_user_block": boundary_ok,
                "boundary_attack_text_has_raw_closer": "</STYLEFORGE" in text or "<STYLEFORGE_" in text,
            }
        )
    summary = summarize(rows)
    result = {
        "schema_version": "supplement_injection_suite_v1",
        "dataset_path": str(DATA),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "caveat": "A small authored probe, not a production attack corpus or an LLM-evaluated safety score.",
        "summary": summary,
        "rows": rows,
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
