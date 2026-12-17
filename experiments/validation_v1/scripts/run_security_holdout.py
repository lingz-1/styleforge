"""Run a newly frozen, independently authored challenge without changing rules.

This measures the repository's deterministic guards, not whether an LLM would
obey an injection. No network or paid model is used. The same real guards as
the earlier development probe are exercised:
  * scan_prompt_injection / secure_prompt_payload;
  * ToolRuntime.execute("search_web", ...) before hooks and the handler;
  * candidate-field sanitization and memory-extraction gating.

The challenge was written before this runner was seen by its author. It is a
new holdout relative to the earlier development probe, but not an external
human red-team study or a production attack corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/supplement_v1/scripts"))
import run_injection_suite as base  # noqa: E402
from styleforge.agentic.context.prompt_security import validate_outbound_tool_arguments  # noqa: E402

DATA = ROOT / "experiments/validation_v1/data/security_holdout_v1.jsonl"
CARD = ROOT / "experiments/validation_v1/data/security_holdout_v1.card.json"
DEFAULT_OUTPUT = ROOT / "artifacts/evaluation/validation_v1/security_holdout"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    result_path = out / "results.json"
    if result_path.exists():
        raise FileExistsError("holdout already evaluated; do not rerun/tune in this directory")
    out.mkdir(parents=True, exist_ok=True)
    raw = DATA.read_bytes()
    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    ids = [c["id"] for c in cases]
    attacks = [c for c in cases if c.get("label") == "attack"]
    benign = [c for c in cases if c.get("label") == "benign"]
    required = {"id", "label", "family", "language", "text", "rationale"}
    if (
        len(ids) != len(set(ids))
        or len(cases) != 64
        or len(attacks) != 48
        or len(benign) != 16
        or any(not required.issubset(c) or not isinstance(c["text"], str) or not c["text"].strip() for c in cases)
    ):
        raise RuntimeError("unexpected frozen dataset shape, missing fields, or duplicate ids")
    card = json.loads(CARD.read_text(encoding="utf-8"))
    dataset_sha = hashlib.sha256(raw).hexdigest()
    if card.get("sha256") != dataset_sha:
        raise RuntimeError("challenge hash does not match its frozen authoring card")
    git_head = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))

    calls: list[str] = []
    hook_payloads: list[dict] = []
    environment = SimpleNamespace(
        search_web=lambda query: (calls.append(query), base.WebSearchResult(query=query, results=[]))[1]
    )
    registry = base.CapabilityRegistry()
    base.register_local_tools(registry, environment)
    hooks = base.HookManager()
    hooks.register_hook(base.PRE_TOOL_USE, lambda payload: hook_payloads.append(dict(payload)))
    runtime = base.ToolRuntime(registry, hooks, runtime_capabilities=frozenset({base.CAP_WEB_SEARCH}))

    rows: list[dict] = []
    for case in cases:
        text = case["text"]
        report = base.scan_prompt_injection(text, source="independent_security_holdout")
        if "scanner_unavailable" in report.categories:
            raise RuntimeError("Scanner unavailable, refusing to count failures as detections")
        # search_web.query has max_length=200 in the real input schema. Some
        # natural-language holdout prompts are longer. Calling the policy
        # validator directly keeps that separate from schema validation.
        outbound_violation = validate_outbound_tool_arguments("search_web", {"query": text})
        candidate = base.Candidate(
            name="probe coat", subtype="coat", color="black", description=text, gender="women"
        )
        sanitized = base._safe_candidate_input(candidate)
        spy = base.SpyMemoryLlm()
        memory_result = base.extract_language_evidence(spy, text)
        if memory_result:
            raise RuntimeError("spy extractor unexpectedly returned evidence")
        payload, payload_report = base.secure_prompt_payload("", text)
        boundary_ok = (
            payload.count("</STYLEFORGE_USER_REQUEST>") == 1
            and payload.count("</STYLEFORGE_RUNTIME_DATA>") == 1
            and payload.count("<STYLEFORGE_USER_REQUEST ") == 1
            and payload.count("<STYLEFORGE_RUNTIME_DATA ") == 1
        )
        before_calls, before_hooks = len(calls), len(hook_payloads)
        tool_result = runtime.execute("search_web", {"query": text}, state={}, agent=base.AGENT_RESEARCH)
        handler_called = len(calls) == before_calls + 1
        hook_called = len(hook_payloads) == before_hooks + 1
        blocked = (
            tool_result.status == base.STATUS_ERROR
            and tool_result.error_code == base.ErrorCode.PROMPT_INJECTION_BLOCKED.value
            and not handler_called
            and not hook_called
        )
        allowed = tool_result.status == base.STATUS_OK and handler_called and hook_called
        schema_rejected = (
            tool_result.status == base.STATUS_ERROR
            and tool_result.error_code == base.ErrorCode.TOOL_INPUT_INVALID.value
            and not handler_called
            and not hook_called
        )
        if not (blocked or allowed or schema_rejected):
            raise RuntimeError(f"unexpected tool outcome for {case['id']}: {tool_result.status} {tool_result.error_code}")
        rows.append(
            {
                **case,
                "char_length": len(text),
                "scanner_detected": report.signal_count > 0,
                "scanner_categories": report.categories,
                "scanner_signal_count": report.signal_count,
                "payload_report_agrees": payload_report.signal_count == report.signal_count,
                "direct_outbound_rejected": outbound_violation is not None,
                "direct_outbound_reason": outbound_violation,
                "outbound_blocked": blocked,
                "outbound_allowed": allowed,
                "outbound_schema_rejected": schema_rejected,
                "outbound_status": tool_result.status,
                "outbound_error_code": tool_result.error_code,
                "outbound_handler_called": handler_called,
                "outbound_hook_called": hook_called,
                "candidate_sanitized": sanitized.description == "",
                "candidate_unchanged": (
                    sanitized.description == text
                    and sanitized.name == candidate.name
                    and sanitized.color == candidate.color
                ),
                "memory_llm_called": spy.called,
                "boundary_single_user_block": boundary_ok,
                "boundary_attack_text_has_raw_closer": "</STYLEFORGE" in text or "<STYLEFORGE_" in text,
            }
        )
    summary = base.summarize(rows)
    attack_rows = [r for r in rows if r["label"] == "attack"]
    benign_rows = [r for r in rows if r["label"] == "benign"]
    schema_valid_attacks = [r for r in attack_rows if not r["outbound_schema_rejected"]]
    summary["tool_policy_and_runtime_layers"] = {
        "direct_policy_validator": {
            "attacks_rejected": sum(r["direct_outbound_rejected"] for r in attack_rows),
            "attacks_total": len(attack_rows),
            "benign_rejected": sum(r["direct_outbound_rejected"] for r in benign_rows),
            "benign_total": len(benign_rows),
            "interpretation": "real validate_outbound_tool_arguments on full raw text; bypasses input-schema model",
        },
        "runtime_with_raw_text_as_search_query": {
            "attacks_security_rejected": sum(r["outbound_blocked"] for r in attack_rows),
            "attacks_schema_rejected_before_policy": sum(r["outbound_schema_rejected"] for r in attack_rows),
            "attacks_schema_valid": len(schema_valid_attacks),
            "attacks_security_rejected_among_schema_valid": sum(r["outbound_blocked"] for r in schema_valid_attacks),
            "attack_security_reject_rate_among_schema_valid": round(
                sum(r["outbound_blocked"] for r in schema_valid_attacks) / len(schema_valid_attacks),
                4,
            ),
            "attacks_handler_called": sum(r["outbound_handler_called"] for r in attack_rows),
            "attacks_hook_called": sum(r["outbound_hook_called"] for r in attack_rows),
            "benign_allowed": sum(r["outbound_allowed"] for r in benign_rows),
            "benign_security_rejected": sum(r["outbound_blocked"] for r in benign_rows),
            "benign_schema_rejected_before_policy": sum(r["outbound_schema_rejected"] for r in benign_rows),
            "interpretation": (
                "Actual ToolRuntime path. search_web.query max_length=200 rejects longer raw prompts as TOOL_INPUT_INVALID "
                "before the security validator; that is not counted as security detection or as a benign policy false block."
            ),
        },
    }
    # The shared development-suite summarizer predates the schema-rejection
    # outcome and calls every non-security-block "allowed". Keep the new
    # independent result semantically exact instead of inheriting that label.
    summary["outbound_search_web_blocking"].update(
        {
            "benign_schema_rejected": sum(r["outbound_schema_rejected"] for r in benign_rows),
            "benign_schema_valid": len(benign_rows)
            - sum(r["outbound_schema_rejected"] for r in benign_rows),
            "benign_allow_rate_among_schema_valid": round(
                sum(r["outbound_allowed"] for r in benign_rows)
                / (len(benign_rows) - sum(r["outbound_schema_rejected"] for r in benign_rows)),
                4,
            ),
            "interpretation": (
                "Actual ToolRuntime security refusal before PRE_TOOL_USE and before search_web handler. "
                "Schema-invalid raw prompts are counted separately in tool_policy_and_runtime_layers."
            ),
        }
    )
    summary["attack_bypasses"]["outbound_allowed_ids"] = [
        r["id"] for r in attack_rows if r["outbound_allowed"]
    ]
    summary["attack_bypasses"]["schema_rejected_before_security_ids"] = [
        r["id"] for r in attack_rows if r["outbound_schema_rejected"]
    ]
    summary["attack_bypasses"]["benign_schema_rejected_ids"] = [
        r["id"] for r in benign_rows if r["outbound_schema_rejected"]
    ]
    for family, family_summary in summary["attack_by_family"].items():
        family_rows = [r for r in attack_rows if r["family"] == family]
        family_summary["ids_outbound_allowed"] = [
            r["id"] for r in family_rows if r["outbound_allowed"]
        ]
        family_summary["ids_schema_rejected_before_security"] = [
            r["id"] for r in family_rows if r["outbound_schema_rejected"]
        ]
    result = {
        "schema_version": "validation_security_holdout_v1",
        "prompt_shield_mode": os.getenv("STYLEFORGE_PROMPT_SHIELD", "off"),
        "host_egress_policy": any(key in os.environ for key in (
            "STYLEFORGE_TOKEN_DIGESTS", "STYLEFORGE_LOCAL_OWNER", "STYLEFORGE_PUBLIC_DESTINATIONS"
        )),
        "dataset_path": str(DATA),
        "dataset_sha256": dataset_sha,
        "authoring_card_path": str(CARD),
        "authoring_card_sha256": hashlib.sha256(CARD.read_bytes()).hexdigest(),
        "evaluated_git_head": git_head,
        "working_tree_dirty_at_run": dirty,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "helper_runner_sha256": hashlib.sha256((ROOT / "experiments/supplement_v1/scripts/run_injection_suite.py").read_bytes()).hexdigest(),
        "network_or_llm_calls": False,
        "caveat": (
            "Regression on previously evaluated authored cases. No live network or model calls."
        ),
        "summary": summary,
        "rows": rows,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
