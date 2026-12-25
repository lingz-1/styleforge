"""Evaluate durable preference extraction, persistence and scoped retrieval.

Run from the workspace root. Live mode requires an isolated PostgreSQL test
schema. Replay uses independently scripted proposals and makes no model calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "apps/api")]

from styleforge.agentic.context.memory_context import PreferenceRetriever  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.core import model_api  # noqa: E402
from styleforge.core.config import Settings  # noqa: E402
from styleforge.llm.client import llm_client_from_settings, llm_request_deadline  # noqa: E402
from styleforge.llm.memory_schema import MemoryEvidence, MemoryEvidenceList  # noqa: E402
from styleforge.repositories.database import database_session  # noqa: E402
from styleforge.repositories.preference_model_repository import list_preferences  # noqa: E402
from styleforge.repositories.preference_scope import normalize_scope  # noqa: E402
from styleforge.services.memory_aggregator import apply_evidence  # noqa: E402
from styleforge.services.memory_extractor import (  # noqa: E402
    MEMORY_PROMPT_VERSION, extract_language_evidence,
)

CASES = ROOT / "evals/cases/memory_v25.json"


def load_cases(path=CASES):
    cases = json.loads(path.read_text(encoding="utf-8-sig"))
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected non-empty cases with unique IDs")
    for case in cases:
        for item in case["expected"]:
            MemoryEvidence.model_validate(item)
        for probe in case["probes"]:
            if any(i < 0 or i >= len(case["expected"]) for i in probe["expect"]):
                raise ValueError(f"Invalid probe in {case['id']}")
    return cases


class ObservedClient:
    """Observe attempts outside the extractor's best-effort error boundary."""

    def __init__(self, client, replay):
        self.client = client
        self.replay = replay
        self.status = "rule_blocked"
        self.error = ""
        self.elapsed_ms = None
        self.proposals = 0
        self.shapes = []
        self.tokens = 0

    def chat_json(self, **kwargs):
        start = perf_counter()
        self.status = "model_error"
        try:
            if self.client is None:
                payload, diagnostics = {"evidence": self.replay}, None
            else:
                payload, diagnostics = self.client.chat_json(**kwargs)
                self.tokens = sum(getattr(diagnostics, key, 0) or 0 for key in (
                    "prompt_tokens", "completion_tokens",
                ))
            self.status = "invalid_response"
            # A missing array must not be silently counted as a valid abstention.
            if not isinstance(payload, dict) or "evidence" not in payload:
                raise ValueError("missing evidence array")
            evidence = MemoryEvidenceList.model_validate(payload).evidence
            self.proposals = len(evidence)
            for raw in evidence:
                if _valid_proposal(raw):
                    item = MemoryEvidence.model_validate(raw)
                    self.shapes.append({
                        "attribute": item.attribute, "dimension": item.dimension,
                        "polarity": item.polarity, "conditions": sorted(item.scope.conditions),
                        "value_in_text": item.value in kwargs["user"],
                        "span_in_text": item.source_span in kwargs["user"] if item.source_span else None,
                        "has_formality": bool(item.scope.formality),
                        "season_count": len(item.scope.seasons), "occasion_count": len(item.scope.occasions),
                    })
            if any(not _valid_proposal(item) for item in evidence):
                self.error = "InvalidEvidence"
            else:
                self.status = "success"
            return payload, diagnostics
        except Exception as error:
            self.error = type(error).__name__
            raise
        finally:
            self.elapsed_ms = round((perf_counter() - start) * 1000, 2)


def _valid_proposal(item):
    try:
        MemoryEvidence.model_validate(item)
        return True
    except ValueError:
        return False


def _claims(rows):
    return [
        {**{key: row[key] for key in ("dimension", "attribute", "value", "polarity")},
         "scope": normalize_scope(row.get("scope"))}
        for row in rows
    ]


def _compare(expected, actual):
    # No partial credit for the wrong owner, polarity, scope or garment binding.
    def keys(rows):
        return Counter(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in rows)

    want, got = keys(expected), keys(actual)
    tp = sum((want & got).values())
    return {"tp": tp, "fp": len(actual) - tp, "fn": len(expected) - tp, "exact": want == got}


def _persist(dsn, case_id, evidence):
    # A new user per case isolates histories. A fresh transaction verifies reload.
    with database_session(dsn) as connection:
        apply_evidence(connection, case_id, evidence, origin_id=f"memory-v25:{case_id}")
    with database_session(dsn) as connection:
        return list_preferences(connection, case_id, limit=None)


def run_case(case, *, client=None, dsn=None, timeout=35):
    observed = ObservedClient(client, case["replay"])
    with llm_request_deadline(timeout):
        evidence = extract_language_evidence(observed, case["request"])
    expected, actual = _claims(case["expected"]), _claims(evidence)
    score = _compare(expected, actual)
    result = {
        "id": case["id"], "group": case["group"], "request": case["request"],
        "status": observed.status, "error": observed.error, "proposals": observed.proposals,
        "proposal_shapes": observed.shapes,
        "provider_ms": observed.elapsed_ms if client is not None else None,
        "tokens": observed.tokens, "expected": expected, "actual": actual, "extraction": score,
        "probes": [], "persisted_exact": None,
    }
    if dsn:
        rows = _persist(dsn, case["id"], evidence)
        persisted = _claims(rows)
        result["persisted"] = persisted
        result["persisted_exact"] = _compare(actual, persisted)["exact"]
        for probe in case["probes"]:
            want = [expected[i] for i in probe["expect"]]
            got = _claims(PreferenceRetriever().retrieve("stylist", {
                "request": probe["query"], "raw_preferences": rows,
            }))
            result["probes"].append({
                "query": probe["query"], "expected": want, "actual": got,
                "has_profile": bool(rows), "correct_profile": _compare(expected, persisted)["exact"],
                **_compare(want, got),
            })
    result["pass"] = (
        score["exact"] and observed.status in ("success", "rule_blocked")
        and result["persisted_exact"] is not False
        and all(probe["exact"] for probe in result["probes"])
    )
    return result


def _ratio(n, d):
    return round(n / d, 6) if d else None


def _scores(scores):
    tp, fp, fn = (sum(item[key] for item in scores) for key in ("tp", "fp", "fn"))
    return {
        "tp": tp, "fp": fp, "fn": fn, "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "exact": sum(item["exact"] for item in scores), "count": len(scores),
    }


def summarize(rows, *, live):
    attempted = [row for row in rows if row["status"] != "rule_blocked"]
    successful = [row for row in attempted if row["status"] == "success"]
    negatives = [row for row in rows if not row["expected"]]
    positives = [row for row in rows if row["expected"]]
    # An unavailable provider is never a successful negative case.
    valid_negatives = [
        row for row in negatives if row["status"] in ("rule_blocked", "success") or row["actual"]
    ]
    probes = [probe for row in rows for probe in row["probes"]]
    reject = [p for p in probes if not p["expected"] and p["correct_profile"] and p["has_profile"]]
    false_recall = sum(bool(p["actual"]) for p in reject)
    latency = sorted(row["provider_ms"] for row in attempted if row["provider_ms"] is not None)
    return {
        "cases": len(rows), "all_checks_passed": sum(row["pass"] for row in rows),
        "status": dict(Counter(row["status"] for row in rows)),
        "actual_llm": {
            "calls": len(attempted), "successful": len(successful),
            "success_rate": _ratio(len(successful), len(attempted)),
            "reported_tokens": sum(row["tokens"] for row in attempted),
            "p95_ms": latency[math.ceil(len(latency)*0.95)-1] if latency else None,
        } if live else None,
        "negative_cases": len(negatives),
        "blocked_before_provider": sum(row["status"] == "rule_blocked" for row in negatives),
        "blocked_positives": sum(row["status"] == "rule_blocked" for row in positives),
        "false_writes": sum(bool(row["actual"]) for row in negatives),
        "false_write_rate": _ratio(sum(bool(row["actual"]) for row in valid_negatives), len(valid_negatives)),
        "valid_negatives": len(valid_negatives),
        "extraction": _scores([row["extraction"] for row in rows]),
        "by_group": {
            group: _scores([r["extraction"] for r in rows if r["group"] == group])
            for group in sorted({r["group"] for r in rows})
        },
        "persisted_exact": sum(row["persisted_exact"] is True for row in rows) if probes else None,
        "retrieval": _scores(probes) if probes else None,
        "retrieval_on_correct_profiles": _scores([p for p in probes if p["correct_profile"]]) if probes else None,
        "negative_probes_with_correct_profile": len(reject),
        "false_recalls": false_recall if probes else None,
        "false_recall_rate": _ratio(false_recall, len(reject)),
        "failed_ids": [row["id"] for row in rows if not row["pass"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("replay", "live"), required=True)
    parser.add_argument("--postgres", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--timeout", type=float, default=35)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", type=Path, default=CASES)
    args = parser.parse_args()
    if not 0 < args.timeout <= 180:
        parser.error("timeout must be in (0,180]")
    live = args.mode == "live"
    if live and not args.postgres:
        parser.error("live mode requires --postgres for end-to-end measurement")
    output = args.output or ROOT / f"artifacts/memory_v25_{args.mode}.json"
    if output.exists() and json.loads(output.read_text(encoding="utf-8-sig")).get("mode") != args.mode:
        parser.error("Use a different output path for each mode")
    cases = load_cases(args.cases)
    settings = None
    if live:
        settings = model_api.apply(Settings.from_env(), model_api.read())
        if not settings.deepseek_api_key.strip():
            parser.error("No configured primary text model. No replay was substituted.")
        settings = replace(
            settings, text_backup=None, deepseek_max_retries=0, deepseek_timeout=args.timeout,
        )
    schema = nullcontext(None)
    if args.postgres:
        from evals.runners.benchmark_wardrobe_concurrency import isolated_schema

        schema = isolated_schema()
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    with schema as dsn:
        def evaluate(case):
            # New provider client for each case. No preheating, retries or backup.
            client = llm_client_from_settings(settings, disable_thinking=True) if live else None
            if live and client is None:
                raise RuntimeError("Primary text model unavailable")
            return run_case(case, client=client, dsn=dsn, timeout=args.timeout)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            rows = list(executor.map(evaluate, cases))
    report = {
        "mode": args.mode, "postgres": args.postgres, "started_at": started_at,
        "elapsed_seconds": round(perf_counter() - started, 3), "workers": args.workers,
        "timeout_seconds": args.timeout, "prompt_version": MEMORY_PROMPT_VERSION,
        "model": settings.deepseek_model if live else None,
        "cases_file": args.cases.name,
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": summarize(rows, live=live), "cases": rows,
    }
    write_json_atomic(output, report)
    print(json.dumps({"mode": args.mode, "postgres": args.postgres, **report["summary"]}, ensure_ascii=False))
    return 2 if live and not report["summary"]["actual_llm"]["successful"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Provider and database exceptions can contain credentials.
        raise SystemExit(f"Evaluation aborted ({type(exc).__name__})") from None
