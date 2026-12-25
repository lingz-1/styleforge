"""Run the fixed validation pilot, then score independently labelled blind pairs."""

import argparse
import json
import math
import secrets
from collections import Counter
from pathlib import Path
from statistics import mean

from evals.runners.style_critic import run_pair
from evals.wardrobe_fixtures import load_fixture
from styleforge.agentic.harness import DEFAULT_INSTRUCTIONS_ROOT
from styleforge.agentic.runtime.agent_runtime import AgentRuntime, ContextLimitError
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.core.config import Settings
from styleforge.llm.client import LlmInvalidJson, LlmSchemaViolation, LlmUnavailable, llm_client_from_settings
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.tools.extension_items import item_summary

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "evals/cases/system_quality_v3.json"
OUTPUT = ROOT / "artifacts/evaluation/style_critic"
ARMS = ("baseline", "experiment")


def validation_states():
    for case in json.loads(CASES.read_text(encoding="utf-8"))["cases"]:
        if case["split"] != "validation" or case["expected_route"] != "style_advice":
            continue
        cards = [item_summary(item) for item in load_fixture(case["fixture"]).items]
        slots = {card["slot"] for card in cards}
        facts = Agent1TaskOutput(
            task_type="style_advice", intent_summary=case["request"],
            candidate_item_ids=[card["item_id"] for card in cards],
            facts={"user_request": case["request"], "style_wardrobe_items": cards,
                   "wardrobe_matches": cards, "style_outfit_structurally_possible":
                   "footwear" in slots and ("one_piece" in slots or {"top", "bottom"} <= slots)},
        )
        yield case["id"], {"request": case["request"], "task_type": "style_advice",
                           "extension_facts": facts.model_dump(mode="json")}


def compare(rows):
    if not rows or any(row["status"] == "failed" for row in rows.values()):
        raise ValueError("Incomplete run; inspect failed cases before scoring")
    changed = sum(not row["identical"] for row in rows.values())
    report = {
        "cases": len(rows), "changed": changed,
        "statuses": dict(Counter(row["status"] for row in rows.values())),
        "baseline_calls": sum(row["baseline_calls"] for row in rows.values()),
        "extra_calls": sum(row["extra_calls"] for row in rows.values()),
        "provider_attempts_total": sum(row["provider_attempts"] for row in rows.values()),
    }
    for arm in ARMS:
        times = sorted(row[arm + "_ms"] for row in rows.values())
        report[arm] = {"p95_ms": round(times[math.ceil(.95 * len(times)) - 1], 2),
                       "mean_ms": round(mean(times), 2)}
    report["p95_increase_pct"] = round(
        100 * (report["experiment"]["p95_ms"] / report["baseline"]["p95_ms"] - 1), 2,
    )
    if not changed:
        # Pairwise identity implies zero delta without inventing absolute ratings.
        report["style_delta_pp"] = 0
        report["quality_delta"] = 0
        report["violation_delta_pp"] = 0
    return report


def summarize(rows, labels):
    if set(rows) != set(labels):
        raise ValueError("Every planned case must be paired and labelled")
    report = compare(rows)
    for arm in ARMS:
        ratings = []
        for key, row in rows.items():
            side = "A" if row["a"] == arm else "B"
            rating = labels[key][side]
            for field, allowed in (("style", (0, 1)), ("quality", range(1, 6)), ("violation", (0, 1))):
                if type(rating.get(field)) is not int or rating[field] not in allowed:
                    raise ValueError(f"Invalid label: {key}/{side}/{field}")
            if row["identical"] and labels[key]["A"] != labels[key]["B"]:
                raise ValueError("Identical outputs must share a rating")
            ratings.append(rating)
        report[arm].update({field: mean(r[field] for r in ratings) for field in ("style", "quality", "violation")})
    report["style_delta_pp"] = round(100 * (report["experiment"]["style"] - report["baseline"]["style"]), 2)
    report["quality_delta"] = round(report["experiment"]["quality"] - report["baseline"]["quality"], 2)
    report["violation_delta_pp"] = round(
        100 * (report["experiment"]["violation"] - report["baseline"]["violation"]), 2,
    )
    return report


def write(folder, name, obj):
    (folder / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def pilot(states, llm, folder):
    folder.mkdir(parents=True, exist_ok=False)
    blind, metrics, labels = {}, {}, {}
    for key, state in states.items():
        runtime = AgentRuntime(llm=llm, registry=CapabilityRegistry(), instructions_root=DEFAULT_INSTRUCTIONS_ROOT,
                               max_model_calls=5, max_elapsed_seconds=30)
        try:
            pair = run_pair(runtime, state)
        except (ValueError, LlmUnavailable, LlmInvalidJson, LlmSchemaViolation, ContextLimitError) as exc:
            metrics[key] = {"status": "failed", "error": type(exc).__name__, "calls": runtime.model_calls}
        else:
            a = secrets.randbelow(2)
            baseline, experiment = (pair.pop(arm) for arm in ARMS)
            outputs = [baseline, experiment]
            metrics[key] = {**pair, "a": ARMS[a], "identical": baseline == experiment,
                            "provider_attempts": runtime.provider_attempts}
            blind[key] = {"request": state["request"], "cards": state["extension_facts"]["facts"]["style_wardrobe_items"],
                          "A": outputs[a], "B": outputs[1-a]}
            labels[key] = {side: dict.fromkeys(("style", "quality", "violation")) for side in ("A", "B")}
        write(folder, "metrics.json", metrics)
        write(folder, "blind.json", blind)
        write(folder, "labels.json", labels)
        print(key, metrics[key]["status"], runtime.model_calls, flush=True)
    if len(blind) != len(states):
        raise SystemExit("Incomplete pilot; see metrics.json")
    write(folder, "comparison.json", compare(metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run", "compare", "score"])
    parser.add_argument("--name", default="pilot")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use a simple run identifier")
    folder = OUTPUT / args.name
    states = dict(validation_states())
    if args.action == "check":
        print({key: len(state["extension_facts"]["candidate_item_ids"]) for key, state in states.items()})
    elif args.action in ("compare", "score"):
        metrics, blind = [json.loads((folder / name).read_text(encoding="utf-8"))
                          for name in ("metrics.json", "blind.json")]
        if set(metrics) != set(states) or set(blind) != set(states):
            parser.error("Missing planned cases")
        for key, row in metrics.items():
            if row["identical"] != (blind[key]["A"] == blind[key]["B"]):
                parser.error("Pair mismatch")
        if args.action == "score":
            labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
            report = summarize(metrics, labels)
            write(folder, "report.json", report)
        else:
            report = compare(metrics)
            write(folder, "comparison.json", report)
        print(report)
    else:
        settings = Settings.from_env()
        llm = llm_client_from_settings(settings)
        if not settings.llm_enabled or not llm:
            parser.error("No configured model")
        pilot(states, llm, folder)


if __name__ == "__main__":
    main()
