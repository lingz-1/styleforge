"""Reconstruct first-round prompts from local production snapshots, without model calls."""

from collections import Counter
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from styleforge.agentic.agentic_contract import ResearchEvidence
from styleforge.agentic.context.structured_context import expand_card_references
from styleforge.agentic.environment import Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.outfit_review import _bounded_batch_critic_schema
from styleforge.models.agentic_contract import EnvironmentFacts, OutfitSnapshot
from styleforge.services.item_evidence import item_fact_text

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts/evaluation/srcc_business_ab_v1/confirmatory/production/execution.json"


def reconstruct(outcome, runtime):
    facts = EnvironmentFacts.model_validate(outcome["environment_facts"])
    catalog = {item.item_id: item for item in facts.request_candidates}
    for candidate in outcome.get("candidates") or []:
        for item in OutfitSnapshot.model_validate(candidate["outfit"]).items:
            catalog.setdefault(item.item_id, item)
    generation = outcome["batch_generation_contexts"][0]
    review = outcome["batch_review_diagnostics"][0]
    assert review["review_context"]["phase"] == "candidate_pool"
    state = dict(
        outcome,
        candidates=[],
        working_draft=None,
        base_draft=None,
        environment_facts=facts,
        gate_feedback="",
        batch_revision_context=None,
    )
    if state.get("research_evidence"):
        state["research_evidence"] = ResearchEvidence.model_validate(state["research_evidence"])
    if not state.get("task_spec"):
        state["user_intent"] = None
    ids = generation["item_ids"]
    if set(ids) <= catalog.keys():
        state["environment_facts"] = facts.model_copy(
            update={"request_candidates": [catalog[uid] for uid in ids]}
        )
        state["batch_instruction"] = "程序可行核心参考：" + "；".join(
            ",".join(group) for group in generation["core_blueprints"]
        )
        state["batch_context_product_evidence"] = generation.get("product_evidence") or None
        bundle = runtime.assemble_bundle("stylist_batch", state)
        restored = expand_card_references(bundle)
        assert all(item_fact_text(catalog[uid], description_limit=160) in restored for uid in ids)
    members = [r["fact_check"]["actual_item_ids"] for r in review["reviews"]]
    if len(members) == review["candidate_count"] and all(
        set(row) <= catalog.keys() for row in members
    ):
        state["batch_candidates"] = [
            {
                "outfit": OutfitSnapshot(
                    outfit_id=str(i), item_ids=row, items=[catalog[uid] for uid in row]
                )
            }
            for i, row in enumerate(members, 1)
        ]
        state["batch_review_context"] = review["review_context"]
        schema = _bounded_batch_critic_schema(
            len(members), len(review["review_context"]["intent_requirements"])
        )
        bundle = runtime.assemble_bundle("critic_batch", state, tools=[], output_schema=schema)
        restored = expand_card_references(bundle)
        for i, row in enumerate(members, 1):
            assert f"候选{i}：" + ",".join(row) in restored
            assert all(item_fact_text(catalog[uid]) in restored for uid in row)


def main():
    cases = json.loads(SOURCE.read_text(encoding="utf-8"))["results"]
    runtime = StyleForgeHarness(
        llm=None, environment=Environment(None, [], EnvironmentFacts())
    ).runtime
    policy = runtime.structured_context
    parser = ArgumentParser()
    parser.add_argument("--table", action="store_true")
    policy.mode = "catalog_table" if parser.parse_args().table else "apply"
    eligible = 0
    for case in cases:
        for turn in case["turns"]:
            outcome = turn["assistant_payload"].get("agentic_outcome") or {}
            if outcome.get("batch_generation_contexts") and outcome.get("batch_review_diagnostics"):
                eligible += 1
                reconstruct(outcome, runtime)
    print("cases", len(cases), "eligible turns", eligible)
    for agent in ("stylist_batch", "critic_batch"):
        if policy.mode == "catalog_table" and agent != "stylist_batch":
            continue
        rows = [row for row in policy.rows if row["agent"] == agent]
        print(agent, "missing snapshot", eligible - len(rows), Counter(r["reason"] for r in rows))
        if agent == "stylist_batch" and policy.evidence:
            print(
                "evidence checks",
                sum("evidence_added" in r for r in rows),
                "added",
                sum(r.get("evidence_added", 0) for r in rows),
                "removed",
                sum(r.get("evidence_removed", 0) for r in rows),
                "applied additions",
                sum(
                    r.get("evidence_added", 0)
                    for r in rows
                    if r["applied"] and r.get("projection_selected")
                ),
            )
        if not rows:
            continue
        before = sum(row["before"]["total"] for row in rows)
        selected = sum(row["after" if row["applied"] else "before"]["total"] for row in rows)
        print(rows[0]["unit"], before, selected, "gain", round(1 - selected / before, 4))
        print(
            "median before",
            {k: median(row["before"][k] for row in rows) for k in rows[0]["before"]},
        )


if __name__ == "__main__":
    main()
