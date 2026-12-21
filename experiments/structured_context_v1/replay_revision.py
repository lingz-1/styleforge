"""Fixed archived revisions. No model, judge, network or database access."""

from collections import Counter
from argparse import ArgumentParser
import json

from replay import SOURCE
from styleforge.agentic.agentic_contract import ResearchEvidence
from styleforge.agentic.context.structured_context import expand_card_references
from styleforge.agentic.environment import Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.core.categories import infer_slot
from styleforge.models.agentic_contract import EnvironmentFacts
from styleforge.services.item_evidence import item_fact_text


def revision_state(outcome, with_feedback=False):
    facts = EnvironmentFacts.model_validate(outcome["environment_facts"])
    gen = outcome["batch_generation_contexts"][1]
    targets = gen["revision_retrieval"]["targets"]
    cards = facts.request_candidates
    assert [item.item_id for item in cards] == gen["item_ids"]
    prior = outcome["batch_review_diagnostics"][0]["reviews"]
    attempted = [row["fact_check"]["actual_item_ids"] for row in prior]
    feedback = []
    if with_feedback:
        for target in targets:
            ids = target["item_ids"]
            match = next(
                (row for row in prior if set(row["fact_check"]["actual_item_ids"]) == set(ids)), {}
            )
            feedback.append(
                "待修订单品集合[" + ",".join(ids) + "]：" + str(match.get("feedback", ""))
            )
    state = dict(
        outcome,
        working_draft=None,
        base_draft=None,
        gate_feedback="；".join(feedback),
        candidates=[
            {"item_ids": row["fact_check"]["actual_item_ids"]} for row in prior if row["approved"]
        ],
        environment_facts=facts,
        batch_context_product_evidence=gen["product_evidence"],
        batch_revision_context={
            "targets": targets,
            "attempted_item_sets": attempted,
            "needed_count": len(targets),
        },
    )
    if state.get("research_evidence"):
        state["research_evidence"] = ResearchEvidence.model_validate(state["research_evidence"])
    if not state.get("task_spec"):
        state["user_intent"] = None
    return state, feedback


def check(outcome, runtime, totals, with_feedback=False, table=False):
    state, feedback = revision_state(outcome, with_feedback)
    attempted = state["batch_revision_context"]["attempted_item_sets"]
    gen = outcome["batch_generation_contexts"][1]
    targets = gen["revision_retrieval"]["targets"]
    cards = state["environment_facts"].request_candidates
    required = {uid for target in targets for uid in target["item_ids"]}
    replacements = [r for target in targets for r in target["replacements"]]
    slots = {r["slot"] for r in replacements}
    required.update(i.item_id for i in cards if infer_slot(i.item_type) in slots)
    required.update(gen["product_evidence"]["visible_item_ids"])
    required.update(state.get("fixed_item_ids") or [])
    assert required <= set(gen["item_ids"])
    policy = runtime.structured_context
    if table:
        policy.mode = "off"
        original = runtime.assemble_bundle("stylist_batch", state)
        policy.mode = "catalog_table"
        compact = runtime.assemble_bundle("stylist_batch", state)
        row = policy.rows[-1]
        totals["turns"] += 1
        totals["cards"] += len(cards)
        totals[row["reason"]] += 1
        totals["before"] += row["before"]["total"]
        totals["after"] += row["after" if row["applied"] else "before"]["total"]
        if row["applied"]:
            hint = compact.runtime_context.split("\n", 1)[0] + "\n"
            assert (
                expand_card_references(compact).replace(hint, "", 1) == original.model_user_message
            )
            assert compact.system_text == original.system_text and compact.tools == original.tools
        else:
            assert original == compact
        return
    for mode in ("encoding", "revision", "both"):
        policy.revision = mode != "encoding"
        policy.evidence = mode == "both"
        b = runtime.assemble_bundle("stylist_batch", state)
        row = policy.rows[-1]
        assert row["reason"] != "fallback", row
        restored = expand_card_references(b)
        if with_feedback:
            assert all(entry in restored for entry in feedback)
        retained = {
            item.item_id
            for item in cards
            if item_fact_text(item, description_limit=160) in restored
        }
        assert required <= retained
        assert not (set(b.item_aliases.values()) - retained)
        if mode == "both":
            # Historical choices are audited only after selection, never used as inputs.
            prior_sets = {frozenset(ids) for ids in attempted}
            revised_sets = {
                frozenset(review["fact_check"]["actual_item_ids"])
                for batch in outcome["batch_review_diagnostics"]
                if batch["review_context"]["phase"] == "revision"
                for review in batch["reviews"]
            } - prior_sets
            totals["turns_with_new_sets"] += int(bool(revised_sets))
            totals["new_sets"] += len(revised_sets)
            totals["covered_sets"] += sum(ids <= retained for ids in revised_sets)
            totals["missing_before_filter"] += sum(
                not ids <= set(gen["item_ids"]) for ids in revised_sets
            )
        if mode == "encoding":
            totals["before"] += row["before"]["total"]
            totals["cards"] += len(cards)
            assert len(retained) == len(cards)
        totals[mode] += row["after" if row["applied"] else "before"]["total"]
        totals[mode + "_cards"] += len(retained)
        totals[mode + "_changed"] += int(row.get("projection_selected", False))
        totals[mode + "_added"] += row.get("evidence_added", 0)
        totals[mode + "_removed"] += row.get("evidence_removed", 0)
    totals["turns"] += 1


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--table", action="store_true")
    parser.add_argument(
        "--arm", choices=("production", "raw", "srcc", "A1", "A2", "B"), default="production"
    )
    args = parser.parse_args()
    arm = args.arm
    source = SOURCE.parent.parent / arm / SOURCE.name
    locked = arm in {"A1", "A2", "B"}
    if locked:
        source = (
            SOURCE.parents[3]
            / "structured_context_v1"
            / "pilot3_weather_aligned_locked_routes"
            / arm
            / SOURCE.name
        )
    runtime = StyleForgeHarness(
        llm=None, environment=Environment(None, [], EnvironmentFacts())
    ).runtime
    runtime.structured_context.mode = "apply"
    totals = Counter()
    for case in json.loads(source.read_text(encoding="utf-8"))["results"]:
        for turn in case["turns"]:
            outcome = turn["assistant_payload"].get("agentic_outcome") or {}
            if len(outcome.get("batch_generation_contexts") or []) > 1:
                check(outcome, runtime, totals, with_feedback=locked, table=args.table)
    print(runtime.structured_context.rows[0]["unit"], dict(totals))
