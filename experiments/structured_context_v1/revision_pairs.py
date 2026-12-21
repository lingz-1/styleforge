"""Replay fixed revision targets. Only execute calls the configured model."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from catalog_pairs import (
    OUT,
    read,
    save,
    Settings,
    llm_client_from_settings,
    Draft,
    OutfitSnapshot,
    build,
    digest,
    restore_tool_ids,
    ToolUseBlock,
    expand_card_references,
)
from replay_revision import revision_state, infer_slot, item_fact_text

ROOT = OUT.parent / "revision_v23"
RUNS = (
    "review_v11",
    "review_v13_retest",
    "weather_v6_dry",
    "weather_pair_v4_final",
    "weather_pair_v3_dev",
    "weather_pair_v3_test",
    "pilot3_weather_aligned_locked_routes",
)


def cases():
    for run in RUNS:
        for arm in ("A1", "A2", "B", "R"):
            path = OUT.parent / run / arm / "execution.json"
            if not path.exists():
                continue
            for row in read(path)["results"]:
                outcome = row["turns"][0]["assistant_payload"].get("agentic_outcome") or {}
                gs = outcome.get("batch_generation_contexts") or []
                if len(gs) < 2:
                    continue
                gen = gs[1]
                targets = gen.get("revision_retrieval", {}).get("targets", [])
                if (
                    not targets
                    or gen["item_ids"]
                    != [i["item_id"] for i in outcome["environment_facts"]["request_candidates"]]
                    or not outcome["batch_review_diagnostics"][0].get("reviews")
                ):
                    continue
                s, feedback = revision_state(outcome, True)
                d = s["batch_round_diagnostics"][1]
                n = d["generation_target_count"]
                assert n == len(targets)
                s["batch_revision_context"]["needed_count"] = d["needed_count"]
                empty = Draft(OutfitSnapshot(outfit_id="replay"))
                s.update(
                    working_draft=empty,
                    base_draft=empty,
                    batch_candidate_mode=True,
                    batch_drafts=[],
                    tool_observations=[],
                    batch_instruction=f"本轮一次生成 {n} 套完整候选供审校比较；最终只返回最佳 3 套。优先保证场景适配，再保证方向差异。",
                )
                yield row["case_id"], s, feedback


def audit(s, feedback, bundle):
    ctx = s["batch_revision_context"]
    cards = s["environment_facts"].request_candidates
    restored = expand_card_references(bundle)
    retained = {i.item_id for i in cards if item_fact_text(i, description_limit=160) in restored}
    assert all(f in restored for f in feedback)
    required = set(s.get("fixed_item_ids") or [])
    required.update(s["batch_context_product_evidence"]["visible_item_ids"])
    for target in ctx["targets"]:
        required.update(target["item_ids"])
        for r in target["replacements"]:
            required.update(i.item_id for i in cards if infer_slot(i.item_type) == r["slot"])
    assert required <= retained
    prior = {frozenset(ids) for ids in ctx["attempted_item_sets"]}
    revised = {
        frozenset(r["fact_check"]["actual_item_ids"])
        for batch in s["batch_review_diagnostics"]
        if batch["review_context"]["phase"] == "revision"
        for r in batch.get("reviews", [])
    } - prior
    available = {ids for ids in revised if ids <= {i.item_id for i in cards}}
    assert all(ids <= retained for ids in available)
    return Counter(
        turns=1,
        cards=len(cards),
        kept=len(retained),
        available=len(available),
        covered=sum(ids <= retained for ids in available),
    )


def validate(h, s, blocks):
    s = deepcopy(s)
    ctx = s["batch_revision_context"]
    seen = {tuple(sorted(ids)) for ids in ctx["attempted_item_sets"]}
    stats = Counter(targets=len(ctx["targets"]), calls=len(blocks))
    outfits = {}
    for index, (t, b) in enumerate(zip(ctx["targets"], blocks)):
        if b.name != "modify_outfit":
            continue
        result = h.runtime.execute_tool(b.name, b.arguments, state=s, agent="stylist_batch")
        if result.status != "ok":
            stats["tool_failure"] += 1
            continue
        s.update(result.state_updates or {})
        draft = s["batch_drafts"][-1]
        issues = h.batch_recommendation._validation_issues(
            s, draft, seen, set(), enforce_core_diversity=False
        )
        if issues:
            stats["validation_failure"] += 1
            continue
        stats["executable"] += 1
        seen.add(tuple(sorted(draft.outfit.item_ids)))
        groups = {}
        for i in draft.outfit.items:
            groups.setdefault(infer_slot(i.item_type), set()).add(i.item_id)
        fixed = t["preserve_item_ids_by_slot"]
        repl = t["replacements"]
        if any(not set(v) <= groups.get(k, set()) for k, v in fixed.items()):
            continue
        stats["preserved"] += 1
        baseline = dict(
            item_ids=t["item_ids"],
            outfit=OutfitSnapshot(
                outfit_id="prior",
                items=[
                    i
                    for i in s["environment_facts"].request_candidates
                    if i.item_id in t["item_ids"]
                ],
            ),
            review=dict(
                approved=False,
                revision_directive=dict(
                    preserve_slots=list(fixed),
                    replace_slots=[r["slot"] for r in repl],
                    replacement_goals=[r["goal"] for r in repl],
                ),
            ),
        )
        if h.batch_recommendation._revision_contract_issues(baseline, draft.outfit):
            continue
        stats["valid"] += 1
        outfits[index] = frozenset(draft.outfit.item_ids)
        if all(groups[r["slot"]] <= set(r["candidate_item_ids"]) for r in repl):
            stats["suggested"] += 1
    return stats, outfits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "execute", "summary"))
    parser.add_argument("--worker", type=int, choices=range(3))
    args = parser.parse_args()
    client = None
    if args.stage == "execute":
        client = llm_client_from_settings(Settings.from_env())
        assert client
        ROOT.mkdir(exist_ok=True)
    totals = Counter()
    scores = {k: Counter() for k in ("A", "B", "raw")}
    seen = set()
    occurrence = Counter()
    for uid, s, feedback in cases():
        # Freeze the source rounds selected before the mixed-type guard was added.
        occurrence[uid] += 1
        selected = occurrence[uid] == (2 if uid in {"SC-WX-017", "SC-WX-015"} else 1)
        if args.stage != "check" and not selected:
            continue
        a, full = build(s, "catalog_table")
        b, small = build(s, "catalog_revision")
        row = b.runtime.structured_context.rows[-1]
        assert full.system_text == small.system_text and full.tools == small.tools
        if args.stage == "check":
            totals.update(audit(s, feedback, small))
            totals.update(
                changed=int(full != small),
                raw=row["before"]["total"],
                table=a.runtime.structured_context.rows[-1]["after"]["total"],
                projected=row["after"]["total"],
            )
        if not row.get("projection_selected"):
            assert full == small
        if not selected:
            continue
        n = len(seen)
        seen.add(uid)
        if args.stage == "check" or (args.worker is not None and n % 3 != args.worker):
            continue
        pair = [("A", a, full), ("B", b, small)]
        matches = {}
        for arm, h, bundle in pair[:: -1 if n % 2 else 1] + [("raw", *build(s, "off"))]:
            path = ROOT / f"{uid}_{arm}.json"
            if arm == "B" and full == small:
                path = ROOT / f"{uid}_B2.json"
                totals["table_fallback"] += 1
            if client and not path.exists():
                _, blocks, usage = client.chat_tools(
                    system=bundle.system_text,
                    user=bundle.model_user_message,
                    tools=bundle.tools,
                    tool_choice="required",
                )
                save(
                    path,
                    dict(
                        digest=digest(bundle),
                        usage=asdict(usage),
                        blocks=[asdict(x) for x in blocks],
                    ),
                )
            data = read(path)
            assert data["digest"] == digest(bundle)
            try:
                blocks = restore_tool_ids(
                    [ToolUseBlock(**r) for r in data["blocks"]], bundle.item_aliases
                )
            except ValueError:
                blocks = []
            stats, matches[arm] = validate(h, s, blocks)
            stats.update(
                prompt=data["usage"]["prompt_tokens"], completion=data["usage"]["completion_tokens"]
            )
            scores[arm].update(stats)
            print(uid, arm, dict(stats), flush=True)
        for x, y in (("raw", "A"), ("raw", "B"), ("A", "B")):
            totals[x + "=" + y] += sum(matches[y].get(k) == v for k, v in matches[x].items())
        for x in ("raw", "A"):
            totals[x + "_covered"] += sum(
                ids <= set(small.item_aliases.values()) for ids in matches[x].values()
            )
    print(len(seen), totals, scores)


if __name__ == "__main__":
    main()
