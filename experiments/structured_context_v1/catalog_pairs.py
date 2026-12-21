"""Compare generation inputs and executable outfits without invoking the reviewer."""

import argparse
import sys
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json

# Script entry points need the repository's tests.helpers as well as apps/api.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from styleforge.core.config import Settings
from styleforge.llm.client import llm_client_from_settings
from replay import (
    ROOT as REPO,
    EnvironmentFacts,
    Environment,
    StyleForgeHarness,
    ResearchEvidence,
    OutfitSnapshot,
)
from styleforge.agentic.context.structured_context import expand_card_references, restore_tool_ids
from styleforge.llm.client import ToolUseBlock, LlmUnavailable, LlmInvalidJson
from tests.helpers import make_item
from styleforge.agentic.environment import Draft

OUT = REPO / "artifacts/evaluation/structured_context_v1/positions_v14"
PREVIOUS = OUT.parent / "catalog_v21"
ROOT = OUT.parent / "catalog_v22"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def cached_path(uid, arm, bundle):
    name = f"{uid}_{arm}.json"
    prior = PREVIOUS / name
    if prior.exists() and read(prior)["digest"] == digest(bundle):
        return prior
    return ROOT / name


def cases(extra=False):
    runs = (
        ("weather_v6_dry", "weather_pair_v4_final", "weather_pair_v3_dev", "weather_pair_v3_test")
        if extra
        else ("review_v11", "review_v13_retest")
    )
    seen = {uid for uid, _, _ in cases()} if extra else set()
    for run in runs:
        for row in read(OUT.parent / run / "A1/execution.json")["results"]:
            s = row["turns"][0]["assistant_payload"].get("agentic_outcome") or {}
            if row["case_id"] in seen or not s.get("batch_generation_contexts"):
                continue
            gen = s["batch_generation_contexts"][0]
            facts = EnvironmentFacts.model_validate(s["environment_facts"])
            catalog = {i.item_id: i for i in facts.request_candidates}
            for entry in s["candidates"]:
                for item in OutfitSnapshot.model_validate(entry["outfit"]).items:
                    catalog.setdefault(item.item_id, item)
            if set(gen["item_ids"]) - catalog.keys():
                continue
            seen.add(row["case_id"])
            facts = facts.model_copy(
                update={"request_candidates": [catalog[k] for k in gen["item_ids"]]}
            )
            empty = Draft(OutfitSnapshot(outfit_id="replay"))
            s.update(
                environment_facts=facts,
                batch_candidate_mode=True,
                batch_drafts=[],
                working_draft=empty,
                base_draft=empty,
                candidates=[],
                gate_feedback="",
                batch_revision_context=None,
                tool_observations=[],
                batch_context_product_evidence=gen.get("product_evidence"),
                batch_instruction="本轮一次生成 6 套完整候选供审校比较；最终只返回最佳 3 套。优先保证场景适配，再保证方向差异。程序可行核心参考："
                + "；".join(",".join(g) for g in gen["core_blueprints"]),
            )
            if s.get("research_evidence"):
                s["research_evidence"] = ResearchEvidence.model_validate(s["research_evidence"])
            if not s.get("task_spec"):
                s["user_intent"] = None
            yield row["case_id"], run, s


def build(s, mode):
    facts = s["environment_facts"]
    catalog = {i.item_id: i for i in facts.request_candidates}
    items = [
        make_item(
            i.item_id,
            i.item_type,
            i.name,
            i.color,
            features=tuple(i.features),
            description=i.description,
        )
        for i in catalog.values()
    ]
    env = Environment(None, items, facts)
    env._snapshot_for = catalog.get
    harness = StyleForgeHarness(llm=None, environment=env)
    rt = harness.runtime
    rt.structured_context.mode = mode
    bundle = rt.assemble_bundle("stylist_batch", s)
    assert rt.guard.check(bundle).status == "ok"
    return harness, bundle


def validate(h, s, blocks):
    s = deepcopy(s)
    failures = []
    for b in blocks[:6]:
        assert b.name == "modify_outfit"
        result = h.runtime.execute_tool(b.name, b.arguments, state=s, agent="stylist_batch")
        if result.status != "ok":
            failures.append(result.observation[:120])
        else:
            s.update(result.state_updates or {})
    valid = []
    seen = set()
    cores = set()
    batch = h.batch_recommendation
    for draft in s["batch_drafts"]:
        errors = batch._validation_issues(
            s,
            draft,
            seen,
            cores,
            enforce_core_diversity=bool(s.get("batch_core_diversity_enforced")),
        )
        if errors:
            failures.extend(errors)
        else:
            seen.add(tuple(sorted(draft.outfit.item_ids)))
            cores.add(batch._core_signature(draft.outfit.items))
            valid.append(draft.outfit.item_ids)
    return {"valid": valid, "failures": failures, "blocks": len(blocks)}


def digest(b):
    return sha256(
        json.dumps(
            [b.system_text, b.model_user_message, [t.to_openai_dict() for t in b.tools]],
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "execute", "summary"))
    parser.add_argument("--worker", type=int, choices=range(3))
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    client = None
    if args.stage == "execute":
        client = llm_client_from_settings(Settings.from_env())
        assert client
        ROOT.mkdir(exist_ok=True)
    for n, (uid, run, s) in enumerate(cases(args.extra)):
        if args.worker is not None and n % 3 != args.worker:
            continue
        a, raw = build(s, "off")
        b, compact = build(s, "catalog_table")
        assert raw.system_text == compact.system_text and raw.tools == compact.tools
        assert compact.item_aliases, b.runtime.structured_context.rows
        hint = compact.runtime_context.split("\n", 1)[0] + "\n"
        restored = expand_card_references(compact)
        assert restored.replace(hint, "", 1) == raw.model_user_message
        if args.stage == "check":
            if args.extra:
                print(uid, run, len(raw.model_user_message), len(compact.model_user_message))
                continue
            record = read(OUT.parent / run / "upstream" / f"{uid}_generation.json")
            blocks = [ToolUseBlock(**r) for r in record["calls"]]
            result = validate(a, s, blocks)
            print(
                uid,
                len(result["valid"]),
                len(raw.model_user_message),
                len(compact.model_user_message),
                result["failures"][:1],
            )
            continue
        pair = [("A", a, raw), ("B", b, compact)]
        if args.legacy:
            h, previous = build(s, "apply")
            pair = [("A" if digest(previous) == digest(raw) else "L", h, previous)]
        for arm, h, bundle in pair[:: (-1 if n % 2 else 1)]:
            path = cached_path(uid, arm, bundle)
            if client and not path.exists():
                try:
                    _, blocks, usage = client.chat_tools(
                        system=bundle.system_text,
                        user=bundle.model_user_message,
                        tools=bundle.tools,
                        tool_choice="required",
                    )
                    data = dict(usage=asdict(usage), blocks=[asdict(x) for x in blocks])
                except (LlmInvalidJson, LlmUnavailable) as exc:
                    data = dict(error=type(exc).__name__, blocks=[])
                save(path, dict(digest=digest(bundle), **data))
            data = read(path)
            assert data["digest"] == digest(bundle)
            try:
                blocks = restore_tool_ids(
                    [ToolUseBlock(**r) for r in data["blocks"]], bundle.item_aliases
                )
                result = validate(h, s, blocks)
            except ValueError as error:
                result = {"valid": [], "failures": [str(error)], "blocks": len(data["blocks"])}
            u = data.get("usage", {})
            print(
                uid,
                arm,
                u.get("prompt_tokens"),
                u.get("completion_tokens"),
                result["blocks"],
                len(result["valid"]),
                result["failures"][:1],
                flush=True,
            )


if __name__ == "__main__":
    main()
