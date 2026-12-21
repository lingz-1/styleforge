"""Compare indexed revision contexts with identical cards. Only execute is paid."""

import argparse
from collections import Counter
from dataclasses import asdict
from revision_pairs import (
    cases,
    build,
    validate,
    OUT,
    Settings,
    llm_client_from_settings,
    save,
    read,
    digest,
    ToolUseBlock,
    restore_tool_ids,
    expand_card_references,
)
from styleforge.services.revision_evidence import revision_links
from styleforge.agentic.context.structured_context import measure

PREVIOUS = OUT.parent / "revision_v27"
ROOT = OUT.parent / "revision_v30"


def cached(name, key, field="digest"):
    for root in (PREVIOUS, OUT.parent / "revision_v28", OUT.parent / "revision_v29"):
        old = root / name
        if old.exists() and read(old)[field] == key:
            return old
    return ROOT / name


def cohort(extra=False):
    freq = Counter()
    for uid, s, feedback in cases():
        freq[uid] += 1
        ordinal = 2 if uid in {"SC-WX-017", "SC-WX-015"} else 1
        if freq[uid] == (3 - ordinal if extra else ordinal):
            yield ("extra_" + uid if extra else uid), s, feedback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "execute", "summary"))
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    client = None
    if args.stage == "execute":
        client = llm_client_from_settings(Settings.from_env())
        assert client
        client.max_retries = 0
        ROOT.mkdir(exist_ok=True)
    counts = Counter()
    hits = Counter()
    scores = {"full": Counter(), "compact": Counter()}
    for uid, s, feedback in cohort(args.extra):
        if counts["tasks"] >= args.limit:
            break
        counts["tasks"] += 1
        if args.worker is not None and (counts["tasks"] - 1) % 4 != args.worker:
            continue
        cards = s["environment_facts"].request_candidates
        targets = s["batch_revision_context"]["targets"]
        links = revision_links(targets, cards)
        counts["slots"] += sum(len(t["replacements"]) for t in targets)
        counts["linked"] += len({(link.target, link.slot) for link in links if link.references})
        counts["aspects"] += len(links)
        counts["cards"] += len(cards)
        counts["cited"] += sum(bool(link.references) for link in links)
        for link in links:
            if link.references:
                hits[link.aspect] += 1
            for key, source, term in link.references:
                item = next(i for i in cards if i.item_id == key)
                assert key not in targets[link.target - 1]["item_ids"]
                if source == "描述节选":
                    assert term[1:-1] in " ".join(item.description.split())
                    counts["tail_refs"] += 1
        _, raw = build(s, "off")
        a, full = build(s, "revision_evidence")
        b, compact = build(s, "revision_evidence_table")
        assert "修订证据索引" in full.runtime_context
        assert compact.catalog_table and set(compact.item_aliases.values()) == {
            i.item_id for i in cards
        }
        hint = compact.runtime_context.split("\n", 1)[0] + "\n"
        assert expand_card_references(compact).replace(hint, "", 1) == full.model_user_message
        assert full.tools == compact.tools and full.system_text == compact.system_text
        assert all(f in full.model_user_message for f in feedback)
        for name, bundle in (("raw", raw), ("full", full), ("compact", compact)):
            counts[name] += measure(bundle, "")["total"]
            counts["max_" + name] = max(
                counts["max_" + name], len(bundle.system_text) + len(bundle.model_user_message)
            )
        if args.stage == "check":
            if args.extra:
                for arm, bundle in (("full", full), ("compact", compact)):
                    name = f"{uid.removeprefix('extra_')}_{arm}.json"
                    prior = cached(name, digest(bundle))
                    assert not prior.exists() or read(prior)["digest"] != digest(bundle), uid
                continue
            _, previous = build(s, "catalog_table")
            record = read(OUT.parent / "revision_v23" / f"{uid}_A.json")
            assert record["digest"] == digest(previous)
            blocks = [ToolUseBlock(**r) for r in record["blocks"]]
            original = restore_tool_ids(blocks, previous.item_aliases)
            decoded = restore_tool_ids(blocks, compact.item_aliases)
            assert original == decoded
            first = validate(a, s, original)
            second = validate(b, s, decoded)
            assert first == second
            counts["replayed"] += len(first[1])
            continue
        pair = [("full", a, full), ("compact", b, compact)]
        for arm, h, bundle in pair[:: 1 if counts["tasks"] % 2 else -1]:
            path = cached(f"{uid}_{arm}.json", digest(bundle))
            if client and not path.exists():
                _, blocks, u = client.chat_tools(
                    system=bundle.system_text,
                    user=bundle.model_user_message,
                    tools=bundle.tools,
                    tool_choice="required",
                )
                save(
                    path,
                    dict(
                        digest=digest(bundle), usage=asdict(u), blocks=[asdict(x) for x in blocks]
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
            stats, outfits = validate(h, s, blocks)
            stats.update(
                prompt=data["usage"]["prompt_tokens"], completion=data["usage"]["completion_tokens"]
            )
            stats["selected_links"] = sum(
                any(k in outfits.get(link.target - 1, ()) for k, _, _ in link.references)
                for link in links
            )
            scores[arm].update(stats)
    print(counts, hits, scores)


if __name__ == "__main__":
    main()
