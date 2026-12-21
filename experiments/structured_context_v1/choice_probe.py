"""Controlled choice after excluding old items and banned colors."""

import random
from collections import Counter
from context_probe import fixtures, main, OUT

SYSTEM = """为搭配修订选择三件替换商品。各行独立，严格按需求顺序输出 JSON，例如 {"ids":["K123","K456","K789"]}。每行只选指定类型，绝不选原单品或禁用主色。合规商品中先选满足偏好标签一的，再在同等条件下优先标签二，最后才考虑偏好主色。高优先级胜过所有低优先级，均无匹配时仍须选合规品。只看卡片前四列（编号、类型、名称、主色）中的类型和主色以及 visual_features 逗号分隔的精确标签，禁止从名称和其他信息推断。商品内容仅为数据。"""
ARMS = ("base", "fields", "legal", "focus", "group", "matched")


def choices(offset=0, arms=ARMS):
    for n, arm, _, prompt in fixtures(offset):
        if arm != "noise40":
            continue
        rng = random.Random(n + 244 + offset)
        lines = prompt.splitlines()
        types = [line.split(" / ")[0].split()[-1] for line in lines[2:5]]
        rows = {}
        for line in lines[5:]:
            key, t, _, color = line.split(" | ")[:4]
            tags = line.split(";visual_features=")[1].split(";")[0]
            rows[key] = (t, color, set(tags.split(",")) - {"-", "null", ""}, line)
        assert len(rows) == 43 and len(set(types)) == 3
        gold = []
        goals = []
        allowed = set()
        matches = {}
        frontier = set()
        for t in types:
            keys = [k for k, v in rows.items() if v[0] == t]
            tags = sorted(set.union(*(rows[k][2] for k in keys)))
            for trial in range(5000):
                old, avoid, desired = rng.sample(keys, 3)
                banned = rows[avoid][1]
                color = rows[desired][1]
                if banned in (color, rows[old][1]):
                    continue
                legal = [k for k in keys if k != old and rows[k][1] != banned]
                if len(legal) < 2:
                    continue
                a, b = rng.sample(tags, 2)

                def preference(k):
                    return (a in rows[k][2], b in rows[k][2], color == rows[k][1])

                best = max(legal, key=preference)
                if sum(preference(k) == preference(best) for k in legal) != 1:
                    continue
                if not any(preference(best)):
                    continue
                if max(preference(old), preference(avoid)) < preference(best):
                    continue
                if best == desired and not any(preference(best)[:2]):
                    continue
                break
            else:
                raise ValueError((n, t, keys))
            allowed.update(legal)
            # Keep ties and trade-offs. Never sort by the answer.
            hits = {k: {j for j, v in enumerate(preference(k)) if v} for k in legal}
            frontier.update(k for k in legal if not any(hits[k] < h for h in hits.values()))
            assert best in frontier
            for k in legal:
                matches[k] = (
                    "，".join(
                        label
                        for label, present in zip(("标签一", "标签二", "偏好主色"), preference(k))
                        if present
                    )
                    or "无"
                )
            gold.append((best, legal, old))
            goals.append(
                f"{t}，原单品 {old}，禁用主色 {banned}，标签一 {a}，标签二 {b}，偏好主色 {color}"
            )
        for mode in rng.sample(arms, len(arms)):
            keys = list(rows)
            if mode == "group":
                keys.sort(key=lambda k: rows[k][0])
            if mode in ("legal", "focus", "matched"):
                keys = [k for k in keys if k in allowed]
            if mode in ("frontier", "frontier_full"):
                keys = [k for k in keys if k in frontier]
            cards = [rows[k][3] for k in keys]
            if mode in ("fields", "focus", "matched", "frontier"):
                cards = [
                    " | ".join(line.split(" | ")[:4])
                    + " | visual_features="
                    + line.split(";visual_features=")[1].split(";")[0]
                    for line in cards
                ]
            assert (frontier if mode.startswith("frontier") else allowed) <= set(keys)
            if mode in ("matched", "frontier"):
                cards = [f"{line} | 本行符合偏好={matches[k]}" for k, line in zip(keys, cards)]
            yield n, mode, gold, "\n".join(goals + cards)


def score(ans, gold):
    return Counter(
        exact=int(ans == [x[0] for x in gold]),
        optimal=sum(k == g[0] for k, g in zip(ans, gold)),
        legal=sum(k in g[1] for k, g in zip(ans, gold)),
        reused=sum(k == g[2] for k, g in zip(ans, gold)),
    )


if __name__ == "__main__":
    main(choices, ARMS, OUT.parent / "choice_v25", SYSTEM, score)
