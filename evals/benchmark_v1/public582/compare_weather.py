"""Separate the effect of changing the evidence from regenerating outfits."""
from statistics import mean
from build import out, read
from rescore_weather import directory, PROFILE, _event_facts

before, after = (read(out / name) for name in ("slate.json", "weather.json"))
artifacts = read(out / "weather_artifacts.json")
assert before["artifacts_sha256"] == after["artifacts_sha256"] == artifacts["sha256"]
folder = directory(after)
lines = [
    "# 活动与天气证据对照",
    "",
    "同一衣柜 582 件，6 条开发用例涉及 5 个活动。活动资料为网页摘要，天气为模拟快照或超出预报范围。",
    "每条固定三个位置，缺少的方案按零分计。中间列只重评旧搭配，逐套裁判获得与主裁判相同的活动和天气资料。"
    "末列使用相同证据重新生成、审核和评分。每组只跑一次，差值含模型波动。",
    "",
    "|用例|旧套数|旧评分 Mean@3|原搭配重评 Mean@3|新套数|新搭配 Mean@3|",
    "|---|---:|---:|---:|---:|---:|",
]
rows = []
for case in after["cases"]:
    key = case["case_id"]
    old = read(directory(before) / (key + ".json"))
    rescore = read(folder / (key + ".prior-rescore.json"))
    assert rescore["source_sha256"] == old["sha256"]
    assert rescore["evidence"] == _event_facts(case, artifacts)[0]
    def candidates(path):
        report = read(path / f"{key}.{PROFILE}.judge.json")
        assert report["source_report_sha256"] == read(path / (key + ".json"))["sha256"]
        return report["results"][0]["judge"]["candidate_quality"]
    a, b, c = candidates(directory(before)), rescore["candidate_quality"], candidates(folder)
    assert [x["item_ids"] for x in a] == [x["item_ids"] for x in b]
    def score(items):
        return round(sum(x["overall"] for x in items) / 3, 2)
    rows.append((len(a), score(a), score(b), len(c), score(c)))
    lines.append(f"|{key}|" + "|".join(map(str, rows[-1])) + "|")
summary = [sum(col) if i in (0, 3) else round(mean(col), 2) for i, col in enumerate(zip(*rows))]
lines.append("|套数合计 / 平均分|" + "|".join(map(str, summary)) + "|")
(folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
print("\n".join(lines[-7:]))
