"""Aggregate the frozen locked split without reviewing individual outputs."""
from collections import Counter
import csv
import math
from statistics import mean
import sys

from build import read, out
from evals.benchmark_v1.pilot import grade_report
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports
import regression78 as r

dest = out / "locked144_01"
protocol = read(dest / "protocol.json")
manifest = read(dest / "locked.json")
artifacts = read(dest / "locked_artifacts.json")
assert protocol["inputs"] == manifest["sha256"]
assert protocol["artifacts"] == artifacts["sha256"]
cases = {c["case_id"]: c for c in manifest["cases"]}
partial = "--partial" in sys.argv
output = dest / ("partial" if partial else "results")
output.mkdir(exist_ok=True)


def wilson(successes, total, z=1.959963984540054):
    if not total:
        return None
    p = successes / total
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    denom = 1 + z * z / total
    return [round((p + z * z / (2 * total) - spread) / denom * 100, 1),
            round((p + z * z / (2 * total) + spread) / denom * 100, 1)]


all_rows = []
pending = []
grades_by_lane = {}
for lane in ("shared", "boundary"):
    runs, judges = [], []
    for key, case_lane in protocol["lanes"].items():
        if case_lane != lane:
            continue
        path, judged = dest / "locked" / (key + ".json"), dest / "locked" / (key + ".judge.json")
        if not path.exists():
            pending.append((key, "缺执行记录"))
            continue
        x = read(path)
        assert x["manifest_sha256"] == manifest["sha256"]
        assert x["selected_case_ids"] == [key]
        assert x["preflight"]["vision_cache_sha256"] == protocol["vision"]
        if x["results"][0]["execution_status"] != "completed":
            pending.append((key, "执行失败"))
            continue
        if not judged.exists():
            pending.append((key, "缺盲评记录"))
            continue
        y = read(judged)
        assert y["source_report_sha256"] == x["sha256"]
        assert y["protocol"]["evidence_profile"] == protocol["profile"]
        if y["results"][0]["status"] != "completed":
            pending.append((key, "盲评失败"))
            continue
        runs.append(x)
        judges.extend(y["results"])
    if not runs:
        continue
    if len(runs) != sum(1 for v in protocol["lanes"].values() if v == lane):
        continue
    merged = merge_reports(runs)
    combined = r.judge._report(merged, manifest, judges, protocol["profile"])
    graded = grade_report.grade_report(
        merged, combined, manifest_path=dest / "locked.json",
        artifacts_path=dest / "locked_artifacts.json",
    )
    assert graded["judge_status"] == "complete"
    grades_by_lane[lane] = graded
    for g, j, execution in zip(graded["grades"], judges, merged["results"], strict=True):
        key = g["case_id"]
        assert key == j["case_id"] == execution["case_id"]
        assert j["judge"]["input_sha256"] == r.judge.blind_input_fingerprint(
            r.judge.project(r.judge.build_blind_judge_input(cases[key], artifacts, execution), protocol["profile"])
        )
        q = g["task_quality"]
        triple = q.get("three_outfit_metrics_applicable") is True
        planned = cases[key]["output_contract"].get("three_outfit_metrics_applicable", False)
        dims = g["blind_judge"]["dimension_scores"]
        failures = [a["code"] for a in g["assertions"] if a["status"] == "fail"]
        for field in ("route_pass", "allowed_outcome_pass", "tool_execution_success"):
            if g.get(field) is False:
                failures.append(field)
        if g["state_consistency"]["status"] == "fail":
            failures.append("state_consistency")
        if g["simulation_incomplete"]:
            failures.append("simulation_incomplete")
        if g["intermediate_failure_count"]:
            failures.append("intermediate_failure")
        row = dict(
            case_id=key, task=g["task_type"], interaction=cases[key]["interaction_type"],
            complexity=cases[key]["complexity"], turns=len(execution["turns"]),
            route=g["route_pass"], tools=g["tool_execution_success"], state=g["state_consistency"]["status"],
            terminal=g["terminal_status"], mode=g["success_mode"],
            business=g.get("business_task_success", g.get("business_response_success")),
            strict=g["strict_task_success"],
            quality=q.get("task_dimension_pass") if dims else None,
            joint=g["strict_task_success"] is True and q.get("task_dimension_pass") is True,
            fully_graded=g["fully_graded"], triple=triple, planned_triple=planned,
            candidate=q.get("candidate_success_at_3") if triple else None,
            slate=q.get("slate_success_at_3") if triple else None,
            mean3=q.get("mean_at_3") if triple else None,
            missing=q.get("missing_candidate_count") if triple else None,
            failures=" / ".join(failures),
            low=" / ".join(k for k, v in dims.items() if v < protocol["judge"]["task_dimension_pass_threshold"]),
            dimensions=dims,
        )
        all_rows.append(row)

assert len(all_rows) + len(pending) == 144
if partial and pending:
    print(f"completed {len(all_rows)}/144")
    raise SystemExit(0)
assert len(all_rows) == 144
order = manifest["cases"]
all_rows.sort(key=lambda row: [case["case_id"] for case in order].index(row["case_id"]))
with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
    fields = [k for k in all_rows[0] if k != "dimensions"]
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(all_rows)


def rate(rows, field):
    flags = [row[field] for row in rows if type(row[field]) is bool]
    return (sum(flags), len(flags))


def pct(rows, field):
    hit, total = rate(rows, field)
    return f"{hit}/{total} ({hit / total * 100:.2f}%)" if total else "—"


labels = dict(
    outfit_recommend="搭配推荐", outfit_modify="搭配修改", style_advice="风格建议",
    item_advice="单品造型", wardrobe_compatibility="购前评估", wardrobe_gap="衣橱缺口",
)
lines = [
    "# 锁定测试集自动评审", "",
    "性质：系统输出已按冻结代码运行；本表是 Judge v12 的自动评分，不是经人工一致性验证后的最终研究结论。",
    "", f"样本：144 条锁定用例；当前取得完整执行和盲评 {len(all_rows)} 条。模型 {protocol['configured_model']}，"
    f"Judge {protocol['judge']['prompt_version']}，温度 {protocol['judge']['temperature']}，逐套参考线 "
    f"{protocol['judge']['outfit_quality_threshold']}，任务维度参考线 {protocol['judge']['task_dimension_pass_threshold']}/10。",
    "", "业务任务成功要求有实际响应且合理：非交付的限制/降级说明须通过适用输出合理性与盲评任务质量门槛；明确的技术错误只计为有响应，不算业务成功。严格成功与质量分另记。",
    "", "|任务|条数|业务任务成功|严格成功|质量达标|双达标|至少一套|全部三套|Mean@3|",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]


def table(name, rows):
    triples = [r for r in rows if r["triple"]]
    scores = [r["mean3"] for r in triples if r["mean3"] is not None]
    lines.append("|" + "|".join([
        name, str(len(rows)), pct(rows, "business"), pct(rows, "strict"), pct(rows, "quality"),
        pct(rows, "joint"), pct(rows, "candidate"), pct(rows, "slate"),
        f"{mean(scores):.2f}" if scores else "—",
    ]) + "|")


table("合计", all_rows)
for task in labels:
    group = [row for row in all_rows if row["task"] == task]
    if group:
        table(labels[task], group)

lines.extend(["", "## 可靠性", "", "|指标|结果|95% Wilson 区间或说明|", "|---|---:|---|"])
for field, name in (("business", "业务任务成功"), ("strict", "严格成功"), ("quality", "质量达标"),
                    ("joint", "严格与质量同时达标"), ("candidate", "至少一套质量达标"),
                    ("slate", "三套全部质量达标")):
    hit, total = rate(all_rows, field)
    interval = wilson(hit, total)
    span = f"{interval[0]}%–{interval[1]}%" if interval else "无适用分母"
    lines.append(f"|{name}|{hit}/{total} ({hit / total * 100:.2f}%)|{span}|")

planned = sum(row["planned_triple"] for row in all_rows)
triple = sum(row["triple"] for row in all_rows)
lines.extend([
    "", f"原定三套指标适用 {planned} 条，实际进入评分 {triple} 条。未进入者仍计入业务与严格成功率。",
    "", f"共 {sum(row['turns'] for row in all_rows)} 轮交互；完整判分 {sum(row['fully_graded'] for row in all_rows)}/144。",
    "", f"路由一致 {pct(all_rows, 'route')}，工具执行成功 {pct(all_rows, 'tools')}，"
    f"状态一致 {sum(row['state'] == 'pass' for row in all_rows)}/144。",
    "", "交付方式：" + str(dict(Counter(row["mode"] or row["terminal"] for row in all_rows))),
    "", "|检查项|出现次数|", "|---|---:|",
])
for issue, count in Counter(x for row in all_rows for x in row["failures"].split(" / ") if x).most_common():
    lines.append(f"|{issue}|{count}|")
lines.extend([
    "", "## 口径与边界", "",
    "- 这是当前正式清单上的锁定集自动结果；Judge v12 尚未完成独立人工校准，不能宣称人工一致性或正式质量结论。",
    "- 生成模型与 Judge 同源，自动分数存在同源偏差风险。",
])
(output / "report.md").write_text("\n".join(lines), encoding="utf8")
print("\n".join(lines[:26]))
