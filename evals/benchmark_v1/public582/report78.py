"""Build read-only summaries from the isolated 78-case run."""
from collections import Counter
import csv
from statistics import mean

from regression78 import dest, paths, read, save, judge, PROFILE, sys
from evals.benchmark_v1.pilot import grade_report
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports

labels = dict(development="六类开发集", special="场景专项", weather="真实活动专项",
              outfit_recommend="搭配推荐", outfit_modify="搭配修改", style_advice="风格建议",
              item_advice="单品造型", wardrobe_compatibility="购前评估", wardrobe_gap="衣橱缺口")
lock = read(dest / "protocol.json")
partial = "--partial" in sys.argv
output = dest / ("progress" if partial else "results")
output.mkdir(exist_ok=True)
rows = []
notes = []
pending = []
for scope, keys in lock["cases"].items():
    kw = paths(scope)
    manifest = read(kw["manifest_path"])
    cases = {c["case_id"]: c for c in manifest["cases"]}
    assert [manifest["sha256"], read(kw["artifacts_path"])["sha256"]] == lock["inputs"][scope]
    for lane in ("shared", "boundary"):
        runs, judges = [], []
        for key in keys:
            if lock["lanes"][key] != lane:
                continue
            path = dest / scope / (key+".json")
            jp = dest / scope / (key+".judge.json")
            if not path.exists():
                pending.append((key, "缺执行记录"))
                continue
            x = read(path)
            assert x["preflight"]["vision_cache_sha256"] == lock["vision"]
            assert x["selected_case_ids"] == [key] and x["manifest_sha256"] == manifest["sha256"]
            if x["results"][0]["execution_status"] != "completed":
                pending.append((key, "执行错误"))
                continue
            if not jp.exists() or read(jp)["results"][0]["status"] != "completed":
                pending.append((key, "缺有效盲评"))
                continue
            j = read(jp)
            assert j["source_report_sha256"] == x["sha256"] and j["protocol"]["evidence_profile"] == PROFILE
            runs.append(x)
            judges.extend(j["results"])
        if not runs:
            continue
        merged = merge_reports(runs)
        combined = judge._report(merged, manifest, judges, PROFILE)
        grades = grade_report.grade_report(merged, combined, **kw)
        assert grades["judge_status"] == "complete"
        save(output / f"{scope}_{lane}_grades.json", grades)
        for g, j, execution in zip(grades["grades"], judges, merged["results"], strict=True):
            key = g["case_id"]
            assert key == j["case_id"] == execution["case_id"]
            case = cases[key]
            q = g["task_quality"]
            triple = q.get("three_outfit_metrics_applicable") is True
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
            low = [f"{k} {v}" for k,v in dims.items() if v < lock["dimension"]]
            payload = execution["turns"][-1]["assistant_payload"]
            result = payload.get("result") or {}
            message = result.get("message") or payload.get("message") or payload.get("content") or ""
            request = case["conversation"]["initial_user_message"]
            row = dict(scope=scope, case_id=key, lane=lane, task=case["task_type"], interaction=case["interaction_type"],
                       complexity=case["complexity"], turns=len(execution["turns"]), route=g["route_pass"],
                       tools=g["tool_execution_success"], state=g["state_consistency"]["status"],
                       terminal=g["terminal_status"], mode=g["success_mode"],
                       business=g.get("business_task_success", g.get("business_response_success")),
                       strict=g["strict_task_success"], fully_graded=g["fully_graded"],
                       quality=q.get("task_dimension_pass") if dims else None, triple=triple,
                       planned_triple=case["output_contract"].get("three_outfit_metrics_applicable",False),
                       dimensions=dims,
                       candidate=q.get("candidate_success_at_3") if triple else None,
                       slate=q.get("slate_success_at_3") if triple else None,
                       mean3=q.get("mean_at_3") if triple else None, missing=q.get("missing_candidate_count") if triple else None,
                       failures=" / ".join(failures), low=" / ".join(low), request=request, message=str(message)[:450])
            row["joint"] = row["strict"] is True and row["quality"] is True
            rows.append(row)
            if row["strict"] is not True or row["business"] is not True or low or failures or row["candidate"] is False:
                exchange = []
                for turn in execution["turns"]:
                    reply = turn["assistant_payload"]
                    text = (reply.get("result") or {}).get("message") or reply.get("message") or reply.get("content") or ""
                    exchange.extend(["- 用户　" + str(turn.get("user_message") or ""), "- 系统　" + str(text or reply.get("status"))[:450]])
                notes.extend([f"### {key} · {labels[row['task']]}", "",
                              f"业务 {row['business']}，严格 {row['strict']}，交付 {row['mode'] or row['terminal']}。",
                              "", *exchange, "", f"检查项 {row['failures'] or '无失败'}，低分项 {row['low'] or '无'}。"])
                if triple:
                    notes.append(f"- 三套分数 {q.get('candidate_quality_scores',[])}，未交付 {row['missing']} 套。")
                for a in j["judge"]["assertions"]:
                    if a["code"] in failures:
                        notes.append("- " + a.get("evidence",""))
                for d in j["judge"]["quality_dimensions"]:
                    if d["score"] < lock["dimension"]:
                        notes.append("- " + d["name"] + " " + str(d.get("reason") or d.get("evidence") or ""))
                notes.append("")

assert len(rows) + len(pending) == 78
if not rows:
    raise SystemExit("No graded results")
with (output/"cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
save(output/"cases.json", rows)
lines = ["# StyleForge 第四阶段开发回归", "",
         f"计划 78 条，完成执行和盲评 {len(rows)} 条，未取得完整结果 {len(pending)} 条。仅作开发回归，不用于锁定集结论。",
         "", "开发集含 46 条共享衣橱和 2 条小衣橱边界用例。两组专项均为搭配推荐。活动组 6 条覆盖 5 个活动，使用活动网页摘要和模拟天气或预报范围外状态。",
         "", "业务判定可接受符合协议且说明局限的降级。严格判定保留原始约束检查。两项都可能接受预设的合理追问。质量要求各适用产品维度至少 6/10，不含单列的降级解释维度，追问可能只评解释质量。双达标指严格和质量同时通过，作为附加描述指标。",
         "", "仅适用三套的任务统计单套至少 60 分且硬约束通过的情况，Mean@3 对缺少的位置计零。降级列统计业务成功且交付方式为 explained_fallback 的条数。分母为有对应判定的样本。",
         "", "只有真实活动组启用了 event_weather_v2，主裁判和逐套裁判共享活动及天气快照。其他两组沿用各自冻结输入。跨组汇总仅描述本轮样本，不用于归因。每例仅运行一次。",
         "", "|分组|完成|业务|严格|质量|双达标|成功降级|至少一套|全部三套|Mean@3|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

def rate(group, field):
    vals = [r[field] for r in group if type(r[field]) is bool]
    return f"{sum(vals)}/{len(vals)}" if vals else "—"

def tab(name, group):
    if not group:
        return
    scores = [r["mean3"] for r in group if r["mean3"] is not None]
    fallback = sum(r["business"] is True and r["mode"] == "explained_fallback" for r in group)
    data = [name, len(group), rate(group,"business"), rate(group,"strict"),rate(group,"quality"),rate(group,"joint"),fallback,
            rate(group,"candidate"), rate(group,"slate"), f"{mean(scores):.2f}" if scores else "—"]
    lines.append("|" + "|".join(map(str,data)) + "|")

for s in lock["cases"]:
    group = [r for r in rows if r["scope"] == s]
    tab(labels[s], group)
    if s=="development":
        for task in sorted(set(r["task"] for r in group)):
            tab("开发 · " + labels[task], [r for r in group if r["task"] == task])
tab("合计（按用例）", rows)
interaction_names = dict(single_turn="单轮",multi_turn="多轮",business_resume="业务恢复",edge_case="边界")
for key, name in interaction_names.items():
    tab("开发 · "+name,[r for r in rows if r["scope"]=="development" and r["interaction"]==key])
for key in sorted(set(r["complexity"] for r in rows)):
    tab("难度 · "+str(key),[r for r in rows if r["complexity"]==key])
excluded = [r["case_id"] for r in rows if r["planned_triple"] and not r["triple"]]
lines.extend(["", "## 三套指标分母", "",
              f"计划三套 {sum(r['planned_triple'] for r in rows)} 条，实际适用 {sum(r['triple'] for r in rows)} 条。"
              f"未进入三套评分的原定用例有 {'、'.join(excluded) or '无'}。这些用例仍纳入业务与严格判定。",
              "", "|分组|完整交付且业务成功|降级且业务成功|允许不出搭配且业务成功|静态分母下至少一套达标|",
              "|---|---:|---:|---:|---:|"])
for scope in lock["cases"]:
    group = [r for r in rows if r["scope"]==scope]
    if not group:
        continue
    modes = Counter(r['mode'] for r in group if r['business'])
    lines.append(f"|{labels[scope]}|{modes['complete_delivery']}|{modes['explained_fallback']}|{modes['allowed_non_output']}|"
                 f"{sum(r['candidate'] is True for r in group if r['planned_triple'])}/{sum(r['planned_triple'] for r in group)}|")
lines.extend(["", "## 执行检查", "", f"路由一致 {rate(rows,'route')}，工具执行成功 {rate(rows,'tools')}。",
              "", f"本轮共 {sum(r['turns'] for r in rows)} 轮。完整判分 {sum(r['fully_graded'] for r in rows)}/{len(rows)}。"
              "模拟对话未闭合且已明确判负的用例仍按失败计入，未使用成功样本填补。",
              "", "未完整判分的用例 " + ("、".join(r["case_id"] for r in rows if not r["fully_graded"]) or "无") + "。",
              "", "交付方式 " + str(dict(Counter(r['mode'] or r['terminal'] for r in rows))),
              "", "状态一致性 " + str(dict(Counter(r["state"] for r in rows))),
              "", "未通过的检查项可重叠，同一条可能出现多项。", ""])
for issue,count in Counter(i for r in rows for i in r["failures"].split(" / ") if i).most_common():
    lines.append(f"- {issue} × {count}")
if pending:
    lines.extend(["","## 未完成", "", *[f"- {key} {reason}" for key,reason in pending]])
lines.extend(["", "## 未通过或有低分的用例", "", *notes])
(output/"report.md").write_text("\n".join(lines),encoding="utf8")
print("\n".join(lines[:27]))
