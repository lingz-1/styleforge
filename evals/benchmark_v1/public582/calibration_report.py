"""Audit overlap without displaying test prompts or using test labels."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
from statistics import mean
from calibration48 import dest, read, out, inputs, content_sha256, r
from evals.benchmark_v1.pilot import grade_report
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports

lock=read(dest/"protocol.json")
m=read(inputs()["manifest_path"])
assert m["sha256"]==lock["inputs"]
integrity=read(out/"formal_integrity_v1_1.json")
cases={c["case_id"]:c for c in m["cases"]}
records=[]
audit={}
for name in ("development","special"):
    source=Path.home()/"Downloads"/("public582_"+name+"_draft.json")
    if source.exists():
        data=read(source)
        pack=read(out/(name+"_fashionclip.json"))
        answers=data["answers"]
        audit[name]=dict(matches_original_version=data["version"]==pack["version"],
                         records=len(answers),overall=sum(bool(a.get("label")) for a in answers.values()),
                         checks=sum(bool(a.get("checks")) for a in answers.values()),
                         dimensions=sum(bool(a.get("dims")) for a in answers.values()),
                         comments=sum(bool(a.get("note")) for a in answers.values()))
source=read(out/"manifest.json")
assert source["sha256"]==lock["source"]
for level in ("opening","conversation_and_items","with_context"):
    buckets=defaultdict(list)
    for c in source["cases"]:
        fields=[c["conversation"]["initial_user_message"].strip()]
        if level!="opening":
            fields=[c["task_type"],c["conversation"],{k:v for k,v in c["execution_input"].items()
                    if k!="current_outfit_id"},c["environment"]["closet_snapshot_id"]]
        if level=="with_context":
            fields.append({k:v for k,v in (c["scenario"].get("context") or {}).items() if k!="context_fixture_id"})
        buckets[content_sha256(fields)].append(c)
    groups=[g for g in buckets.values() if len({c["split"] for c in g})>1]
    audit[level]=dict(groups=len(groups),locked_cases=sum(c["split"]=="locked_test" for g in groups for c in g),
                      members=[[c["case_id"] for c in g] for g in groups])
r.save(dest/"audit.json",audit)
if "--audit" in r.sys.argv:
    print({k:{a:b for a,b in v.items() if a!="members"} for k,v in audit.items()})
    raise SystemExit()

for split in ("calibration","development"):
    for lane in ("shared","boundary"):
        ids=[key for key in lock[split] if lock["lanes"][key]==lane]
        if not ids:
            continue
        executions,judges=[],[]
        for key in ids:
            path=dest/"calibration"
            x=read(path/(key+".json"))
            j=read(path/(key+".judge.json"))
            assert x["selected_case_ids"]==[key] and x["preflight"]["vision_cache_sha256"]==lock["vision"]
            assert j["source_report_sha256"]==x["sha256"] and j["protocol"]["evidence_profile"]==lock["profile"]
            assert j["results"][0]["status"]=="completed"
            executions.append(x)
            judges.extend(j["results"])
        merged=merge_reports(executions)
        full=r.judge._report(merged,m,judges,r.PROFILE)
        grades=grade_report.grade_report(merged,full,**inputs())
        r.save(dest/(split+"_"+lane+"_grades.json"),grades)
        for g in grades["grades"]:
            q=g["task_quality"]
            rows=dict(key=g["case_id"],split=split,lane=lane,task=g["task_type"],endpoint=g["terminal_status"],
                      mode=g["success_mode"],
                      business=g.get("business_task_success", g.get("business_response_success")),
                      strict=g["strict_task_success"],
                      quality=q.get("task_dimension_pass"),complete=g["fully_graded"],route=g["route_pass"],
                      tools=g["tool_execution_success"],state=g["state_consistency"]["status"],
                      failed=" / ".join(a["code"] for a in g["assertions"] if a["status"]=="fail"),
                      low=" / ".join(k for k,v in g["blind_judge"]["dimension_scores"].items() if v<6))
            for k in ("mean_at_3","candidate_success_at_3","slate_success_at_3"):
                rows[k]=q.get(k) if q.get("three_outfit_metrics_applicable") else None
            records.append(rows)
assert len(records)==len({r["key"] for r in records})==66
with (dest/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=records[0])
    w.writeheader()
    w.writerows(records)
lines=["# StyleForge 校准执行报告","","本页包含自动评分，请在独立人工评价完成后查看。未执行 144 条锁定测试。",
       "", "配置为 "+lock["configured_model"]+"，生成与裁判同源。裁判版本 "+lock["judge"]["prompt_version"]+
       "。使用当前运行时协议。业务任务成功要求有实际响应且结果合理；非交付说明还须通过盲评任务质量门槛，明确的技术错误只计为有响应。严格成功保留硬断言，质量要求适用产品维度均达到 6/10。",
       "", "|样本|条数|业务任务成功|严格成功|质量达标|至少一套|三套全部|Mean@3|",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
def table(name,rows):
    values=[]
    for key in ("business","strict","quality","candidate_success_at_3","slate_success_at_3"):
        flags=[i[key] for i in rows if type(i[key]) is bool]
        values.append(f"{sum(flags)}/{len(flags)}" if flags else "—")
    scores=[i["mean_at_3"] for i in rows if i["mean_at_3"] is not None]
    lines.append("|"+"|".join([name,str(len(rows)),*values,f"{mean(scores):.2f}" if scores else "—"])+"|")

selected=[i for i in records if i["split"]=="calibration"]
table("校准集",selected)
for task,name in dict(outfit_recommend="搭配推荐",outfit_modify="搭配修改",item_advice="单品造型",
                      style_advice="风格建议",wardrobe_compatibility="购前评估",wardrobe_gap="衣橱缺口").items():
    table(name,[i for i in selected if i["task"]==task])
table("开发复评（单列）",[i for i in records if i["split"]=="development"])
lines.extend(["",f"校准集完整判分 {sum(i['complete'] for i in selected)}/48，交付分布 "+
              str(dict(Counter(i["mode"] or i["endpoint"] for i in selected)))+"。",
              "", "## 数据与口径限制", "",
              "场景族和对照组 ID 未跨集。240 条用例仅有 "
              f"{integrity['distinct_initial_messages']} 种不同开场白；{integrity['opening_text_collisions']['groups']} 组开场白相同，"
              f"涉及 {len(integrity['opening_text_collisions']['locked_cases'])} 条锁定样本。进一步核对初始任务状态、已披露约束、"
              f"当前搭配及后续交互后，规范化案例编号的完整首轮输入碰撞为 {integrity['exact_first_turn_input_collisions']['groups']} 组，"
              f"完整多轮输入碰撞为 {integrity['exact_full_trajectory_input_collisions']['groups']} 组。未发现可直接复用的完整重复题，"
              "保留原分组；报告不得声称 240 条开场语义独立。",
              "", "开发复评按原 240 条清单执行。I009 在开发修订版中允许相似替代，但原始清单要求追问或说明不可行。需独立复核，不回改本次结果。",
              "", "旧版说明中的质量硬门槛与现有运行时有差异。本次未混入旧分数。人工一致性尚未计算，不能据此得出正式质量结论。"])
(dest/"report.md").write_text("\n".join(lines),encoding="utf8")
print("\n".join(lines))
