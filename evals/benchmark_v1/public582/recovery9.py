"""Preselected failures and related controls from the phase-four development set."""
from concurrent.futures import ProcessPoolExecutor

import regression78 as runner
from evals.benchmark_v1.pilot import grade_report
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports

source = runner.dest
runner.dest = source.parent / "recovery9_02"
keys = ["FORMAL-"+i for i in ("R036","M029","I021","R021","R027","M014","M026","I015","I018")]


def main():
    original = runner.read(source / "protocol.json")
    frozen = runner.freeze()
    for field in ("vision","judge","profile","quality","dimension","missing","inputs","lanes"):
        assert original[field] == frozen[field]
    folder = runner.dest / "development"
    runner.save(runner.dest / "selection.json", keys)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(runner.work, "development", key, frozen["lanes"][key]) for key in keys]
        for key,job in zip(keys,jobs):
            print("RESULT",key,job.result(),flush=True)
    assert runner.freeze() == frozen
    kw = runner.paths("development")
    manifest = runner.read(kw["manifest_path"])
    by_id = {}
    for lane in ("boundary", "shared"):
        subset = [k for k in keys if frozen["lanes"][k] == lane]
        if not subset:
            continue
        merged = merge_reports([runner.read(folder / (k+".json")) for k in subset])
        judges = []
        for k, digest in zip(subset, merged["source_report_sha256s"], strict=True):
            report = runner.read(folder / (k+".judge.json"))
            assert report["source_report_sha256"] == digest
            judges.extend(report["results"])
        combined = runner.judge._report(merged, manifest, judges, runner.PROFILE)
        result = grade_report.grade_report(merged, combined, **kw)
        runner.save(runner.dest / (lane+"_grades.json"), result)
        by_id.update({r["case_id"]:r for r in result["grades"]})
    old = {r["case_id"]:r for r in runner.read(source/"results/cases.json")}
    lines = ["# 第四阶段修复复测", "", "原失败 3 条，关联对照 6 条。每例重新运行一次，原始记录另存。质量列衡量适用维度，追问可能只评价解释。", "",
             "|用例|原严格|现严格|原质量|现质量|终态|交付方式|完整判分|",
             "|---|---|---|---|---|---|---|---|"]
    for key in keys:
        g = by_id[key]
        vals = [key,old[key]["strict"],g["strict_task_success"],old[key]["quality"],
                g["task_quality"]["task_dimension_pass"],g["terminal_status"],g["success_mode"],g["fully_graded"]]
        lines.append("|"+"|".join(map(str,vals))+"|")
    (runner.dest/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
