"""Compare identical request sequences without publishing text, user IDs or credentials."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def group_metrics(rows, key):
    labeled = [r for r in rows if r["truth"]]
    values = [r[key][:10] if key != "combined" else (r["exact"] + r["similar"])[:10]
              for r in labeled]
    hits = [len(set(ids).intersection(row["truth"]))
            for ids, row in zip(values, labeled, strict=True)]
    returned = sum(map(len, values))
    return {
        "hit_queries": sum(x > 0 for x in hits),
        "hit10": mean(x > 0 for x in hits),
        "p10": mean(hits) / 10,
        "recall10": mean(n / len(r["truth"]) for n, r in zip(hits, labeled, strict=True)),
        "returned": returned,
        "matching": sum(hits),
        "micro_precision": sum(hits) / returned if returned else None,
    }


def run_metrics(folder):
    summary = read(folder / "summary.json")
    path = folder / "samples.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != sum(level["requests"] for level in summary["levels"]):
        raise ValueError("Incomplete sample file")
    if any(r["error"] or r["cross_user_ids"] or not r["encoded"] for r in rows):
        raise ValueError("Invalid request, owner scope or missing real encoding")
    signature = [
        (r["concurrency"], r["index"], r["user"], r["zh"], r["truth"]) for r in rows
    ]
    first = [r for r in rows if r["concurrency"] == 1 and r["index"] < summary["queries"]]
    if len({r["zh"] for r in first}) != summary["queries"]:
        raise ValueError("Invalid query set")
    stable = {
        (r["zh"], r["user"]): r["truth"] for r in rows
    }
    if any(stable[r["zh"], r["user"]] != r["truth"] for r in rows):
        raise ValueError("Inconsistent proxy reference")
    report = {
        "start_utc": summary["utc"],
        "sample_sha256": digest(path),
        "requests": len(rows),
        "distinct_queries": len(first),
        "labeled": sum(bool(r["truth"]) for r in first),
        "empty_truth_with_exact": sum(not r["truth"] and bool(r["exact"]) for r in first),
        "exact": group_metrics(first, "exact"),
        "combined": group_metrics(first, "combined"),
        "levels": [{
            k: round(v, 4) if isinstance(v, float) else v for k, v in level.items()
            if k in {
                "concurrency", "requests", "errors", "cross_user_requests", "encoded_requests",
                "requests_per_second", "latency_ms_p50", "latency_ms_p95", "connect_ms_p95",
                "list_ms_p95", "lookup_ms_p95", "batched_requests", "wait_ms_p95",
            }
        } for level in summary["levels"]],
        "pool": summary.get("database_pool"),
    }
    return report, (summary["inputs"], summary["threads"], signature)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--memory", type=Path, nargs="*", default=[])
    parser.add_argument("--legacy", type=Path, nargs="*", default=[])
    parser.add_argument("--workflow", type=Path, nargs="*", default=[])
    parser.add_argument("--synthetic-control", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before, reference = run_metrics(args.before)
    after, measured = run_metrics(args.after)
    if reference != measured:
        raise ValueError("Different fixtures, thread settings or workload")
    report = {
        "quality_scope": "First pass at concurrency 1. Each query counted once. Proxy labels.",
        "inputs": reference[0], "threads": reference[1], "before": before, "after": after,
        "memory": [],
    }
    if args.repeat:
        report["repeat"] = {}
        for key, folder in zip(("before", "after"), args.repeat, strict=True):
            metrics, workload = run_metrics(folder)
            if workload != reference:
                raise ValueError("Different repeat workload")
            report["repeat"][key] = metrics
    if args.groups:
        report["groups_sha256"] = digest(args.groups)
        with args.groups.open(encoding="utf-8-sig", newline="") as source:
            report["groups"] = [
                {k: v if k in ("group", "mode") else float(v) for k, v in row.items()}
                for row in csv.DictReader(source)
                if row["mode"] in ("exact", "similar", "combined")
                and row["group"] in ("ALL", "3+")
            ]
    if args.legacy:
        report["legacy"] = []
        for path in args.legacy:
            data = read(path)
            report["legacy"].append({
                "report_sha256": digest(path),
                **{k: data[k] for k in ("generated_at", "prompt_version", "case_count", "metrics")},
                **{k: sum(r["metrics"][k] for r in data["per_case"]) for k in ("tp", "fp", "fn")},
            })
    if args.fixtures:
        data = read(args.fixtures)
        report["fixtures"] = {key: data[key] for key in ("scope", "case_count", "passed_count")}
    if args.workflow:
        report["workflow"] = []
        case_ids = None
        for path in args.workflow:
            data = read(path)
            ids = [row["id"] for row in data["results"]]
            if case_ids is None:
                case_ids = ids
            if ids != case_ids or len(set(ids)) != data["case_count"]:
                raise ValueError("Inconsistent workflow cases")
            report["workflow"].append({
                "report_sha256": digest(path),
                **{k: data[k] for k in ("variant", "mode", "case_count", "passed_count", "issue_counts")},
                "failed_ids": [row["id"] for row in data["results"] if not row["passed"]],
                "route_matches": sum(row["actual_route"] == row["expected_route"] for row in data["results"]),
                "failed_scores": {
                    row["id"]: row["dimension_scores"] for row in data["results"]
                    if not row["passed"] and row["dimension_scores"]
                },
            })
    if args.synthetic_control:
        data = read(args.synthetic_control)
        row, = data["results"]
        report["synthetic_control"] = {
            "separate_from_workflow": True,
            "report_sha256": digest(args.synthetic_control),
            "id": row["id"], "passed": row["passed"], "scores": row["dimension_scores"],
            "issue_counts": data["issue_counts"],
        }
    for path in args.memory:
        data = read(path)
        entry = {key: data.get(key) for key in (
            "started_at", "mode", "model", "postgres", "cases_sha256",
            "runner_sha256", "prompt_version",
        )}
        entry["report_sha256"] = digest(path)
        entry["summary"] = {key: data["summary"].get(key) for key in (
            "cases", "all_checks_passed", "actual_llm", "status", "false_writes",
            "negative_cases", "false_recalls", "negative_probes_with_correct_profile",
            "extraction", "retrieval", "persisted_exact", "failed_ids",
        )}
        report["memory"].append(entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
