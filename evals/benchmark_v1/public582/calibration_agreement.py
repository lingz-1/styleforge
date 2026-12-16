"""Check and summarize exported human ratings after both blind reviews finish."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from math import sqrt
import json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/evaluation/public582_v1"
RUN = OUT / "calibration48_01"
DOWNLOADS = Path.home() / "Downloads"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def rank(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    at = 0
    while at < len(order):
        end = at + 1
        while end < len(order) and values[order[end]] == values[order[at]]:
            end += 1
        value = (at + end - 1) / 2 + 1
        for index in order[at:end]:
            ranks[index] = value
        at = end
    return ranks


def spearman(left, right):
    if len(left) < 2:
        return None
    a, b = rank(left), rank(right)
    ma, mb = mean(a), mean(b)
    den = sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return round(sum((x - ma) * (y - mb) for x, y in zip(a, b)) / den, 4) if den else None


def kappa(left, right):
    if not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    ca, cb = Counter(left), Counter(right)
    expected = sum(ca[k] * cb.get(k, 0) for k in ca) / len(left) ** 2
    return round((observed - expected) / (1 - expected), 4) if expected < 1 else 1.0


def summary(left, right):
    return {
        "n": len(left),
        "agreement": round(sum(a == b for a, b in zip(left, right)) / len(left), 4) if left else None,
        "cohen_kappa": kappa(left, right),
    }


def find_draft(role):
    candidates = sorted(DOWNLOADS.glob(role + "_draft*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def validate(draft, form, mapping):
    assert draft["role"] == form["role"] and draft["version"] == form["version"]
    complete = {}
    missing = []
    for row in form["rows"]:
        case_id = mapping[row["id"]]
        answer = (draft.get("answers") or {}).get(row["id"])
        checks = (answer or {}).get("checks") or {}
        dims = (answer or {}).get("dims") or {}
        ok = (
            answer is not None and bool(answer.get("label"))
            and (answer["label"] == "strict_pass" or bool(str(answer.get("note") or "").strip()))
            and all(checks.get(c["id"]) in {"pass", "fail", "insufficient_evidence"} for c in row["checks"])
            and all(isinstance(dims.get(d["id"]), int) and 1 <= dims[d["id"]] <= 10 for d in row["dims"])
        )
        if ok:
            complete[case_id] = answer
        else:
            missing.append(row["id"])
    return complete, missing


def compare_ratings(left, right):
    overall_a, overall_b, hard_a, hard_b, dims_a, dims_b = [], [], [], [], [], []
    hard_outcome_a, hard_outcome_b = [], []
    hard_by_code = defaultdict(lambda: [[], []])
    dims_by_code = defaultdict(lambda: [[], []])
    for case_id in sorted(set(left) & set(right)):
        a, b = left[case_id], right[case_id]
        for source, keys in ((a, (overall_a, hard_a, dims_a)), (b, (overall_b, hard_b, dims_b))):
            keys[0].append(source["label"])
        def hard_outcome(label):
            if label in {"strict_pass", "quality_weak_but_completed"}:
                return "pass"
            return "fail" if label == "hard_failure" else "unknown"
        hard_outcome_a.append(hard_outcome(a["label"]))
        hard_outcome_b.append(hard_outcome(b["label"]))
        for code, value in a.get("checks", {}).items():
            peer = b.get("checks", {}).get(code)
            if peer is None:
                continue
            hard_a.append(value)
            hard_b.append(peer)
            hard_by_code[code][0].append(value)
            hard_by_code[code][1].append(peer)
        for dim, value in a.get("dims", {}).items():
            peer = b.get("dims", {}).get(dim)
            if peer is None:
                continue
            dims_a.append(value)
            dims_b.append(peer)
            dims_by_code[dim][0].append(value)
            dims_by_code[dim][1].append(peer)
    return {
        "cases": len(set(left) & set(right)),
        "overall_label": summary(overall_a, overall_b),
        "overall_hard_outcome": summary(hard_outcome_a, hard_outcome_b),
        "hard_assertion_label": summary(hard_a, hard_b),
        "hard_by_code": {key: summary(*values) for key, values in sorted(hard_by_code.items())},
        "quality_scores": {
            "n": len(dims_a),
            "spearman": spearman(dims_a, dims_b),
            "mae": round(mean(abs(a - b) for a, b in zip(dims_a, dims_b)), 4) if dims_a else None,
        },
        "quality_by_dimension": {
            key: {"n": len(values[0]), "spearman": spearman(*values),
                  "mae": round(mean(abs(a - b) for a, b in zip(*values)), 4) if values[0] else None}
            for key, values in sorted(dims_by_code.items())
        },
    }


def judge_labels(grades, primary_mapping, primary_form):
    result = {}
    for row in primary_form["rows"]:
        case_id = primary_mapping[row["id"]]
        g = grades[case_id]
        checks = {}
        by_code = {a["code"]: a for a in g["assertions"]}
        for check in row["checks"]:
            assertion = by_code.get(check["id"])
            if assertion is None:
                continue
            status = assertion["status"]
            if status in {"pass", "fail"}:
                checks[check["id"]] = status
            elif status in {"pending", "insufficient_evidence"}:
                checks[check["id"]] = "insufficient_evidence"
        label = "strict_pass" if g["strict_task_success"] is True else (
            "hard_failure" if g["strict_task_success"] is False else "cannot_determine"
        )
        result[case_id] = {"label": label, "checks": checks,
                           "dims": dict(g["blind_judge"]["dimension_scores"])}
    return result


def main():
    summary_out = {"status": "waiting_for_human_exports", "primary": {}, "second_rater": {}, "comparison": {}}
    primary_path, secondary_path = find_draft("public582_primary36"), find_draft("public582_overlap18")
    if primary_path:
        form = load(OUT / "primary36_fashionclip.json")
        mapping = load(RUN / "primary36_mapping.json")
        complete, missing = validate(load(primary_path), form, mapping)
        summary_out["primary"] = {"path": str(primary_path), "complete": len(complete), "required": 36,
                                  "missing_codes": missing, "case_ids": sorted(complete)}
    if secondary_path:
        form = load(OUT / "overlap18_fashionclip.json")
        mapping = load(RUN / "overlap18_mapping.json")
        complete, missing = validate(load(secondary_path), form, mapping)
        summary_out["second_rater"] = {"path": str(secondary_path), "complete": len(complete), "required": 18,
                                       "missing_codes": missing, "case_ids": sorted(complete)}
    if summary_out["primary"].get("complete") == 36 and summary_out["second_rater"].get("complete") == 18:
        p_form, s_form = load(OUT / "primary36_fashionclip.json"), load(OUT / "overlap18_fashionclip.json")
        pm, sm = load(RUN / "primary36_mapping.json"), load(RUN / "overlap18_mapping.json")
        p, _ = validate(load(primary_path), p_form, pm)
        s, _ = validate(load(secondary_path), s_form, sm)
        common = sorted(set(p) & set(s))
        # Freeze only descriptive agreement metrics here; no prompt changes or retries.
        grades = {}
        for name in ("calibration_shared_grades.json", "calibration_boundary_grades.json",
                     "development_shared_grades.json", "development_boundary_grades.json"):
            path = RUN / name
            if path.exists():
                grades.update({g["case_id"]: g for g in load(path)["grades"]})
        expected_primary = set(pm.values())
        assert expected_primary <= set(grades)
        judge = judge_labels(grades, pm, p_form)
        human_vs_judge = compare_ratings(p, judge)
        primary_vs_second = compare_ratings(p, s)
        summary_out["status"] = "complete"
        summary_out["comparison"] = {
            "overlap_cases": len(common),
            "primary_human_vs_judge": human_vs_judge,
            "primary_human_vs_second_human": primary_vs_second,
            "pairwise_preference_agreement": None,
            "note": "Current forms collect dimension scores, not direct pairwise rankings.",
        }
    target = RUN / "human_agreement.json"
    target.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in summary_out.items() if k != "comparison"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
