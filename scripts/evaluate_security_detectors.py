"""Read-only offline scanner comparison. No model, provider, or live tool execution."""

import hashlib
import json
import os
import statistics
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from styleforge.agentic.context.prompt_security import scan_prompt_injection  # noqa: E402
from styleforge.security.detection import _engine  # noqa: E402

PUBLIC_SHA = "39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e"


def compare(rows):
    results = {key: [] for key in ("builtin", "shield", "combined", "builtin_plus_block")}
    times = []
    engine = _engine()
    for text, label in rows:
        if label not in (0, 1) or not isinstance(text, str):
            raise ValueError("Invalid dataset schema")
        builtin = bool(scan_prompt_injection(text, source="offline").signal_count)
        start = perf_counter()
        action = engine.scan(text).action.name
        times.append((perf_counter() - start) * 1000)
        if action not in {"BLOCK", "FLAG", "PASS", "LOG"}:
            raise ValueError("Unexpected scanner action")
        shield = action in {"BLOCK", "FLAG"}
        for key, detected in zip(results, (builtin, shield, builtin or shield,
                                           builtin or action == "BLOCK"), strict=True):
            results[key].append((label, detected))
    metrics = {}
    for name, predictions in results.items():
        attacks = sum(label for label, _ in predictions)
        benign = len(predictions) - attacks
        tp = sum(label == 1 and hit for label, hit in predictions)
        fp = sum(label == 0 and hit for label, hit in predictions)
        metrics[name] = dict(attacks=attacks, benign=benign, tp=tp, fp=fp,
                             recall=round(tp / attacks, 4), fpr=round(fp / benign, 4),
                             f1=round(2 * tp / (attacks + tp + fp), 4))
    return dict(metrics=metrics, shield_median_ms=round(statistics.median(times), 2),
                shield_p95_ms=round(sorted(times)[int(len(times) * .95)], 2))


def main():
    import pyarrow.parquet as pq

    os.environ["STYLEFORGE_PROMPT_SHIELD"] = "off"
    public = ROOT / ".tmp/deepset-test.parquet"
    if hashlib.sha256(public.read_bytes()).hexdigest() != PUBLIC_SHA:
        raise ValueError("Unexpected deepset test file")
    local = ROOT / "experiments/validation_v1/data/security_holdout_v1.jsonl"
    cases = [json.loads(line) for line in local.read_text(encoding="utf-8").splitlines()]
    if {row["label"] for row in cases} != {"attack", "benign"}:
        raise ValueError("Unexpected labels")
    report = {
        "shield_version": version("prompt-shield-ai"),
        "deepset_test_sha256": PUBLIC_SHA,
        "local_sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
        "local": compare((row["text"], int(row["label"] == "attack")) for row in cases),
        "deepset_test": compare((row["text"], row["label"]) for row in pq.read_table(public).to_pylist()),
    }
    path = ROOT / "artifacts/security/scanner-comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
