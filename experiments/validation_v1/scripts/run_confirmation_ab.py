"""Run the small post-change confirmation on the current product commit.

Reuses the audited paired executor, with a separate output directory and seed
so archived results are never overwritten. Both arms run the SAME current
product code; only the wardrobe material rendered into the prompt differs.
This calls paid external models and is not an offline command.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/supplement_v1/scripts"))
import run_context_ab as base  # noqa: E402

SAMPLE = ROOT / "experiments/validation_v1/data/confirmation_sample.json"
OUT = ROOT / "artifacts/evaluation/validation_v1/confirmation_ab"
SEED = 20261217


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["execute", "merge", "judge"], required=True)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    ids = list(sample["selected_case_ids"])
    if len(ids) != 24 or len(set(ids)) != 24:
        raise RuntimeError("unexpected sample shape")
    # Functions in the reused module deliberately resolve these globals.
    base.OUT = OUT
    base.SEED = SEED
    if args.stage == "execute":
        done = base.run_execute(["full", "compact"], ids, args.shard_count, args.shard_index)
        for arm in ("full", "compact"):
            rows = [d for d in done if d.get("arm") == arm]
            print("EXECUTE_DONE", arm, {k: sum(d.get("status") == k for d in rows) for k in ("completed", "error", "worker_error")}, flush=True)
    elif args.stage == "merge":
        for arm in ("full", "compact"):
            merged = base._merge_arm(arm, ids)
            print("MERGED", arm, merged["completed_case_count"], merged["execution_error_count"], merged["sha256"], flush=True)
    else:
        for arm in ("full", "compact"):
            print("JUDGE_DONE", json.dumps(base.run_judge(arm, ids), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
