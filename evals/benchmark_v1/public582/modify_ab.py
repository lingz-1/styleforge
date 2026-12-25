"""Three development cases. Default is fixture preflight only, without model calls."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "artifacts/evaluation/public582_v1"
VISION = DATA.parent / "public/public_wardrobe_vision.json"
CASES = ("FORMAL-M008", "FORMAL-M020", "FORMAL-M026")
BASE = "004f53e8d0d0ee10c225a9f4fd89bff8a9b14c1c"
INPUTS = dict(manifest_path=DATA / "development.json", artifacts_path=DATA / "artifacts.json")
OUTPUT = DATA / "modify_ab_3"


class Baseline:
    """Load only the pre-change ranking, feature and prompt modules in a child process."""
    def __init__(self, directory):
        self.sources = {}
        for name in ("intent_constraints", "graph.main", "context.prompt_assembler"):
            path = "apps/api/styleforge/agentic/" + name.replace(".", "/") + ".py"
            file = Path(directory) / (name + ".py")
            file.write_bytes(subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT))
            self.sources["styleforge.agentic." + name] = file

    def find_spec(self, fullname, path, target=None):
        if fullname in self.sources:
            return importlib.util.spec_from_file_location(fullname, self.sources[fullname])
        return None


def run_arm(arm, live, directory):
    sys.path.insert(0, str(ROOT / "apps/api"))
    if arm == "before":
        sys.meta_path.insert(0, Baseline(directory))
    from evals.benchmark_v1.pilot import run_pilot, run_blind_judge, grade_report
    if arm == "before":
        # Keep unrelated workflow edits identical in both arms.
        from styleforge.workflow import task_workflow
        task_workflow.rank_replacements = lambda candidates, *args: candidates
        task_workflow.evidence_shortlist = lambda candidates, *args: candidates
    settings = run_pilot.Settings.from_env()
    if not live:
        manifest = json.loads(INPUTS["manifest_path"].read_text(encoding="utf-8"))
        artifacts = json.loads(INPUTS["artifacts_path"].read_text(encoding="utf-8"))
        visual = run_pilot.load_visual_attribute_cache(VISION)
        cases = {c["case_id"]: c for c in manifest["cases"]}
        for key in CASES:
            case = cases[key]
            if case["task_type"] != "outfit_modify" or case["interaction_type"] != "single_turn":
                raise ValueError(key)
            executor = run_pilot.ApiPilotExecutor(base_dsn=settings.database_dsn,
                artifacts=artifacts, visual_attributes=visual)
            try:
                executor.start(case)
                counts = executor.visual_items_seeded, executor.image_vectors_seeded
                print(arm, key, "visual/vector counts", counts, flush=True)
                if counts != (582, 582):
                    raise RuntimeError("Incomplete public fixture")
            finally:
                executor.close()
        return
    report = run_pilot.execute(list(CASES), output=OUTPUT / f"{arm}.json",
                               vision_cache=VISION, **INPUTS)
    if report["completed_case_count"] != len(CASES):
        raise RuntimeError("Execution incomplete, inspect the saved report before retrying")
    judge = run_blind_judge.execute(report, output=OUTPUT / f"{arm}.judge.json", **INPUTS)
    scored = grade_report.grade_report(report, judge, **INPUTS)
    (OUTPUT / f"{arm}.grades.json").write_text(json.dumps(scored, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    if not scored["full_oracle_grading_complete"] or scored["judge_status"] != "complete":
        raise RuntimeError("Grading incomplete")
    for g in scored["grades"]:
        print(arm, g["case_id"], g["strict_task_success"], g["task_quality"]["task_dimension_pass"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--arm", choices=["before", "after"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    dsn = os.environ["STYLEFORGE_TEST_DATABASE_DSN"]
    url = urlsplit(dsn)
    if url.hostname not in {"localhost", "127.0.0.1"} or url.path != "/styleforge_test" or url.query:
        raise ValueError("Requires local styleforge_test")
    os.environ["STYLEFORGE_DATABASE_DSN"] = dsn
    if args.arm:
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            run_arm(args.arm, args.execute, directory)
        return
    (ROOT / ".tmp").mkdir(exist_ok=True)
    def both(*flags):
        for arm in ("before", "after"):
            subprocess.run([sys.executable, "-m", "evals.benchmark_v1.public582.modify_ab",
                            "--arm", arm, *flags], cwd=ROOT, check=True)
    both()
    if args.execute:
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise RuntimeError("Missing model credentials")
        url = urlsplit(os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
        with socket.create_connection((url.hostname, url.port or 443), timeout=5):
            pass
        OUTPUT.mkdir(exist_ok=False)
        both("--execute")


if __name__ == "__main__":
    main()
