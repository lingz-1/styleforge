"""Isolated, resumable development regression. Never import scores from previous runs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import sys

from build import out, root, read, vision, content_sha256, pilot
from evals.benchmark_v1.pilot import run_blind_judge as judge, blind_judge as bj
from evals.benchmark_v1.pilot.judge_evidence import PROFILE

sizes = {"development": 48, "special": 24, "weather": 6}
dest = out / "regression78_phase4_01"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def paths(scope):
    return dict(manifest_path=dest / (scope + ".json"), artifacts_path=dest /
                ("artifacts.json" if scope == "development" else scope + "_artifacts.json"))


def freeze():
    ready = pilot.preflight()
    assert all(ready[k] for k in ("deepseek_configured", "database_ready"))
    cache = content_sha256(pilot.load_visual_attribute_cache(vision))
    assert cache == read(out / "audit.json")["vision_sha256"]
    digest = sha256()
    for package in (root / "apps/api/styleforge", root / "evals/benchmark_v1/pilot"):
        for file in sorted(package.rglob("*")):
            if file.suffix in {".py", ".md"}:
                digest.update(str(file.relative_to(root)).encode())
                digest.update(file.read_bytes())
    protocol = dict(code=digest.hexdigest(), vision=cache, judge=judge.benchmark_judge_protocol_metadata(),
                    profile=PROFILE, quality=bj.OUTFIT_QUALITY_THRESHOLD, dimension=bj.TASK_DIMENSION_PASS_THRESHOLD,
                    missing=bj.MISSING_CANDIDATE_SCORE, cases={}, inputs={}, lanes={},
                    retry="Only transient transport failures, one additional attempt. No quality retries.")
    lanes = read(out / "lanes.json")
    for scope, n in sizes.items():
        inputs = paths(scope)
        m, a = [read(out / p.name) for p in inputs.values()]
        assert m["sha256"] == content_sha256({k:v for k,v in m.items() if k!="sha256"})
        assert a["sha256"] == m["artifacts_sha256"] == content_sha256({k:v for k,v in a.items() if k!="sha256"})
        ids = [c["case_id"] for c in m["cases"] if c["split"] == "development"]
        assert len(ids) == n and len(set(ids)) == n and not set(ids).intersection(protocol["lanes"])
        protocol["cases"][scope] = ids
        protocol["inputs"][scope] = [m["sha256"], a["sha256"]]
        protocol["lanes"].update({k: lanes[k] if scope=="development" else "shared" for k in ids})
        for path in inputs.values():
            if not path.exists():
                save(path, read(out / path.name))
            assert read(path) == read(out / path.name)
    lock = dest / "protocol.json"
    if not lock.exists():
        save(lock, protocol)
    assert read(lock) == protocol, "Frozen inputs or runtime changed"
    print(protocol["inputs"], protocol["quality"], protocol["dimension"], flush=True)
    return protocol


def transient(row):
    return any(s in json.dumps(row) for s in ("APIConnectionError", "APITimeoutError", "429 -", "502 -", "503 -", "504 -"))


def work(scope, key, lane):
    folder = dest / scope
    folder.mkdir(exist_ok=True)
    path = folder / (key+".json")
    jp = folder / (key+".judge.json")
    x = None
    for p in (path, jp):
        archived = p.with_suffix(".transport.json")
        for attempt in range(2):
            if p.exists():
                data = read(p)
            elif p == path:
                data = pilot.execute([key], output=p, vision_cache=vision, **paths(scope))
            else:
                assert x is not None
                data = judge.execute(x, output=p, evidence_profile=PROFILE, **paths(scope))
            row = data["results"][0]
            assert row["case_id"] == key
            if row.get("execution_status" if p == path else "status") == "completed":
                break
            if not transient(row) or archived.exists() or attempt:
                return "execution_error" if p == path else "judge_error"
            p.rename(archived)
        if p == path:
            x = data
            if lane == "shared":
                assert row["visual_items_seeded"] == row["image_vectors_seeded"] == 582
        else:
            assert data["source_report_sha256"] == x["sha256"]
    return "complete"


if __name__ == "__main__":
    protocol = freeze()
    if "--freeze" not in sys.argv:
        jobs = [(s,k,protocol["lanes"][k]) for s,ids in protocol["cases"].items() for k in ids]
        with ProcessPoolExecutor(max_workers=6) as pool:
            pending = {pool.submit(work,*job):job[1] for job in jobs}
            for i, future in enumerate(as_completed(pending),1):
                try:
                    status = future.result()
                except Exception as exc:
                    status = type(exc).__name__ + " " + str(exc)[:180]
                print("RESULT", i, pending[future], status, flush=True)
        freeze()
