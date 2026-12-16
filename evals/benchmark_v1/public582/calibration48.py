"""Freeze a calibration-only execution. Only selected non-test IDs can be run."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
from hashlib import sha256
import sys

import regression78 as r
from build import _validate_cases, root, out, read, content_sha256, pilot, vision

base = root / "evals/benchmark_v1"
dest = r.dest = out / "calibration48_01"
scope = "calibration"


def inputs():
    return r.paths(scope)


def freeze():
    assert all(v for k,v in pilot.preflight().items() if k in ("deepseek_configured","database_ready"))
    source, artifacts = read(out/"manifest.json"), read(out/"artifacts.json")
    for item in (source, artifacts):
        assert item["sha256"] == content_sha256({k:v for k,v in item.items() if k!="sha256"})
    assert source["artifacts_sha256"] == artifacts["sha256"]
    cases = source["cases"]
    spec = read(base/"specs/split_protocol.json")["splits"]
    index = {c["case_id"]:c for c in cases}
    assert len(index)==len(cases)==240
    counts = {}
    for name, rule in spec.items():
        counts[name] = Counter(c["task_type"] for c in cases if c["split"]==name)
        assert counts[name] == rule["task_counts"]
    for field in ("scenario_family_id","contrast_pair_id"):
        groups = defaultdict(set)
        for c in cases:
            if c[field]:
                groups[c[field]].add(c["split"])
        assert all(len(g)==1 for g in groups.values())
    errors = _validate_cases(cases, artifacts)
    if errors:
        raise ValueError(errors[:2])
    def select(file, size):
        entries = read(base/"formal"/file)["entries"]
        assert len(entries)==size==len({e["case_id"] for e in entries})
        assert set(Counter(e["task_type"] for e in entries).values())=={size//6}
        for e in entries:
            c = index[e["case_id"]]
            assert c["split"]==e["source_split"]!="locked_test" and c["task_type"]==e["task_type"]
        return [e["case_id"] for e in entries]
    primary = select("human_calibration_36.json",36)
    overlap = select("second_rater_overlap_18.json",18)
    assert set(overlap) <= set(primary)
    selected = [k for k in primary if index[k]["split"]=="development"]
    calibration = [k for k,c in index.items() if c["split"]=="calibration_selection"]
    keys = calibration + selected
    assert len(selected)==18 and len(calibration)==48 and set(primary)<=set(keys)
    lanes = read(out/"lanes.json")
    cached = content_sha256(pilot.load_visual_attribute_cache(vision))
    assert cached==read(out/"audit.json")["vision_sha256"]
    files = {}
    for folder in (root/"apps/api/styleforge",base/"pilot",base/"specs"):
        for path in sorted(folder.rglob("*")):
            if path.suffix in {".py",".md",".json"}:
                files[path.relative_to(root).as_posix()] = sha256(path.read_bytes()).hexdigest()
    manifest = dict(schema_version=source["schema_version"],dataset_stage=scope,case_count=len(keys),
                    cases=[index[k] for k in keys],status="calibration_only",
                    source_sha256=source["sha256"],artifacts_sha256=artifacts["sha256"])
    manifest["sha256"]=content_sha256(manifest)
    protocol = dict(code=content_sha256(files),vision=cached,inputs=manifest["sha256"],
                    source=source["sha256"],artifacts=artifacts["sha256"],counts=counts,
                    judge=r.judge.benchmark_judge_protocol_metadata(),profile=r.PROFILE,
                    provider="DeepSeek",configured_model=r.judge.Settings.from_env().deepseek_model,
                    calibration=calibration,development=selected,primary=primary,overlap=overlap,
                    lanes={k:lanes[k] for k in keys},retry="one transient retry only",
                    formal_locked_test_eligible=False)
    for path,data in [(inputs()["manifest_path"],manifest),(inputs()["artifacts_path"],artifacts),
                      (dest/"code_hashes.json",files),(dest/"protocol.json",protocol)]:
        if not path.exists():
            r.save(path,data)
        assert read(path)==data, "Calibration inputs changed: "+path.name
    print("Frozen",protocol["code"],protocol["configured_model"],Counter(protocol["lanes"].values()),flush=True)
    return protocol


if __name__=="__main__":
    protocol=freeze()
    if "--freeze" not in sys.argv:
        with ProcessPoolExecutor(max_workers=6) as pool:
            requests={pool.submit(r.work,scope,k,lane):k for k,lane in protocol["lanes"].items()}
            for n,job in enumerate(as_completed(requests),1):
                try:
                    result=job.result()
                except Exception as exc:
                    result=type(exc).__name__+" "+str(exc)[:140]
                print("RESULT",n,requests[job],result,flush=True)
        assert freeze()==protocol
