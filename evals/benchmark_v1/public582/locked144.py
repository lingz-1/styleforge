"""Run the frozen held-out split once; keep automatic scores provisional.

Generation and LLM judging are resumable. Only transport failures may be retried.
The system code hash must match the completed calibration run before any case runs.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from hashlib import sha256
import sys

import regression78 as r
from build import root, out, read, content_sha256, pilot, vision, _validate_cases

dest = r.dest = out / "locked144_01"
scope = "locked"


def inputs():
    return r.paths(scope)


def freeze():
    calibration = read(out / "calibration48_01/protocol.json")
    source, artifacts = read(out / "manifest.json"), read(out / "artifacts.json")
    for item in (source, artifacts):
        assert item["sha256"] == content_sha256({k: v for k, v in item.items() if k != "sha256"})
    assert source["artifacts_sha256"] == artifacts["sha256"]
    cases = [c for c in source["cases"] if c["split"] == "locked_test"]
    assert len(cases) == 144
    assert Counter(c["task_type"] for c in cases) == {
        "outfit_recommend": 36, "outfit_modify": 30, "style_advice": 21,
        "item_advice": 21, "wardrobe_compatibility": 18, "wardrobe_gap": 18,
    }
    errors = _validate_cases(cases, artifacts)
    if errors:
        raise ValueError(errors[:2])
    lanes = read(out / "lanes.json")
    selected_lanes = {c["case_id"]: lanes[c["case_id"]] for c in cases}
    assert Counter(selected_lanes.values()) == {"shared": 141, "boundary": 3}
    cached = content_sha256(pilot.load_visual_attribute_cache(vision))
    assert cached == calibration["vision"]
    files = read(out / "calibration48_01/code_hashes.json")
    changed = [
        rel for rel, digest in files.items()
        if not (root / rel).exists() or sha256((root / rel).read_bytes()).hexdigest() != digest
    ]
    assert not changed, "Runtime changed after calibration: " + ", ".join(changed[:8])
    manifest = dict(
        schema_version=source["schema_version"], dataset_stage="locked_test",
        case_count=len(cases), cases=cases, status="locked_system_execution_and_provisional_judge",
        source_sha256=source["sha256"], artifacts_sha256=artifacts["sha256"],
    )
    manifest["sha256"] = content_sha256(manifest)
    protocol = dict(
        code=calibration["code"], vision=cached, source=source["sha256"],
        artifacts=artifacts["sha256"], inputs=manifest["sha256"], lanes=selected_lanes,
        configured_model=calibration["configured_model"], judge=calibration["judge"],
        profile=calibration["profile"], retry="one transient retry only",
        calibration_protocol_sha256=content_sha256(calibration),
        formal_locked_test_eligible=False,
        eligibility_blockers=["independent human calibration unfinished"],
        provisional_judge="Judge v12 automatic scores only; re-judge if calibration changes it",
    )
    for path, data in (
        (inputs()["manifest_path"], manifest),
        (inputs()["artifacts_path"], artifacts),
        (dest / "protocol.json", protocol),
    ):
        if not path.exists():
            r.save(path, data)
        assert read(path) == data, "Frozen input changed: " + path.name
    print("Frozen", protocol["code"], protocol["configured_model"],
          Counter(protocol["lanes"].values()), flush=True)
    return protocol


if __name__ == "__main__":
    protocol = freeze()
    if "--freeze" not in sys.argv:
        with ProcessPoolExecutor(max_workers=6) as pool:
            requests = {
                pool.submit(r.work, scope, key, lane): key
                for key, lane in protocol["lanes"].items()
            }
            for number, job in enumerate(as_completed(requests), 1):
                try:
                    result = job.result()
                except Exception as exc:
                    result = type(exc).__name__ + " " + str(exc)[:140]
                print("RESULT", number, requests[job], result, flush=True)
        assert freeze() == protocol
