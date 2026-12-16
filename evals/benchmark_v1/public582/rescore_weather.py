"""Rescore unchanged prior outfits with the v2 candidate evidence only."""
from build import out, read, write
from evals.benchmark_v1.pilot import run_blind_judge as runner
from evals.benchmark_v1.pilot.blind_judge import _judge_candidates, _event_facts
from evals.benchmark_v1.pilot.judge_evidence import PROFILE


def directory(manifest):
    return out / (manifest["sha256"][:16] + "-fashionclip-v1")


def main():
    before, after = (read(out / name) for name in ("slate.json", "weather.json"))
    artifacts = read(out / "weather_artifacts.json")
    assert before["artifacts_sha256"] == after["artifacts_sha256"] == artifacts["sha256"]
    llm = runner.llm_client_from_settings(runner.Settings.from_env())
    for case, previous in zip(after["cases"], before["cases"], strict=True):
        key = case["case_id"]
        assert key == previous["case_id"] and previous["conversation"] == case["conversation"]
        original = read(directory(before) / (key + ".json"))
        assert original["manifest_sha256"] == before["sha256"]
        target = directory(after) / (key + ".prior-rescore.json")
        if target.exists():
            assert read(target)["source_sha256"] == original["sha256"]
            continue
        old = read(directory(before) / f"{key}.{PROFILE}.judge.json")["results"][0]["judge"]["candidate_quality"]
        scores = _judge_candidates(llm, case=case, artifacts=artifacts, execution=original["results"][0])
        assert [s["item_ids"] for s in old] == [s["item_ids"] for s in scores]
        write(str(target.relative_to(out)), dict(source_sha256=original["sha256"],
              case_id=key, evidence=_event_facts(case, artifacts)[0], candidate_quality=scores))
        print(key, [s["overall"] for s in scores], flush=True)


if __name__ == "__main__":
    main()
