"""Freeze a separate paired weather run without modifying the slate baseline."""
from build import read, write, out, content_sha256, _validate_cases

m = read(out / "slate.json")
a = read(out / "slate_artifacts.json")
assert m["artifacts_sha256"] == a["sha256"]
m.pop("sha256")
m["runtime_version"] = "forecast-slate-v4-and-event-weather-v2"
for case in m["cases"]:
    rule = next(x for x in case["oracle"]["must_not"] if x["code"] == "drops_disclosed_constraint")
    assert rule["parameters"]["judge_evidence"] == "event_sources_v1"
    rule["parameters"]["judge_evidence"] = "event_weather_v2"
errors = _validate_cases(m["cases"], a)
if errors:
    raise ValueError(errors[:2])
m["sha256"] = content_sha256(m)
write("weather.json", m)
write("weather_artifacts.json", a)
print(m["sha256"])
