"""Read frozen regression fixtures without regenerating earlier releases."""

import json
from pathlib import Path


def load_inputs(directory: Path = Path(__file__).parent) -> tuple[dict, dict]:
    manifest = json.loads((directory / "pilot_manifest.json").read_text(encoding="utf-8"))
    artifacts = json.loads((directory / "pilot_artifacts.json").read_text(encoding="utf-8"))
    if manifest["artifacts_sha256"] != artifacts["sha256"]:
        raise ValueError("Pilot fixtures do not match the manifest")
    return manifest, artifacts
