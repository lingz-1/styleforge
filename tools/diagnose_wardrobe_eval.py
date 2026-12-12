"""Run the existing evaluation CLI with periodic local stall diagnostics."""

from __future__ import annotations

import faulthandler
from pathlib import Path
import runpy


def main() -> None:
    log = Path(__file__).resolve().parents[1] / "artifacts/logs/wardrobe-eval-stacks-20261003.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        faulthandler.dump_traceback_later(45, repeat=True, file=stream)
        try:
            print(f"Periodic local stack diagnostics: {log}", flush=True)
            runpy.run_module("evals.runners.evaluate_wardrobe_quality", run_name="__main__")
        finally:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
