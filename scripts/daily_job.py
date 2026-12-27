"""The Railway cron service's entry point: the whole daily job, one step after another.

    src.football_data load     completed matches from football-data.co.uk (idempotent; no credits)
    main.py                    odds sync, Elo rebuild, predictions (it settles too)
    python -m src.settle_cycle fetch scores, settle (its own step so a failed score fetch is visible)
    python -m src.channel      results and new fixtures to the Telegram channel (skipped if unset)
    scripts/backup_db.py       pg_dump -> S3-compatible storage (skipped with a warning if unset)

A failed step does not stop the next one (the backup is the safety net, so it must run
even after a bad pipeline); the job exits 1 if any step failed, so Railway marks the run
failed. A cron service must exit when done: nothing here leaves a process behind.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS: list[tuple[str, list[str]]] = [
    ("history", [sys.executable, "-m", "src.football_data", "load", "--refresh"]),
    ("pipeline", [sys.executable, "main.py"]),
    ("settle", [sys.executable, "-m", "src.settle_cycle"]),
    ("channel", [sys.executable, "-m", "src.channel"]),
    ("backup", [sys.executable, "scripts/backup_db.py"]),
]

log = logging.getLogger("daily_job")


def run_steps(steps=None, cwd: Path = ROOT) -> list[str]:
    """Run every step; return the names of the ones that failed."""
    failed = []
    for name, command in STEPS if steps is None else steps:
        started = time.monotonic()
        log.info("step %s: start", name)
        code = subprocess.run(command, cwd=cwd).returncode
        log.info("step %s: exit %d after %.0fs", name, code, time.monotonic() - started)
        if code != 0:
            failed.append(name)
    return failed


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    failed = run_steps()
    if failed:
        log.error("daily job FAILED: %s", ", ".join(failed))
        return 1
    log.info("daily job ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
