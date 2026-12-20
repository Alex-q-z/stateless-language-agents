"""Evaluate a cumulative ledger with the pinned official evaluator."""
import os
from pathlib import Path
import subprocess
import sys

TASK = Path(__file__).resolve().parents[1] / "task"

if __name__ == "__main__":
    result = subprocess.run(
        [sys.executable, str(TASK / "evaluator.py"), str(Path(sys.argv[1]).resolve())],
        env={**os.environ, "FRONTIER_PUBLIC_DIR": str(TASK / "harbor/app/public")},
        capture_output=True, text=True, timeout=300,
    )
    if result.returncode:
        raise SystemExit("Candidate rejected")
    score, solved = result.stdout.split()
    print(f"score: {score}\nsolved_count: {solved}")
