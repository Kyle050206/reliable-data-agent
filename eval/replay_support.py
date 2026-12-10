"""Shared provenance and durable report writes for offline and live evaluations."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from subprocess import CompletedProcess, run
from tempfile import NamedTemporaryFile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REPORTS = ROOT / "eval/reports"
BASELINE_REVISION = "3a6e10aada8f748c584cf87962b500120ca91425"
BASELINE_TAG = "v0.2-diag-baseline"
PROTOCOL_FILES = (
    "eval/replay_support.py",
    "eval/run_ablations.py",
    "eval/run_monitoring_baseline.py",
    "eval/run_monitoring_multiseed.py",
    "eval/run_monitoring_holdout.py",
    "tests/test_eval_ablations.py",
    "tests/test_eval_monitoring_holdout.py",
)


def _git(*args: str) -> CompletedProcess[str]:
    return run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def verify_baseline() -> None:
    """Check that tracked production files match the frozen diagnostic revision."""
    check = _git("diff", "--quiet", BASELINE_REVISION, "--", "src", "data", "configs", "pyproject.toml")
    if check.returncode == 1:
        raise ValueError(f"Production files differ from {BASELINE_TAG}. Use the frozen code.")
    if check.returncode:
        raise ValueError(f"Cannot verify {BASELINE_TAG} from this Git checkout.")


def protocol_revision(*, held_out: bool) -> dict[str, str | None]:
    """Record the evaluated code and enforce the preregistration order for holdouts."""
    digest = sha256()
    for file in PROTOCOL_FILES:
        digest.update(file.encode())
        digest.update(sha256((ROOT / file).read_bytes()).digest())
    tracked = _git("ls-files", "--error-unmatch", "--", *PROTOCOL_FILES)
    clean = _git("diff", "--quiet", "HEAD", "--", *PROTOCOL_FILES)
    commit = None
    committed_at = None
    if tracked.returncode == clean.returncode == 0:
        last = _git("log", "-1", "--format=%H%n%cI", "--", *PROTOCOL_FILES)
        if last.returncode == 0 and last.stdout.strip():
            commit, committed_at = last.stdout.splitlines()

    if held_out and (not commit or _git("merge-base", "--is-ancestor", commit, "origin/main").returncode):
        raise ValueError("Commit and push the final evaluation code and tests to origin/main before running held-out data.")

    return {"commit": commit, "committed_at": committed_at, "source_sha256": digest.hexdigest()}


def write_text_atomic(path: Path, content: str) -> None:
    """Publish a complete file even if a run stops during its next evaluation item."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def write_json_atomic(path: Path, value: Any) -> None:
    """Persist a JSON record without exposing an incomplete checkpoint."""
    write_text_atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
