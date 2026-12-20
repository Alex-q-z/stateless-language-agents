"""Deployable Modal evaluator for Frontier SWE's Git-to-Zig task.

Deploy once from the SLA repository root:

    uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/git-to-zig/modal_eval.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import modal


TASK_NAME = "git-to-zig"
TASK_IMAGE_TAG = "ghcr.io/proximal-labs/frontier-swe/git-to-zig:v4"
TASK_IMAGE_DIGEST = "sha256:04a78190d62e5ab7b396d8cb094f964149531aad5277aa3d98ec833f4ea7eb00"
TASK_IMAGE = f"ghcr.io/proximal-labs/frontier-swe/git-to-zig@{TASK_IMAGE_DIGEST}"
UPSTREAM_FRONTIER_SWE_COMMIT = "111464af7933002a9192240798cbcf65d2790296"
EVALUATOR_VERSION = "111464a-v4-r5"
APP_NAME = f"sla-frontier-swe-git-to-zig-{EVALUATOR_VERSION}"

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE / "tasks" / TASK_NAME / "tests"
EXPECTED_TESTS_DIGEST = "030d0cf91bdf1b015131fcbc53b25d6dfe11113993e927da46f1027596d017f8"


def reviewed_tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        digest.update(b"F\0" + relative.encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def serialize_result(payload: dict) -> str:
    """Keep async results inline while the evaluator's network stays blocked.

    Modal sends spawned results above 8 KiB through external blob storage, which
    this container cannot reach. Scores are kept exactly; only human-readable
    diagnostics are shortened, leaving room for Modal's serialization envelope.
    """
    import json

    result = dict(payload)
    if len(str((result.get("reward_detail") or {}).get("reason", ""))) > 512:
        reason = str(result["reward_detail"]["reason"])[:512]
        result["reward_detail"] = {**result["reward_detail"], "reason": reason}
    diagnostics = (
        "stdout_tail", "stderr_tail", "verifier_log_tail", "build_log_tail",
        "error", "patch_message",
    )
    while True:
        encoded = json.dumps(result)
        if len(encoded.encode("utf-8")) <= 6 * 1024:
            return encoded
        remaining = [key for key in diagnostics if len(result.get(key, "")) > 128]
        if not remaining:
            raise ValueError("scoring metadata exceeds the inline result budget")
        key = max(remaining, key=lambda name: len(result[name]))
        result[key] = result[key][-max(128, len(result[key]) // 2):]
        result["diagnostics_truncated"] = True


if TESTS_DIR.is_dir():
    TESTS_DIGEST = reviewed_tree_digest(TESTS_DIR)
    if TESTS_DIGEST != EXPECTED_TESTS_DIGEST:
        raise RuntimeError(
            f"git-to-zig tests differ from reviewed upstream: {TESTS_DIGEST}"
        )
else:
    # The repository path is absent when Modal imports the deployed function.
    TESTS_DIGEST = EXPECTED_TESTS_DIGEST

image = (
    modal.Image.from_registry(TASK_IMAGE, add_python="3.11")
    .add_local_dir(TESTS_DIR, remote_path="/tests", copy=True)
)
app = modal.App(APP_NAME)


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    # Modal's current minimum is 512 GiB; upstream requests 30,720 MiB.
    # This evaluator-only disk is not mounted into the native worker runtime.
    ephemeral_disk=524288,
    timeout=86400,
    block_network=True,
    # The official verifier mutates /app, /tmp, /logs, and even removes
    # system Git binaries.  Reusing a warm container can therefore evaluate a
    # later candidate against state left by an earlier one.  A fresh container
    # per input is the isolation boundary for sealed scores.
    single_use_containers=True,
)
def evaluate_patch(candidate_text: str, mode: str = "verifier") -> str:
    import json
    import re
    import shutil
    import subprocess
    import time
    import traceback
    from pathlib import Path

    app_dir = Path("/app")
    zig_port = app_dir / "zig-port"
    git_src = app_dir / "git-src"
    logs_dir = Path("/logs/verifier")
    pristine_root = Path("/tmp/sla-frontier-swe-pristine")
    pristine_zig = pristine_root / "zig-port"
    pristine_git = pristine_root / "git-src"

    def tail(path: Path, max_chars: int = 12000) -> str:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

    def reset_tree() -> None:
        pristine_root.mkdir(parents=True, exist_ok=True)
        if not pristine_zig.exists():
            shutil.copytree(zig_port, pristine_zig, symlinks=True)
        if git_src.exists() and not pristine_git.exists():
            shutil.copytree(git_src, pristine_git, symlinks=True)

        for path in (zig_port, git_src, logs_dir):
            if path.exists():
                shutil.rmtree(path)
        shutil.copytree(pristine_zig, zig_port, symlinks=True)
        if pristine_git.exists():
            shutil.copytree(pristine_git, git_src, symlinks=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

    def normalize_text(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        return stripped + ("\n" if stripped else "")

    def materialize_bundle(candidate: str) -> tuple[bool, str]:
        normalized = normalize_text(candidate)
        if not normalized:
            return False, "empty bundle"

        header_re = re.compile(r"^=== FILE: (.+?) ===$")
        files: dict[str, list[str]] = {}
        current_path: str | None = None
        current_lines: list[str] = []

        def flush() -> tuple[bool, str] | None:
            nonlocal current_path, current_lines
            if current_path is None:
                return None
            path = Path(current_path)
            if path.is_absolute() or ".." in path.parts or not current_path.strip():
                return False, f"invalid bundle path: {current_path!r}"
            if current_path in files:
                return False, f"duplicate bundle path: {current_path!r}"
            files[current_path] = list(current_lines)
            current_path = None
            current_lines = []
            return None

        for line in normalized.splitlines():
            match = header_re.match(line)
            if match:
                error = flush()
                if error is not None:
                    return error
                current_path = match.group(1).strip()
                current_lines = []
            elif line.strip() == "=== END FILE ===":
                if current_path is None:
                    return False, "bundle has an unmatched END FILE marker"
                error = flush()
                if error is not None:
                    return error
            elif current_path is not None:
                current_lines.append(line)
            elif line.strip():
                return False, f"content outside file section: {line[:120]!r}"

        error = flush()
        if error is not None:
            return error
        if not files:
            return False, "bundle contained no files"

        for relative, lines in files.items():
            target = zig_port / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines) + "\n")
        return True, f"materialized {len(files)} file(s)"

    def run(command: list[str], *, cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

    def apply_patch(candidate: str) -> tuple[bool, str]:
        normalized = normalize_text(candidate)
        if not normalized:
            return False, "empty patch"

        patch_path = Path("/tmp/sla-frontier-swe-candidate.patch")
        patch_path.write_text(normalized)

        attempts = [
            ["git", "apply", "--whitespace=nowarn", "-p1", str(patch_path)],
            ["git", "apply", "--whitespace=nowarn", "-p0", str(patch_path)],
            ["patch", "-p1", "-d", str(zig_port), "-i", str(patch_path)],
            ["patch", "-p0", "-d", str(zig_port), "-i", str(patch_path)],
        ]
        errors = []
        for command in attempts:
            completed = run(command, cwd=zig_port, timeout=120)
            if completed.returncode == 0:
                return True, " ".join(command[:2])
            errors.append(
                "$ "
                + " ".join(command)
                + f"\nexit={completed.returncode}\n{completed.stdout}\n{completed.stderr}"
            )
        return False, "\n\n".join(errors)

    started = time.time()
    common = {
        "task": TASK_NAME,
        "task_image": TASK_IMAGE,
        "task_image_tag": TASK_IMAGE_TAG,
        "task_image_digest": TASK_IMAGE_DIGEST,
        "frontier_swe_commit": UPSTREAM_FRONTIER_SWE_COMMIT,
        "evaluator_version": EVALUATOR_VERSION,
        "tests_digest": TESTS_DIGEST,
        "platform": "modal",
        "mode": mode,
        "metric_source": "official tests/compute_reward.py reward",
    }

    try:
        runtime_tests_digest = reviewed_tree_digest(Path("/tests"))
        if runtime_tests_digest != EXPECTED_TESTS_DIGEST:
            raise RuntimeError(
                "mounted git-to-zig tests differ from reviewed upstream: "
                f"{runtime_tests_digest}"
            )
        common["tests_digest"] = runtime_tests_digest
        reset_tree()
        if "=== FILE:" in candidate_text:
            patch_applied, patch_message = materialize_bundle(candidate_text)
        else:
            patch_applied, patch_message = apply_patch(candidate_text)
        if candidate_text.strip() and not patch_applied:
            return serialize_result(
                {
                    **common,
                    "success": False,
                    "reward": None,
                    "patch_applied": False,
                    "failure_stage": "patch",
                    "error": patch_message,
                    "elapsed_seconds": round(time.time() - started, 3),
                }
            )

        if mode == "smoke":
            zig_version = run(["zig", "version"], cwd=zig_port, timeout=30)
            build = run(["zig", "build"], cwd=zig_port, timeout=1800)
            success = build.returncode == 0
            return serialize_result(
                {
                    **common,
                    "success": success,
                    "reward": 0.0 if success else None,
                    "patch_applied": patch_applied,
                    "patch_message": patch_message,
                    "smoke_returncode": build.returncode,
                    "zig_version": zig_version.stdout.strip(),
                    "stdout_tail": build.stdout[-12000:],
                    "stderr_tail": build.stderr[-12000:],
                    "elapsed_seconds": round(time.time() - started, 3),
                }
            )

        verifier = run(["bash", "/tests/test.sh"], cwd=zig_port, timeout=85800)
        reward_path = logs_dir / "reward.json"
        reward_detail = json.loads(reward_path.read_text()) if reward_path.exists() else {}
        reward = reward_detail.get("reward", reward_detail.get("score"))
        success = reward is not None

        return serialize_result(
            {
                **common,
                "success": success,
                "reward": reward,
                "reward_detail": reward_detail,
                "patch_applied": patch_applied,
                "patch_message": patch_message,
                "verifier_returncode": verifier.returncode,
                "stdout_tail": verifier.stdout[-12000:],
                "stderr_tail": verifier.stderr[-12000:],
                "verifier_log_tail": tail(logs_dir / "verifier.log"),
                "build_log_tail": tail(logs_dir / "build.log"),
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        return serialize_result(
            {
                **common,
                "success": False,
                "reward": None,
                "failure_stage": "timeout",
                "error": f"timed out after {exc.timeout}s",
                "stdout_tail": stdout[-12000:],
                "stderr_tail": stderr[-12000:],
                "verifier_log_tail": tail(logs_dir / "verifier.log"),
                "build_log_tail": tail(logs_dir / "build.log"),
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )
    except Exception:
        return serialize_result(
            {
                **common,
                "success": False,
                "reward": None,
                "failure_stage": "exception",
                "error": traceback.format_exc(),
                "verifier_log_tail": tail(logs_dir / "verifier.log"),
                "build_log_tail": tail(logs_dir / "build.log"),
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )
