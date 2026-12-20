"""Deployable Modal evaluator for Frontier SWE's Dart-to-Haskell task.

Deploy once from the SLA repository root:

    uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/dart-haskell/modal_eval.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import modal


TASK_NAME = "dart-style-haskell"
TASK_IMAGE_TAG = "ghcr.io/proximal-labs/frontier-swe/dart-style-haskell:v4"
TASK_IMAGE_DIGEST = "sha256:c0d816853d0bdbda0761c000edca9e7f10a2c3926e7d7ff66e96ecf38903eb8d"
TASK_IMAGE = f"ghcr.io/proximal-labs/frontier-swe/dart-style-haskell@{TASK_IMAGE_DIGEST}"
UPSTREAM_FRONTIER_SWE_COMMIT = "111464af7933002a9192240798cbcf65d2790296"
EVALUATOR_VERSION = "111464a-v4-r5"
APP_NAME = f"sla-frontier-swe-dart-haskell-{EVALUATOR_VERSION}"

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE / "tasks" / TASK_NAME / "tests"
EXPECTED_TESTS_DIGEST = "ba766796c4d1c61c42daf6f1db853dafad315a94e2a48a8079e80ab5648d884c"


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

    Modal spills async outputs above 8 KiB to external blob storage. Preserve
    scores and reward_detail exactly; only shorten human-readable diagnostics.
    Leave room for Modal's serialization envelope below that limit.
    """
    import json

    result = dict(payload)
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
            raise ValueError("Dart scoring metadata exceeds the inline result budget")
        key = max(remaining, key=lambda name: len(result[name]))
        result[key] = result[key][-max(128, len(result[key]) // 2):]
        result["diagnostics_truncated"] = True


if TESTS_DIR.is_dir():
    TESTS_DIGEST = reviewed_tree_digest(TESTS_DIR)
    if TESTS_DIGEST != EXPECTED_TESTS_DIGEST:
        raise RuntimeError(
            f"dart-haskell tests differ from reviewed upstream: {TESTS_DIGEST}"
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
    memory=8192,
    # Modal's current minimum is 512 GiB; upstream requests 20,480 MiB.
    # This evaluator-only disk is not mounted into the native worker runtime.
    ephemeral_disk=524288,
    timeout=86400,
    block_network=True,
    # Candidate builds change global Cabal state, and the official verifier
    # removes SDK files outside the project. Each input needs a fresh image.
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
    project_dir = app_dir / "dart-style"
    reference_dir = app_dir / "reference"
    logs_dir = Path("/logs/verifier")
    pristine_root = Path("/tmp/sla-frontier-swe-dart-pristine")
    pristine_reference = pristine_root / "reference"

    def tail(path: Path, max_chars: int = 12000) -> str:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

    def reset_tree() -> None:
        pristine_root.mkdir(parents=True, exist_ok=True)
        if reference_dir.exists() and not pristine_reference.exists():
            shutil.copytree(reference_dir, pristine_reference, symlinks=True)

        for path in (project_dir, logs_dir):
            if path.exists():
                shutil.rmtree(path)
        project_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        if reference_dir.exists():
            shutil.rmtree(reference_dir)
        if pristine_reference.exists():
            shutil.copytree(pristine_reference, reference_dir, symlinks=True)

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

    def run(command: list[str], *, cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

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
            target = project_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines) + "\n")
        return True, f"materialized {len(files)} file(s)"

    def apply_patch(candidate: str) -> tuple[bool, str]:
        normalized = normalize_text(candidate)
        if not normalized:
            return False, "empty patch"

        patch_path = Path("/tmp/sla-frontier-swe-dart-candidate.patch")
        patch_path.write_text(normalized)

        attempts = [
            ["git", "apply", "--whitespace=nowarn", "--directory", str(project_dir), "-p1", str(patch_path)],
            ["git", "apply", "--whitespace=nowarn", "--directory", str(project_dir), "-p0", str(patch_path)],
            ["patch", "-p1", "-d", str(project_dir), "-i", str(patch_path)],
            ["patch", "-p0", "-d", str(project_dir), "-i", str(patch_path)],
        ]
        errors = []
        for command in attempts:
            completed = run(command, cwd=project_dir, timeout=120)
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
        "metric_source": "official tests/compute_reward.py score",
    }

    try:
        runtime_tests_digest = reviewed_tree_digest(Path("/tests"))
        if runtime_tests_digest != EXPECTED_TESTS_DIGEST:
            raise RuntimeError(
                "mounted dart-haskell tests differ from reviewed upstream: "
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
                    "score": None,
                    "patch_applied": False,
                    "failure_stage": "patch",
                    "error": patch_message,
                    "elapsed_seconds": round(time.time() - started, 3),
                }
            )

        if mode == "smoke":
            ghc_binary = shutil.which("ghc") or "/root/.ghcup/bin/ghc"
            cabal_binary = shutil.which("cabal") or "/root/.ghcup/bin/cabal"
            ghc_version = run(
                [ghc_binary, "--numeric-version"], cwd=project_dir, timeout=30
            )
            cabal_version = run(
                [cabal_binary, "--numeric-version"], cwd=project_dir, timeout=30
            )
            build = run([cabal_binary, "build", "all"], cwd=project_dir, timeout=1200)
            binary = run(
                [cabal_binary, "list-bin", "dart-style"], cwd=project_dir, timeout=60
            ) if build.returncode == 0 else None
            success = (
                build.returncode == 0
                and binary is not None
                and Path(binary.stdout.strip()).is_file()
            )
            return serialize_result(
                {
                    **common,
                    "success": success,
                    "score": 0.0 if success else None,
                    "patch_applied": patch_applied,
                    "patch_message": patch_message,
                    "project_files": sorted(
                        str(path.relative_to(project_dir))
                        for path in project_dir.rglob("*")
                        if path.is_file()
                    )[:200],
                    "tests_present": (Path("/tests") / "test.sh").exists(),
                    "reference_present": reference_dir.exists(),
                    "smoke_returncode": build.returncode,
                    "ghc_version": ghc_version.stdout.strip(),
                    "cabal_version": cabal_version.stdout.strip(),
                    "stdout_tail": build.stdout[-12000:],
                    "stderr_tail": build.stderr[-12000:],
                    "elapsed_seconds": round(time.time() - started, 3),
                }
            )

        verifier = run(["bash", "/tests/test.sh"], cwd=app_dir, timeout=85800)
        reward_path = logs_dir / "reward.json"
        reward_detail = json.loads(reward_path.read_text()) if reward_path.exists() else {}
        score = reward_detail.get("score")
        success = score is not None

        return serialize_result(
            {
                **common,
                "success": success,
                "score": score,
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
                "score": None,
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
                "score": None,
                "failure_stage": "exception",
                "error": traceback.format_exc(),
                "verifier_log_tail": tail(logs_dir / "verifier.log"),
                "build_log_tail": tail(logs_dir / "build.log"),
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )
