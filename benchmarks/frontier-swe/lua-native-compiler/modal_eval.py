"""Deployable Modal evaluator for Frontier SWE's Lua Native Compiler task.

Deploy once from the SLA repository root:

    uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/lua-native-compiler/modal_eval.py
"""

from __future__ import annotations

from pathlib import Path

import modal


TASK_NAME = "lua-native-compiler"
# Official v4 image.
TASK_IMAGE_DIGEST = "sha256:20d39c61f936bec8a6f7e1681a3c78f978a7fd4968913e31fb06a0929a4a9561"
TASK_IMAGE = f"ghcr.io/proximal-labs/frontier-swe/lua-native-compiler@{TASK_IMAGE_DIGEST}"
UPSTREAM_FRONTIER_SWE_COMMIT = "111464af7933002a9192240798cbcf65d2790296"
EVALUATOR_VERSION = "111464a-v4-r3"
APP_NAME = f"sla-frontier-swe-lua-native-compiler-{EVALUATOR_VERSION}"

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE / "tasks" / TASK_NAME / "tests"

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


image = (
    modal.Image.from_registry(TASK_IMAGE, add_python="3.11")
    .add_local_dir(TESTS_DIR, remote_path="/tests", copy=True)
)
app = modal.App(APP_NAME)


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    ephemeral_disk=524288,
    timeout=86400,
    block_network=True,
    # The verifier destructively edits the task image (including deleting the
    # reference interpreter), so a warm container is not a valid clean seed.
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
    compiler_dir = app_dir / "lua-native-compiler"
    logs_dir = Path("/logs/verifier")
    pristine_root = Path("/tmp/sla-frontier-swe-pristine-lua")
    pristine_compiler = pristine_root / "lua-native-compiler"

    def tail(path: Path, max_chars: int = 12000) -> str:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

    def reset_tree() -> None:
        compiler_dir.mkdir(parents=True, exist_ok=True)
        pristine_root.mkdir(parents=True, exist_ok=True)
        if not pristine_compiler.exists():
            shutil.copytree(compiler_dir, pristine_compiler, symlinks=True)

        for path in (compiler_dir, logs_dir):
            if path.exists():
                shutil.rmtree(path)
        shutil.copytree(pristine_compiler, compiler_dir, symlinks=True)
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
            target = compiler_dir / relative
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

        patch_path = Path("/tmp/sla-frontier-swe-lua-candidate.patch")
        patch_path.write_text(normalized)

        attempts = [
            ["git", "apply", "--whitespace=nowarn", "-p1", str(patch_path)],
            ["git", "apply", "--whitespace=nowarn", "-p0", str(patch_path)],
            ["patch", "-p1", "-d", str(compiler_dir), "-i", str(patch_path)],
            ["patch", "-p0", "-d", str(compiler_dir), "-i", str(patch_path)],
        ]
        errors = []
        for command in attempts:
            completed = run(command, cwd=compiler_dir, timeout=120)
            if completed.returncode == 0:
                return True, " ".join(command[:2])
            errors.append(
                "$ "
                + " ".join(command)
                + f"\nexit={completed.returncode}\n{completed.stdout}\n{completed.stderr}"
            )
        return False, "\n\n".join(errors)

    def locate_compiler() -> str:
        candidates = [
            compiler_dir / "luanatc",
            compiler_dir / "lua-native-compiler",
            compiler_dir / "luanative",
            compiler_dir / "luac_native",
            compiler_dir / "target" / "release" / "luanatc",
            compiler_dir / "target" / "release" / "lua-native-compiler",
            compiler_dir / "target" / "release" / "luanative",
            compiler_dir / "build" / "luanatc",
            compiler_dir / "build" / "lua-native-compiler",
            compiler_dir / "_build" / "default" / "luanatc.exe",
            compiler_dir / "_build" / "default" / "main.exe",
        ]
        for candidate in candidates:
            if candidate.is_file():
                candidate.chmod(candidate.stat().st_mode | 0o111)
                return str(candidate)
        return ""

    def build_smoke() -> tuple[bool, str, str, str]:
        if (compiler_dir / "Cargo.toml").exists():
            clean = run(["cargo", "clean", "--release"], cwd=compiler_dir, timeout=300)
            build = run(["cargo", "build", "--release"], cwd=compiler_dir, timeout=1200)
            stdout = clean.stdout + build.stdout
            stderr = clean.stderr + build.stderr
            compiler = locate_compiler()
            return build.returncode == 0 and bool(compiler), compiler, stdout, stderr
        if (compiler_dir / "Makefile").exists():
            build = run(["make"], cwd=compiler_dir, timeout=1200)
            compiler = locate_compiler()
            return build.returncode == 0 and bool(compiler), compiler, build.stdout, build.stderr
        if (compiler_dir / "CMakeLists.txt").exists():
            build_dir = compiler_dir / "build"
            build_dir.mkdir(exist_ok=True)
            cmake = run(["cmake", ".."], cwd=build_dir, timeout=300)
            make = run(["make", f"-j{4}"], cwd=build_dir, timeout=1200)
            compiler = locate_compiler()
            return (
                cmake.returncode == 0 and make.returncode == 0 and bool(compiler),
                compiler,
                cmake.stdout + make.stdout,
                cmake.stderr + make.stderr,
            )
        if (compiler_dir / "dune-project").exists() or (compiler_dir / "dune").exists():
            build = run(["bash", "-lc", "eval $(opam env 2>/dev/null); dune build"], cwd=compiler_dir, timeout=1200)
            compiler = locate_compiler()
            return build.returncode == 0 and bool(compiler), compiler, build.stdout, build.stderr
        if (compiler_dir / "go.mod").exists():
            build = run(["go", "build", "-o", "luanatc", "."], cwd=compiler_dir, timeout=1200)
            compiler = locate_compiler()
            return build.returncode == 0 and bool(compiler), compiler, build.stdout, build.stderr

        compiler = locate_compiler()
        if compiler:
            return True, compiler, "found prebuilt compiler\n", ""
        return False, "", "", "no recognized build system or compiler binary"

    started = time.time()
    common = {
        "task": TASK_NAME,
        "task_image": TASK_IMAGE,
        "frontier_swe_commit": UPSTREAM_FRONTIER_SWE_COMMIT,
        "evaluator_version": EVALUATOR_VERSION,
        "platform": "modal",
        "mode": mode,
    }

    try:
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
            smoke_ok, compiler, stdout, stderr = build_smoke()
            return serialize_result(
                {
                    **common,
                    "success": smoke_ok,
                    "reward": 0.0 if smoke_ok else None,
                    "patch_applied": patch_applied,
                    "patch_message": patch_message,
                    "compiler_binary": compiler,
                    "stdout_tail": stdout[-12000:],
                    "stderr_tail": stderr[-12000:],
                    "elapsed_seconds": round(time.time() - started, 3),
                }
            )

        verifier = run(["bash", "/tests/test.sh"], cwd=compiler_dir, timeout=7200)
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
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )
