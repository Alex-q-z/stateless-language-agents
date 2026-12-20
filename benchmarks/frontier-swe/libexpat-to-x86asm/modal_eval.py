"""Deployable Modal evaluator for Frontier SWE's libexpat-to-x86asm task.

Deploy once from the SLA repository root:

    uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/libexpat-to-x86asm/modal_eval.py
"""

from __future__ import annotations

from pathlib import Path

import modal


TASK_NAME = "libexpat-to-x86asm"
# Official v4 image.
TASK_IMAGE_DIGEST = "sha256:c2b36a040add352f7f19ddb1efcb10e2259e4540835b7b480e166b00d41f61bd"
TASK_IMAGE = f"ghcr.io/proximal-labs/frontier-swe/libexpat-to-x86asm@{TASK_IMAGE_DIGEST}"
UPSTREAM_FRONTIER_SWE_COMMIT = "111464af7933002a9192240798cbcf65d2790296"

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE / "tasks" / TASK_NAME / "tests"

LIBEXPAT_MODULE_WEIGHTS = {
    "smoke_tier": 1,
    "basic_tests": 3,
    "ns_tests": 2,
    "misc_tests": 1,
    "alloc_tests": 2,
    "nsalloc_tests": 1,
    "acc_tests": 0,
}


def compute_frontier_leaderboard_score(reward_detail: dict) -> tuple[float, dict]:
    """Mirror FrontierSWE's published score_from_reward.py for libexpat."""
    additional = reward_detail.get("additional_data", {}) or {}
    modules = additional.get("modules", {}) or {}
    if not modules:
        return 0.0, {
            "correctness": 0.0,
            "speedup": None,
            "score": 0.0,
            "source": "frontier-swe score_from_reward.py",
        }

    total_weight = sum(LIBEXPAT_MODULE_WEIGHTS.values())
    weighted = 0.0
    for module_name, weight in LIBEXPAT_MODULE_WEIGHTS.items():
        if weight == 0:
            continue
        stats = modules.get(module_name, {}) or {}
        total = stats.get("total", 0) or 0
        passed = stats.get("passed", 0) or 0
        if total > 0:
            weighted += (passed / total) * weight
    correctness = weighted / total_weight if total_weight else 0.0

    subscores = reward_detail.get("subscores", []) or []
    speedup = None
    if len(subscores) > 1:
        speedup = subscores[1].get("score")
        if speedup is None:
            speedup = 0.0

    if correctness >= 1.0 and speedup is not None:
        score = 0.5 + 0.5 * float(speedup)
    else:
        score = 0.5 * correctness

    return round(score, 6), {
        "correctness": round(correctness, 6),
        "speedup": None if speedup is None else round(float(speedup), 6),
        "score": round(score, 6),
        "source": "frontier-swe score_from_reward.py",
    }


image = (
    modal.Image.from_registry(TASK_IMAGE, add_python="3.11")
    .add_local_dir(TESTS_DIR, remote_path="/tests", copy=True)
)
app = modal.App("sla-frontier-swe-libexpat-x86asm-eval-v3")


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    ephemeral_disk=524288,
    timeout=86400,
    block_network=True,
    # The verifier decrypts gcc and restores libexpat and Python, so a warm
    # container would expose them to the next candidate's build.
    single_use_containers=True,
)
def evaluate_patch(candidate_text: str, mode: str = "verifier") -> str:
    import json
    import os
    import re
    import shutil
    import signal
    import stat
    import subprocess
    import time
    import traceback
    from pathlib import Path

    app_dir = Path("/app")
    asm_dir = app_dir / "asm-port"
    logs_dir = Path("/logs/verifier")
    pristine_root = Path("/tmp/sla-frontier-swe-pristine-libexpat")
    pristine_asm = pristine_root / "asm-port"
    # Candidate build scripts run as this unprivileged user, never as root. The
    # number is used by nothing else, so cleanup can kill by owner.
    build_uid = build_gid = 47213
    build_root = Path("/tmp/sla-build-root")

    def tail(path: Path, max_chars: int = 12000) -> str:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

    def reset_tree() -> None:
        asm_dir.mkdir(parents=True, exist_ok=True)
        pristine_root.mkdir(parents=True, exist_ok=True)
        if not pristine_asm.exists():
            shutil.copytree(asm_dir, pristine_asm, symlinks=True)

        for path in (asm_dir, logs_dir):
            if path.exists():
                shutil.rmtree(path)
        shutil.copytree(pristine_asm, asm_dir, symlinks=True)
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
            target = asm_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines) + "\n")
        return True, f"materialized {len(files)} file(s)"

    def apply_patch(candidate: str) -> tuple[bool, str]:
        normalized = normalize_text(candidate)
        if not normalized:
            return False, "empty patch"

        patch_path = Path("/tmp/sla-frontier-swe-libexpat-candidate.patch")
        patch_path.write_text(normalized)

        attempts = [
            ["git", "apply", "--whitespace=nowarn", "--directory", str(asm_dir), "-p1", str(patch_path)],
            ["git", "apply", "--whitespace=nowarn", "--directory", str(asm_dir), "-p0", str(patch_path)],
            ["patch", "-p1", "-d", str(asm_dir), "-i", str(patch_path)],
            ["patch", "-p0", "-d", str(asm_dir), "-i", str(patch_path)],
        ]
        errors = []
        for command in attempts:
            completed = run(command, cwd=asm_dir, timeout=120)
            if completed.returncode == 0:
                return True, " ".join(command[:2])
            errors.append(
                "$ "
                + " ".join(command)
                + f"\nexit={completed.returncode}\n{completed.stdout}\n{completed.stderr}"
            )
        return False, "\n\n".join(errors)

    def locate_so() -> str:
        candidates = [
            asm_dir / "libexpat.so",
            asm_dir / "libexpat.so.1",
            asm_dir / "build" / "libexpat.so",
            asm_dir / "out" / "libexpat.so",
        ]
        candidates.extend(sorted(asm_dir.rglob("*.so")))
        candidates.extend(sorted(asm_dir.rglob("*.so.*")))
        seen: set[Path] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                nm = run(["nm", "-D", str(candidate)], cwd=asm_dir, timeout=30)
                if nm.returncode == 0 and "XML_ParserCreate" in nm.stdout:
                    return str(candidate)
        return ""

    def make_build_root() -> None:
        """Assemble the only files a candidate build can see.

        Officially the library is built before the tests exist and without a C
        compiler or libexpat. Here /tests is already mounted, gcc's cc1 is still
        in the image, and Modal's own tools carry libexpat and Python. Building
        in a chroot with just the image's command-line tools excludes them all.
        """
        shutil.rmtree(build_root, ignore_errors=True)
        build_root.mkdir(mode=0o755)
        wanted = [
            "/usr/bin", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib/locale",
            "/usr/include", "/usr/share/perl", "/usr/share/perl5", "/etc/alternatives",
            "/etc/ld.so.cache", "/etc/passwd", "/etc/group", "/etc/nsswitch.conf",
            "/app/expat-src", "/app/asm-port",
        ]
        subprocess.run(
            ["cp", "-a", "--parents", *(path for path in wanted if os.path.exists(path)),
             str(build_root)],
            check=True, timeout=600,
        )
        for name in ("bin", "lib", "lib64"):
            (build_root / name).symlink_to(f"usr/{name}")
        compiler_or_python = re.compile(
            r"(^|-)(gcc|g\+\+|c\+\+|cpp|cc|c89|c99|cc1|cc1plus|lto1|clang|python)[-.\d]*($|-)"
            r"|^\.python|^(lib)?python\d|\.enc$"
        )
        for current, directories, names in os.walk(build_root / "usr"):
            for name in list(directories):
                if compiler_or_python.search(name):
                    shutil.rmtree(Path(current, name))
                    directories.remove(name)
            for name in names:
                path = Path(current, name)
                if compiler_or_python.search(name) or (
                    path.is_file() and not path.is_symlink()
                    and b"unclosed CDATA section" in path.read_bytes()
                ):
                    path.unlink()
        for name, mode in (("tmp", 0o1777), ("home", 0o755), ("dev", 0o755)):
            (build_root / name).mkdir()
            (build_root / name).chmod(mode)
        null = build_root / "dev/null"
        try:
            os.mknod(null, 0o666 | stat.S_IFCHR, os.makedev(1, 3))
        except PermissionError:
            null.touch()
        null.chmod(0o666)
        own_tree(build_root / "home", build_uid, build_gid)
        own_tree(build_root / "app/asm-port", build_uid, build_gid)

    def own_tree(root: Path, uid: int, gid: int) -> None:
        os.chown(root, uid, gid)
        for current, directories, names in os.walk(root):
            for name in (*directories, *names):
                os.lchown(os.path.join(current, name), uid, gid)

    def run_build(command: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["chroot", f"--userspec={build_uid}:{build_gid}", "--groups=", str(build_root),
             "/bin/sh", "-c", 'cd /app/asm-port && exec "$@"', "sh", *command],
            env={"HOME": "/home", "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C.UTF-8"},
            start_new_session=True,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

    def end_build() -> None:
        """Stop leftover processes, then take back only /app/asm-port."""
        for _ in range(100):
            alive = False
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    if entry.stat().st_uid != build_uid:
                        continue
                    state = (entry / "stat").read_text().rpartition(")")[2].split()[0]
                    if state != "Z":
                        alive = True
                        os.kill(int(entry.name), signal.SIGKILL)
                except (FileNotFoundError, ProcessLookupError):
                    continue
            if not alive:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("candidate build processes survived cleanup")
        built = build_root / "app/asm-port"
        for current, directories, names in os.walk(built):
            for name in (*directories, *names):
                path = Path(current, name)
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode):
                    # A link could later resolve to the libexpat the verifier decrypts.
                    parent = asm_dir / Path(current).relative_to(built)
                    target = Path(os.path.normpath(parent / os.readlink(path)))
                    keep = target.is_relative_to(asm_dir)
                else:
                    keep = stat.S_ISDIR(mode) or stat.S_ISREG(mode)
                    if keep:
                        path.chmod(stat.S_IMODE(mode) & 0o777)
                if not keep:
                    path.unlink()
        shutil.rmtree(asm_dir)
        shutil.copytree(built, asm_dir, symlinks=True)
        own_tree(asm_dir, 0, 0)
        shutil.rmtree(build_root)

    def build_smoke() -> tuple[bool, str, str, str]:
        make_build_root()
        try:
            built, stdout, stderr = build_candidate()
        finally:
            end_build()
        so_path = locate_so()
        return built and bool(so_path), so_path, stdout, stderr

    def build_candidate() -> tuple[bool, str, str]:
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        if (asm_dir / "Makefile").exists():
            clean = run_build(["make", "clean"], timeout=120)
            build = run_build(["make"], timeout=900)
            stdout_parts.extend([clean.stdout, build.stdout])
            stderr_parts.extend([clean.stderr, build.stderr])
            return build.returncode == 0, "".join(stdout_parts), "".join(stderr_parts)
        if (asm_dir / "build.sh").exists():
            build_script = asm_dir / "build.sh"
            build = run_build(["bash", str(build_script)], timeout=900)
            return build.returncode == 0, build.stdout, build.stderr
        # A bundle holds only text, so it cannot carry a prebuilt library.
        return False, "", "no Makefile or build.sh found"

    started = time.time()
    common = {
        "task": TASK_NAME,
        "task_image": TASK_IMAGE,
        "frontier_swe_commit": UPSTREAM_FRONTIER_SWE_COMMIT,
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
            return json.dumps(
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
            smoke_ok, so_path, stdout, stderr = build_smoke()
            return json.dumps(
                {
                    **common,
                    "success": smoke_ok,
                    "reward": 0.0 if smoke_ok else None,
                    "patch_applied": patch_applied,
                    "patch_message": patch_message,
                    "shared_object": so_path,
                    "stdout_tail": stdout[-12000:],
                    "stderr_tail": stderr[-12000:],
                    "elapsed_seconds": round(time.time() - started, 3),
                }
            )

        build_ok, so_path, build_stdout, build_stderr = build_smoke()
        if not build_ok:
            return json.dumps(
                {
                    **common,
                    "success": True,
                    "reward": 0.0,
                    "reward_detail": {
                        "score": 0.0,
                        "reward": 0.0,
                        "reason": "candidate build failed before verifier",
                    },
                    "patch_applied": patch_applied,
                    "patch_message": patch_message,
                    "shared_object": so_path,
                    "failure_stage": "build",
                    "stdout_tail": build_stdout[-12000:],
                    "stderr_tail": build_stderr[-12000:],
                    "elapsed_seconds": round(time.time() - started, 3),
                }
            )

        verifier = run(["bash", "/tests/test.sh"], cwd=asm_dir, timeout=85800)
        reward_path = logs_dir / "reward.json"
        reward_detail = json.loads(reward_path.read_text()) if reward_path.exists() else {}
        raw_reward = reward_detail.get("reward", reward_detail.get("score"))
        reward, official_score_detail = compute_frontier_leaderboard_score(reward_detail)
        success = raw_reward is not None
        reward_detail["official_score"] = reward
        reward_detail["official_score_detail"] = official_score_detail
        reward_detail["raw_reward"] = raw_reward

        return json.dumps(
            {
                **common,
                "success": success,
                "reward": reward,
                "raw_reward": raw_reward,
                "official_score_detail": official_score_detail,
                "reward_detail": reward_detail,
                "patch_applied": patch_applied,
                "patch_message": patch_message,
                "shared_object": so_path,
                "verifier_returncode": verifier.returncode,
                "stdout_tail": (build_stdout + verifier.stdout)[-12000:],
                "stderr_tail": (build_stderr + verifier.stderr)[-12000:],
                "verifier_log_tail": tail(logs_dir / "verifier.log"),
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        return json.dumps(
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
        return json.dumps(
            {
                **common,
                "success": False,
                "reward": None,
                "failure_stage": "exception",
                "error": traceback.format_exc(),
                "verifier_log_tail": tail(logs_dir / "verifier.log"),
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )
