"""libexpat workers and builds must not reach a C compiler, Python, or libexpat."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from sla import sandbox
from sla.agents import codex

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmarks/frontier-swe/libexpat-to-x86asm"
COMMANDS = TASK / "official_commands.txt"


def test_allowlist_names_no_compiler_or_python():
    names = [line for line in COMMANDS.read_text().splitlines() if not line.startswith("#")]
    assert {"nasm", "as", "ld", "objdump", "readelf", "nm", "strace", "make", "bash"} <= set(names)
    assert [name for name in names if sandbox.COMPILER_OR_PYTHON.search(name)] == []


@pytest.mark.parametrize("name", [
    "gcc", "x86_64-linux-gnu-gcc-13", "g++", "c99", "cc1", "cpp-11", "clang-18", "python3.12", "gcc-ar-9",
])
def test_compiler_names_are_rejected(name):
    assert sandbox.COMPILER_OR_PYTHON.search(name)


def test_grants_exclude_usr_compilers_python_and_libexpat(tmp_path):
    runtime = SimpleNamespace(
        root=tmp_path, executable_read_paths=(Path(sys.base_prefix), Path("/usr"))
    )
    granted, path = sandbox.worker_toolset(runtime, str(COMMANDS), "codex")
    assert Path(sys.base_prefix) not in granted
    assert not {Path("/"), Path("/usr"), Path("/usr/bin"), Path("/usr/lib")} & set(granted)
    assert not [p for p in granted if sandbox.COMPILER_OR_PYTHON.search(p.name)]
    assert not [p for p in granted if p.name.startswith(("libexpat", "libpython"))]
    assert str(Path(sys.prefix) / "bin") not in path.split(":")
    if shutil.which("bash", path="/usr/bin"):
        assert Path("/usr/bin/bash").resolve() in granted


@pytest.mark.skipif(codex.landlock_abi() < 4, reason="needs Landlock ABI 4")
def test_sandbox_runs_shell_but_not_compiler_or_python(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    granted, path = sandbox.worker_toolset(
        SimpleNamespace(root=tmp_path), str(COMMANDS), "codex"
    )
    command = [str(codex.compile_landlock_helper())]
    for item in codex._unique_existing([*granted, Path("/etc"), Path("/proc")], exclude=[work]):
        command += ["--ro", str(item)]
    command += ["--rw", str(work), "--rw", "/dev/null", "--connect-port", "9", "--bind-port", "0"]
    blocked = [p for name in ("gcc", "python3") if (p := shutil.which(name, path="/usr/bin"))]
    libraries = [str(p) for p in Path("/usr/lib/x86_64-linux-gnu").glob("libexpat.*")]
    script = "echo shell; for p; do head -c1 \"$p\" >/dev/null 2>&1 && echo \"read $p\"; done; true"
    result = subprocess.run(
        [*command, "--", "bash", "-c", script, "bash", *blocked, *libraries],
        cwd=work, env={"PATH": path}, capture_output=True, text=True, timeout=60,
    )
    assert (result.returncode, result.stdout) == (0, "shell\n"), result.stderr


def test_root_mode_uses_the_shared_cli(tmp_path, monkeypatch):
    private, calls = tmp_path / "private-codex", []
    monkeypatch.setattr(
        sandbox.shutil, "which",
        lambda name, path=None: calls.append(path) or (str(private) if path is None else "/usr/bin/env"),
    )
    granted, _ = sandbox.worker_toolset(SimpleNamespace(root=tmp_path), str(COMMANDS), "codex")
    assert None not in calls and private not in granted
    assert (tmp_path / "restricted-bin/codex").resolve() == Path("/usr/bin/env").resolve()


def test_cli_helpers_beside_the_binary_are_granted(tmp_path, monkeypatch):
    package = tmp_path / "codex-1.0"
    (package / "bin").mkdir(parents=True)
    (package / "codex-package.json").write_text("{}")
    for name in ("codex", "codex-code-mode-host"):
        (package / "bin" / name).write_text("#!/bin/sh\n")
    monkeypatch.setattr(
        sandbox.shutil, "which",
        lambda name, path=None: str(package / "bin/codex") if name == "codex" else None,
    )
    granted, _ = sandbox.worker_toolset(SimpleNamespace(root=tmp_path), str(COMMANDS), "codex")
    assert package in granted


def test_evaluator_is_pinned_and_single_use(monkeypatch):
    options = {}

    class Stub:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: Stub()

        def function(self, **kwargs):
            options.update(kwargs)
            return lambda function: function

    modal = ModuleType("modal")
    modal.App = lambda name: Stub()
    modal.Image = Stub()
    monkeypatch.setitem(sys.modules, "modal", modal)
    namespace = {"__file__": str(TASK / "modal_eval.py"), "__name__": "modal_eval"}
    exec(compile((TASK / "modal_eval.py").read_text(), "modal_eval.py", "exec"), namespace)
    assert "@sha256:" in namespace["TASK_IMAGE"]
    assert options["single_use_containers"] and options["block_network"]
    app = "sla-frontier-swe-libexpat-x86asm-eval-v3"
    assert app in (TASK / "modal_eval.py").read_text()
    assert app in (TASK / "workspace/evaluate.py").read_text()
