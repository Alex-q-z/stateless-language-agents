"""Benchmark task specifications and plugin loading.

A task is a directory holding ``task.toml`` (prompts, workspace, evaluator,
metric, and run settings) and optionally a ``task.py`` plugin. A suite may
share one plugin: when a task directory has no ``task.py``, the parent
directory's ``task.py`` is used.

Plugin hooks are plain module-level functions; every hook is optional:

``preflight(task)``
    Fail early when host prerequisites (toolchains, pinned assets) are missing.
``stage(task, base, template)``
    Build the trusted public template workers start from. Returns a
    :class:`Staging`. By default the task workspace itself is the template.
``worker_environment(task)``
    Extra worker environment variables (toolchain paths, search options).
``trusted_commands(task, base)``
    Replace ``[application]`` commands (for example ``evaluation_command``)
    with absolute paths outside every worker-writable directory.
``check(task, config, wrapped)``
    Validate the task contract before (``wrapped=False``) and after
    (``wrapped=True``) the agent sandbox is applied.
``validate_baseline(config, evaluation)``
    Refuse to start when the unmodified starting point scores unexpectedly.
``task_progress(config, evaluation)``
    Parse task-specific progress the evaluator prints (suite pass counts,
    schedule statistics). The returned dataclass's ``describe()`` text is
    shown to the advisor and workers; ``task_progress_from_payload(payload)``
    rebuilds it from a run checkpoint.
``selection_key(config, evaluation, metric)``
    Search key for comparing candidates; ``metric`` is already oriented so
    larger is better. The published metric stays the primary objective; extra
    components only break ties. Without this hook the key is ``(1.0, metric)``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import stat
import sys
import time
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

from sla import core

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
TASK_FILE = "task.toml"
PLUGIN_FILE = "task.py"


@dataclass(frozen=True)
class Task:
    id: str
    directory: Path
    spec_path: Path
    spec: dict[str, Any]
    plugin: ModuleType | None
    iterations: int
    max_total_tokens: int | None
    hours: float
    blank_editables: bool
    workers: int = 3
    steps: int = 3

    @property
    def slug(self) -> str:
        return self.id.replace("/", "-")

    def hook(self, name: str) -> Any:
        return getattr(self.plugin, name, None) if self.plugin is not None else None


@dataclass(frozen=True)
class Staging:
    """The trusted public template every worker lane is built from."""

    template: Path
    readable_files: tuple[str, ...]
    public_directories: tuple[str, ...] = ()


def resolve_task_directory(value: str | Path) -> Path:
    path = Path(value)
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, BENCHMARKS / path, ROOT / path]
    for candidate in candidates:
        if candidate.name == TASK_FILE:
            candidate = candidate.parent
        if (candidate / TASK_FILE).is_file():
            return candidate.resolve()
    raise ValueError(f"no {TASK_FILE} found for task {value!r} (looked under {BENCHMARKS})")


def _load_plugin(directory: Path) -> ModuleType | None:
    for candidate in (directory / PLUGIN_FILE, directory.parent / PLUGIN_FILE):
        if candidate.is_file():
            relative = candidate.parent.relative_to(BENCHMARKS)
            name = "sla_task_" + "_".join(relative.parts).replace("-", "_")
            if name in sys.modules:
                return sys.modules[name]
            spec = importlib.util.spec_from_file_location(name, candidate)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
    return None


def load_task(value: str | Path) -> Task:
    directory = resolve_task_directory(value)
    try:
        task_id = directory.relative_to(BENCHMARKS.resolve()).as_posix()
    except ValueError:
        raise ValueError(f"tasks must live under {BENCHMARKS}: {directory}") from None
    spec_path = directory / TASK_FILE
    with spec_path.open("rb") as handle:
        spec = tomllib.load(handle)
    run = spec.get("run", {})
    max_total_tokens = run.get("max_total_tokens")
    return Task(
        id=task_id,
        directory=directory,
        spec_path=spec_path,
        spec=spec,
        plugin=_load_plugin(directory),
        iterations=int(run.get("iterations", 1000)),
        max_total_tokens=int(max_total_tokens) if max_total_tokens is not None else None,
        hours=float(run.get("hours", 24.0)),
        blank_editables=bool(run.get("blank_editables", False)),
        workers=int(run.get("workers", 3)),
        steps=int(run.get("steps", 3)),
    )


def build_config(
    task: Task,
    profile: dict[str, Any],
    *,
    name: str,
    runs_dir: Path,
    iterations: int,
    backend: str | None = None,
) -> core.Config:
    """Merge a backend profile's agent commands into the task specification.

    A task role table may set ``timeout_seconds`` for every backend, or for a
    single backend in a ``[<role>.<backend>]`` sub-table; both take precedence
    over the backend profile's value.
    """
    data: dict[str, Any] = {
        "run": {"name": name, "iterations": iterations, "runs_dir": str(runs_dir)},
        "application": task.spec["application"],
    }
    for role in ("advisor", "worker"):
        task_role = task.spec.get(role, {})
        profile_role = profile[role]
        backend_role = task_role.get(backend, {}) if backend else {}
        timeout = backend_role.get(
            "timeout_seconds",
            task_role.get("timeout_seconds", profile_role.get("timeout_seconds", 1800)),
        )
        data[role] = {
            "command": profile_role["command"],
            "timeout_seconds": timeout,
            "prompt_file": task_role["prompt_file"],
            "environment": {
                **profile_role.get("environment", {}),
                **task_role.get("environment", {}),
            },
        }
    config = core.parse_config(data, base=task.directory, path=task.spec_path)
    return replace(config, hooks=task.plugin)


# ---------------------------------------------------------------------------
# Helpers shared by task plugins
# ---------------------------------------------------------------------------


def regular_single_link(path: Path, label: str) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"missing {label}: {path}") from exc
    if (
        path.is_symlink()
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
    ):
        raise ValueError(f"{label} must be a regular single-link file: {path}")


def tree_digest(source: Path) -> tuple[str, int]:
    """Hash a directory tree's relative paths and file contents."""
    digest = hashlib.sha256()
    file_count = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        digest.update(b"F\x00" + relative.encode() + b"\x00")
        digest.update(path.read_bytes())
        file_count += 1
    return digest.hexdigest(), file_count


def copy_public_tree(source: Path, destination: Path) -> None:
    """Copy a public source tree without retaining symlinks or write access."""
    for path in source.rglob("*"):
        metadata = path.lstat()
        if path.is_symlink():
            target = path.resolve(strict=True)
            try:
                target.relative_to(source)
            except ValueError:
                raise ValueError(
                    f"public reference symlink escapes source: {path}"
                ) from None
        elif not (stat.S_ISREG(metadata.st_mode) or stat.S_ISDIR(metadata.st_mode)):
            raise ValueError(f"unsupported public reference entry: {path}")
    shutil.copytree(source, destination, symlinks=False)
    for path in sorted(destination.rglob("*"), reverse=True):
        executable = path.is_dir() or path.stat().st_mode & 0o111
        os.chmod(path, 0o555 if executable else 0o444)
    os.chmod(destination, 0o555)


def link_public_tree(source: Path, destination: Path) -> None:
    """Hard-link a reviewed tree, tolerating transient network-FS ENOENTs."""
    last_error: shutil.Error | None = None
    for attempt in range(3):
        if destination.exists():
            for current, _directories, _files in os.walk(
                destination, followlinks=False
            ):
                os.chmod(current, 0o700)
            shutil.rmtree(destination)
        try:
            shutil.copytree(source, destination, copy_function=os.link)
            return
        except shutil.Error as error:
            last_error = error
            if attempt == 2:
                break
            time.sleep(0.25 * (attempt + 1))
    assert last_error is not None
    raise last_error


def pinned_workspace_script(base: core.Config, name: str) -> tuple[str, ...]:
    """Pin the one relative ``name`` in the evaluation command to an absolute path.

    The script stays in the task's public workspace, outside every
    worker-writable lane, so a worker cannot replace the evaluator client.
    """
    command = list(base.app.evaluation_command)
    replacements = 0
    for index, part in enumerate(command):
        if Path(part).name != name or Path(part).is_absolute():
            continue
        script = (base.app.workspace / part).resolve(strict=True)
        regular_single_link(script, f"evaluator client {name}")
        command[index] = str(script)
        replacements += 1
    if replacements != 1:
        raise ValueError(f"evaluation command must contain one relative {name}")
    return tuple(command)
