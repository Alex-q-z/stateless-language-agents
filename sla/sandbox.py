"""Host-user setup and namespace isolation for native SLA agents.

Ordinary users keep their own host UID. Bubblewrap supplies the mount, process,
and IPC boundaries previously provided in part by the separate worker account;
Landlock and seccomp remain responsible for filesystem and network policy.
"""
from __future__ import annotations

import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any
from types import SimpleNamespace


def private_directory(path: Path) -> Path:
    """Create manager-owned state without trusting a shared cache symlink."""
    path = path.expanduser().absolute()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata = path.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
        raise RuntimeError(f"runtime directory must be owned by the current user: {path}")
    path.chmod(0o700)
    return path.resolve()


def user_cache_directory() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return private_directory(base / "sla" / "native")


def agent_state_directory() -> Path:
    override = os.environ.get("SLA_AGENT_STATE_ROOT")
    if override:
        path = Path(override).expanduser()
        return path.resolve() if os.geteuid() == 0 else private_directory(path)
    if os.geteuid() == 0:
        return Path("/var/lib/sla-agent-state")
    base = Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local/state")))
    # Claude's credential refresh lock shares this parent with both runtimes.
    # mkdir(parents=True) alone would create the intermediate sla/ as 0755,
    # causing a later Claude launch to reject state first created by Codex.
    state_namespace = private_directory(base / "sla")
    return private_directory(state_namespace / "agent-state")


def require_rootless_bubblewrap() -> Path:
    executable = shutil.which("bwrap")
    if not executable:
        raise RuntimeError(
            "Non-root native SLA requires bubblewrap (bwrap) on PATH, Linux "
            "Landlock ABI 4+, and unprivileged user namespaces. See README setup."
        )
    command = [
        executable, "--unshare-user", "--unshare-pid", "--unshare-ipc",
        "--unshare-uts", "--disable-userns", "--die-with-parent",
        "--cap-drop", "ALL", "--ro-bind", "/", "/", "--proc", "/proc",
        "--dev", "/dev", "--", "/bin/true",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(
            "This host blocks the user/PID/mount namespaces required by non-root "
            "native SLA, or its bubblewrap lacks the required options. Use a "
            "Linux host/container that permits unprivileged namespaces; SLA will "
            "not disable isolation or invoke sudo. Probe: " + result.stderr.strip()
        )
    return Path(executable).absolute()


def worker_identity(isolation_user: str, default_user: str) -> tuple[Any, Path | None]:
    if os.geteuid() != 0:
        account = pwd.getpwuid(os.geteuid())
        user = SimpleNamespace(pw_name=account.pw_name, pw_uid=os.geteuid(), pw_gid=os.getegid())
        if isolation_user not in (default_user, user.pw_name):
            raise ValueError("non-root SLA uses the invoking user's UID; no extra account is needed")
        return user, require_rootless_bubblewrap()
    try:
        user = pwd.getpwnam(isolation_user)
    except KeyError as error:
        raise RuntimeError(
            f"legacy root mode requires isolation user {isolation_user!r}; "
            "run SLA as an ordinary user to use rootless isolation instead"
        ) from error
    if user.pw_uid == 0:
        raise ValueError("legacy root mode requires a non-root isolation user")
    return user, None


def require_worker_environment_identity(
    environment: dict[str, str], default_user: str
) -> None:
    """Match the command's account to the identity selected by the native runtime."""
    expected_user = (
        pwd.getpwuid(os.geteuid()).pw_name
        if environment.get("SLA_NATIVE_ROOTLESS") == "1"
        else default_user
    )
    if environment.get("USER") != expected_user:
        raise ValueError(
            f"[worker] native command is not assigned to {expected_user!r}"
        )


def command_installation(name: str) -> tuple[str, tuple[Path, ...]]:
    """Expose executable installations, never the invoking user's entire home."""
    names = [name]
    # npm-installed CLIs use /usr/bin/env node and spawn package-local binaries.
    if shutil.which("node"):
        names.append("node")
    # Git may be installed separately from the CLI (for example in ~/.local).
    # Preserve the selected executable rather than silently choosing system Git.
    if shutil.which("git"):
        names.append("git")
    directories: list[str] = []
    # uv/pyenv may keep the venv interpreter and stdlib outside /usr and
    # sys.prefix. Expose that installation, not its enclosing user home.
    readable: list[Path] = [Path(sys.base_prefix).resolve()]
    for executable in names:
        found = shutil.which(executable)
        if not found:
            raise RuntimeError(f"{executable} is unavailable on PATH; install it for your user")
        original = Path(found).absolute()
        resolved = original.resolve(strict=True)
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise RuntimeError(f"executable is unavailable: {original}")
        directories.append(str(original.parent))
        package_root = next((p for p in resolved.parents if p.name == "node_modules"), None)
        readable.append(package_root or resolved)
        if executable == "git":
            result = subprocess.run(
                [str(original), "--exec-path"], capture_output=True, text=True,
                timeout=15, check=True,
            )
            exec_path = Path(result.stdout.strip()).expanduser()
            if not exec_path.is_absolute() or (exec_path.exists() and not exec_path.is_dir()):
                raise RuntimeError(f"Git reported an invalid executable directory: {exec_path}")
            resources = [exec_path.resolve()]
            # Templates live outside git-core in both lib/ and libexec/ layouts.
            # Do not expose the whole prefix, which might be HOME or ~/.local.
            if resolved.parent.name == "bin":
                resources.append(resolved.parent.parent / "share" / "git-core")
            for resource in resources:
                resource = resource.resolve()
                home = Path.home().resolve()
                if resource == home or resource in home.parents:
                    raise RuntimeError(f"Git resources must not expose the user's home: {resource}")
                if resource.exists():
                    readable.append(resource)
    # Preserve precedence among the selected installations too: a CLI's bin/
    # can contain a different Git or Node than the one selected by the user.
    path_order = list(dict.fromkeys(
        os.path.abspath(part) for part in os.environ.get("PATH", os.defpath).split(os.pathsep)
    ))
    directories.sort(key=lambda directory: (
        path_order.index(directory) if directory in path_order else len(path_order)
    ))
    directories.extend((str(Path(sys.prefix) / "bin"), "/usr/local/bin", "/usr/bin", "/bin"))
    return ":".join(dict.fromkeys(directories)), tuple(dict.fromkeys(readable))


# ---------------------------------------------------------------------------
# Restricted toolset: grant named programs instead of all of /usr
# ---------------------------------------------------------------------------

SYSTEM_COMMAND_DIRECTORIES = (Path("/usr/local/bin"), Path("/usr/bin"), Path("/usr/sbin"))
SYSTEM_LIBRARY_DIRECTORIES = (
    Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib64"), Path("/usr/lib"),
)
# Opened at run time, so ldd does not list them; or needed to link against libc.
RUNTIME_LIBRARY_PATTERNS = (
    "ld-linux*.so*", "libnss_*.so*", "libresolv*.so*", "libstdc++.so.*", "libgcc_s.so*",
    "libatomic.so.*", "libdl.so*", "libpthread.so*", "librt.so*", "libm.so*", "libmvec.so*",
    "libutil.so*", "libc.so*", "*crt[1in].o", "libc.a", "libc_nonshared.a", "libm.a", "libm-*.a",
    "libmvec.a", "libpthread.a", "libpthread_nonshared.a", "libdl.a", "librt.a", "libutil.a",
    "gconv", "ldscripts", "perl", "perl-base", "perl5",
)
RUNTIME_DATA_DIRECTORIES = (
    "/usr/include", "/usr/lib/git-core", "/usr/libexec/git-core", "/usr/lib/locale",
    "/usr/share/ca-certificates", "/usr/share/git-core", "/usr/share/locale",
    "/usr/share/misc", "/usr/share/perl", "/usr/share/perl5", "/usr/share/terminfo",
    "/usr/share/zoneinfo", "/usr/lib/terminfo",
)
COMPILER_OR_PYTHON = re.compile(
    r"(?:^|[-_])(?:gcc|g\+\+|cc|c\+\+|c89|c99|cpp|cc1|cc1plus|clang|clang\+\+|gfortran|tcc|python)"
    r"[-.\d]*(?:$|-(?:ar|nm|ranlib|config))"
)
# A string every libexpat build carries, including copies linked into Python.
LIBEXPAT_MARKER = b"unclosed CDATA section"


def _shared_libraries(programs: list[Path]) -> dict[Path, set[Path]]:
    """Map trusted system programs to the shared libraries ldd resolves."""
    if not programs:
        return {}
    # A second operand makes ldd print a "path:" header even for one program.
    completed = subprocess.run(
        ["ldd", *map(str, programs), "/bin/sh"], capture_output=True, text=True,
        timeout=120, check=False, env={"PATH": os.defpath, "LC_ALL": "C"},
    )
    libraries: dict[Path, set[Path]] = {}
    current: set[Path] = set()
    for line in completed.stdout.splitlines():
        if not line[:1].isspace() and line.endswith(":"):
            current = libraries.setdefault(Path(line[:-1]), set())
        elif match := re.search(r"(/\S+) \(0x", line):
            current.add(Path(match.group(1)))
    return libraries


def _contains_libexpat(path: Path) -> bool:
    return path.is_file() and LIBEXPAT_MARKER in path.read_bytes()


def restricted_read_paths(commands: frozenset[str], programs: list[Path]) -> list[Path]:
    """Return the only /usr paths a worker limited to ``commands`` may read.

    Landlock rules are additive, so a compiler cannot be subtracted from a grant
    on /usr. Each allowed program is granted with the libraries it loads. Programs
    that resolve to a compiler or Python, or that load libexpat, are left out.
    ``programs`` (the agent CLI, Node, Git) contribute only their libraries.
    """
    candidates = list(dict.fromkeys(
        (directory / command).resolve()
        for directory in SYSTEM_COMMAND_DIRECTORIES
        for command in sorted(commands)
        if (directory / command).is_file()
    ))
    candidates = [path for path in candidates if not COMPILER_OR_PYTHON.search(path.name)]
    libraries = _shared_libraries([*candidates, *programs])
    granted: dict[Path, None] = {}
    for path in candidates:
        needed = {library.resolve() for library in libraries.get(path, ())}
        if any(_contains_libexpat(item) for item in (path, *needed)):
            continue
        granted.update(dict.fromkeys((path, *sorted(needed))))
    for program in programs:
        granted.update(dict.fromkeys(
            library.resolve() for library in sorted(libraries.get(program, ()))
        ))
    for directory in SYSTEM_LIBRARY_DIRECTORIES:
        for pattern in RUNTIME_LIBRARY_PATTERNS:
            granted.update(dict.fromkeys(
                path.resolve() for path in sorted(directory.glob(pattern)) if path.exists()
            ))
    granted.update(dict.fromkeys(
        Path(path).resolve() for path in RUNTIME_DATA_DIRECTORIES if Path(path).is_dir()
    ))
    for path in granted:
        for item in path.rglob("*") if path.is_dir() else (path,):
            if item.suffix != ".h" and not item.is_symlink() and _contains_libexpat(item):
                raise RuntimeError(f"restricted worker toolset would expose libexpat: {item}")
    return list(granted)


def worker_toolset(
    runtime: Any, commands_file: str, agent_command: str
) -> tuple[list[Path], str | None]:
    """Return readable system/CLI paths and, when restricted, the worker's PATH.

    Without ``commands_file`` workers read all of /usr and the manager's Python.
    With it they get those commands, the agent CLI, Node and Git, and no Python.
    """
    installations = list(getattr(runtime, "executable_read_paths", ()))
    if not commands_file:
        return [Path("/usr"), Path(sys.prefix), *installations], None
    commands = frozenset(
        line for line in Path(commands_file).read_text().splitlines()
        if line and not line.startswith("#")
    )
    python_roots = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
    installations = [
        path for path in installations
        if path.resolve() not in python_roots and path not in Path("/usr/bin").parents
        and path != Path("/usr/bin")
    ]
    # Python's bin/ may precede the CLI's directory on PATH or even contain it.
    # Link the selected executables from one place so nothing there shadows a
    # granted system command.
    links = runtime.root / "restricted-bin"
    links.mkdir(mode=0o755, exist_ok=True)
    links.chmod(0o755)
    # A separate worker account cannot enter root's home, so in root mode use the
    # shared system-wide CLI rather than the manager's own.
    search = None if getattr(runtime, "bubblewrap", None) else "/usr/local/bin:/usr/bin:/bin"
    selected = []
    for name in (agent_command, "node", "git"):
        if found := shutil.which(name, path=search):
            target = Path(found).resolve()
            selected.append(target)
            # The CLI starts helpers shipped beside it, so grant its whole package.
            package = next(
                (
                    p for p in target.parents
                    if p.name == "node_modules" or (p / "codex-package.json").is_file()
                ),
                target,
            )
            if package not in installations:
                installations.append(package)
            if not (links / name).is_symlink():
                (links / name).symlink_to(target)
    readable = [*restricted_read_paths(commands, selected), *installations]
    return readable, f"{links}:/usr/local/bin:/usr/bin:/bin"


def worker_command(
    runtime: Any,
    *,
    readable: list[Path],
    writable: list[Path],
    protected: list[Path],
    command: list[str],
    cwd: Path,
) -> list[str]:
    """Wrap the same CLI and Landlock policy in the selected host isolation."""
    bubblewrap = getattr(runtime, "bubblewrap", None)
    confined = [str(runtime.helper)]
    if bubblewrap is not None:
        confined.append("--isolate-ipc")
    for path in readable:
        confined.extend(("--ro", str(path)))
    for path in writable:
        confined.extend(("--rw", str(path)))
    for device in (Path("/dev/null"), Path("/dev/zero")):
        if device.exists():
            confined.extend(("--rw", str(device)))
    confined.extend(("--connect-port", str(runtime.proxy_port), "--bind-port", "0", "--", *command))
    if bubblewrap is None:
        setpriv = shutil.which("setpriv")
        if not setpriv:
            raise RuntimeError("setpriv is required for the legacy separate-UID runtime")
        return [
            setpriv, "--reuid", str(runtime.uid), "--regid", str(runtime.gid),
            "--init-groups", "--no-new-privs", "--", *confined,
        ]
    wrapped = [
        str(bubblewrap), "--unshare-user", "--unshare-pid", "--unshare-ipc",
        "--unshare-uts", "--disable-userns", "--die-with-parent", "--cap-drop", "ALL",
        "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
    ]
    for path in writable:
        wrapped.extend(("--bind", str(path), str(path)))
    # Read-only submounts prevent same-UID chmod/unlink attacks on public files,
    # including hardlinks to the trusted public template outside this lane.
    for path in protected:
        if path.is_symlink():
            raise ValueError(f"protected sandbox path must not be a symlink: {path}")
        wrapped.extend(("--ro-bind", str(path), str(path)))
    wrapped.extend(("--chdir", str(cwd), "--", *confined))
    return wrapped
