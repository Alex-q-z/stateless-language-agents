#!/usr/bin/env python3
"""Download the pinned public Git reference and Zig compiler; no model calls."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

COMMIT = "111464af7933002a9192240798cbcf65d2790296"
GIT_DIGEST = "0193e1154549464759869456d06f2c03e04fa5d925a72a76a4fc1ffc7c8a6b8b"
ZIG_DIGEST = "473ec26806133cf4d1918caf1a410f8403a13d979726a9045b421b685031a982"
ZIG_NAME = "zig-linux-x86_64-0.14.0"
# Root-managed workers run as a separate account that cannot enter root's home.
TOOLCHAINS = (
    Path("/opt/sla/toolchains") if os.geteuid() == 0
    else Path.home() / ".local/share/sla/toolchains"
)


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(b"F\0" + path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_git(root: Path) -> None:
    if not root.is_dir() or tree_digest(root) != GIT_DIGEST:
        raise RuntimeError(f"Git public reference digest mismatch: {root}")


def verify_zig(root: Path) -> None:
    result = subprocess.run([str(root / "zig"), "version"], check=True, capture_output=True, text=True)
    if result.stdout.strip() != "0.14.0":
        raise RuntimeError(f"expected Zig 0.14.0 at {root}")


def protect(root: Path) -> None:
    for path in (root, *root.rglob("*")):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o022)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-root", type=Path, default=Path(os.environ.get("SLA_FRONTIER_SWE_GIT_PUBLIC_ROOT", Path.home() / ".cache/sla/frontier-public/git-2.47.0-v4")))
    parser.add_argument("--zig-root", type=Path, default=Path(os.environ.get("SLA_FRONTIER_SWE_GIT_ZIG_ROOT", TOOLCHAINS / ZIG_NAME)))
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        parser.error("the reviewed Zig archive requires Linux x86_64")
    git_root, zig_root = args.git_root.expanduser().absolute(), args.zig_root.expanduser().absolute()
    # Validate existing assets before downloading; never replace an existing tree.
    for root, verify in ((git_root, verify_git), (zig_root, verify_zig)):
        if root.exists():
            verify(root)
            if root.stat().st_uid not in (0, os.geteuid()) or root.stat().st_mode & 0o022:
                raise RuntimeError(f"asset root must be manager/root-owned without group/other write access: {root}")
    if not git_root.exists():
        git_root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".git-public-", dir=git_root.parent) as raw:
            work = Path(raw)
            relative = "tasks/git-to-zig/environment/git-src"
            commands = (
                ["init", "-q"],
                ["remote", "add", "origin", "https://github.com/Proximal-Labs/frontier-swe.git"],
                # Older Git (< 2.27) only allows --filter once the repo is marked partial.
                ["config", "core.repositoryformatversion", "1"],
                ["config", "remote.origin.promisor", "true"],
                ["config", "remote.origin.partialclonefilter", "blob:none"],
                ["config", "extensions.partialClone", "origin"],
                ["sparse-checkout", "init", "--cone"],
                ["sparse-checkout", "set", relative],
                ["fetch", "-q", "--filter=blob:none", "--depth", "1", "origin", COMMIT],
                ["checkout", "-q", "FETCH_HEAD"],
            )
            for command in commands:
                subprocess.run(["git", "-C", str(work), *command], check=True)
            verify_git(work / relative)
            # Dereference Git's public internal symlink, matching the runtime copy.
            shutil.copytree(work / relative, work / "verified", symlinks=False)
            protect(work / "verified")
            (work / "verified").rename(git_root)
    if not zig_root.exists():
        zig_root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".zig-", dir=zig_root.parent) as raw:
            work = Path(raw)
            archive = work / "zig.tar.xz"
            urllib.request.urlretrieve(f"https://ziglang.org/download/0.14.0/{ZIG_NAME}.tar.xz", archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIG_DIGEST:
                raise RuntimeError("Zig archive SHA-256 mismatch")
            # Only this exact verified archive is extracted.
            with tarfile.open(archive) as source:
                source.extractall(work, filter="data")
            verify_zig(work / ZIG_NAME)
            protect(work / ZIG_NAME)
            (work / ZIG_NAME).rename(zig_root)
    print(f"export SLA_FRONTIER_SWE_GIT_PUBLIC_ROOT={shlex.quote(str(git_root))}")
    print(f"export SLA_FRONTIER_SWE_GIT_ZIG_ROOT={shlex.quote(str(zig_root))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
