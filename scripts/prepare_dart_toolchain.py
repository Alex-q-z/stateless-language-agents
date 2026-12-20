#!/usr/bin/env python3
"""Extract only the public GHC/Cabal toolchain from the pinned task image.

Requires a working Docker client/daemon for first-time setup, not for SLA runs.
The image is never started. Existing valid installations are reused unchanged.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMAGE = "ghcr.io/proximal-labs/frontier-swe/dart-style-haskell@sha256:c0d816853d0bdbda0761c000edca9e7f10a2c3926e7d7ff66e96ecf38903eb8d"
GHC_PREFIX = "/opt/ghc/9.6.7"
STORE_PREFIX = "/root/.local/state/cabal/store"
# Root-managed workers run as a separate account that cannot enter root's home.
TOOLCHAINS = (
    Path("/opt/sla/toolchains") if os.geteuid() == 0
    else Path.home() / ".local/share/sla/toolchains"
)


def relocate(staging: Path, destination: Path) -> None:
    replacements = ((STORE_PREFIX, str(destination / "cabal/store")), (GHC_PREFIX, str(destination)))
    # GHC launch scripts and textual package metadata embed their install prefix.
    # ELF libraries are left byte-for-byte intact; ghc-pkg rebuilds binary caches.
    for path in staging.rglob("*"):
        if path.is_symlink():
            old = os.readlink(path)
            new = old
            for before, after in replacements:
                new = new.replace(before, after)
            if new != old:
                path.unlink()
                path.symlink_to(new)
        elif path.is_file() and path.stat().st_size < 2_000_000:
            original = path.read_bytes()
            if b"\0" in original:
                continue
            replaced = original
            for before, after in replacements:
                replaced = replaced.replace(before.encode(), after.encode())
            if replaced != original:
                path.chmod(path.stat().st_mode | 0o200)
                path.write_bytes(replaced)


def verify(root: Path) -> None:
    from sla.tasks import load_task
    previous = os.environ.get("SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT")
    try:
        os.environ["SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT"] = str(root)
        task = load_task("frontier-swe/dart-haskell")
        task.plugin.require_task_toolchain(task)
        config = root / "cabal/config/runtime-config"
        if not config.is_file() or f"store-dir: {root / 'cabal/store'}" not in config.read_text():
            raise RuntimeError(f"Cabal runtime-config does not point to this toolchain: {config}")
    finally:
        if previous is None:
            os.environ.pop("SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT", None)
        else:
            os.environ["SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT"] = previous


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT", TOOLCHAINS / "ghc-9.6.7")))
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        parser.error("the reviewed task image requires Linux x86_64")
    root = args.root.expanduser().absolute()
    if any(character.isspace() for character in str(root)) or any(character in str(root) for character in ('"', "'", "`", "$", "\\")):
        parser.error("toolchain path contains characters incompatible with GHC shell wrappers")
    if root.exists():
        verify(root)
    else:
        if shutil.which("docker") is None:
            parser.error("first-time toolchain extraction requires Docker; existing reviewed installations can be reused with --root")
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "pull", "--platform", "linux/amd64", IMAGE], check=True)
        container = subprocess.check_output(["docker", "create", "--platform", "linux/amd64", IMAGE], text=True).strip()
        try:
            with tempfile.TemporaryDirectory(prefix=".dart-toolchain-", dir=root.parent) as raw:
                staging = Path(raw) / "toolchain"
                staging.mkdir()
                subprocess.run(["docker", "cp", f"{container}:{GHC_PREFIX}/.", str(staging)], check=True)
                subprocess.run(["docker", "cp", "-L", f"{container}:/usr/local/bin/cabal", str(staging / "bin/cabal")], check=True)
                store = staging / "cabal/store"
                store.mkdir(parents=True)
                subprocess.run(["docker", "cp", f"{container}:{STORE_PREFIX}/.", str(store)], check=True)
                relocate(staging, root)
                config = staging / "cabal/config/runtime-config"
                config.parent.mkdir(parents=True)
                config.write_text(f"active-repositories: none\nstore-dir: {root / 'cabal/store'}\n")
                for path in (staging, *staging.rglob("*")):
                    if not path.is_symlink():
                        path.chmod((path.stat().st_mode | 0o200) & ~0o022)
                staging.rename(root)
            # Relocated wrappers need their final path before rebuilding caches.
            package_dbs = (root / "lib/ghc-9.6.7/lib/package.conf.d", root / "cabal/store/ghc-9.6.7/package.db")
            for database in package_dbs:
                subprocess.run([str(root / "bin/ghc-pkg"), "recache", "--package-db", str(database)], check=True)
            verify(root)
            subprocess.run([str(root / "bin/ghc"), "-package-db", str(package_dbs[1]), "-package", "heap", "-e", 'putStrLn "offline package check passed"'], check=True)
        except BaseException:
            # Only remove the destination created by this invocation, never a pre-existing tree.
            if root.exists():
                shutil.rmtree(root)
            raise
        finally:
            subprocess.run(["docker", "rm", container], check=False, stdout=subprocess.DEVNULL)
    print(f"export SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT={shlex.quote(str(root))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
