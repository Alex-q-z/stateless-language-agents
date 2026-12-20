#!/usr/bin/env python3
"""Verifier-free structural check for public Dart-to-Haskell bundle gates."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


HEADER_RE = re.compile(r"^=== FILE: (.+?) ===$")


def parse_bundle(bundle: Path) -> dict[str, str]:
    files: dict[str, list[str]] = {}
    current: str | None = None
    lines: list[str] = []

    def flush() -> None:
        nonlocal current, lines
        if current is None:
            return
        relative = Path(current)
        if relative.is_absolute() or ".." in relative.parts or not current.strip():
            raise ValueError(f"invalid bundle path: {current!r}")
        if current in files:
            raise ValueError(f"duplicate bundle path: {current!r}")
        files[current] = list(lines)
        current = None
        lines = []

    for line in bundle.read_text(encoding="utf-8").splitlines():
        match = HEADER_RE.match(line)
        if match:
            flush()
            current = match.group(1).strip()
        elif line.strip() == "=== END FILE ===":
            if current is None:
                raise ValueError("bundle has an unmatched END FILE marker")
            flush()
        elif current is None:
            if line.strip():
                raise ValueError(f"content outside bundle file section: {line[:120]!r}")
        else:
            lines.append(line)
    flush()
    return {name: "\n".join(content) + "\n" for name, content in files.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check public Dart/Haskell project gates")
    parser.add_argument("bundle", nargs="?", default="candidate.bundle")
    args = parser.parse_args()
    bundle = Path(args.bundle)
    if not bundle.is_file():
        print(f"bundle not found: {bundle}", file=sys.stderr)
        return 2
    try:
        files = parse_bundle(bundle)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"public project check failed: {exc}", file=sys.stderr)
        return 2

    cabal_files = [name for name in files if name.endswith(".cabal")]
    haskell_files = [name for name in files if name.endswith(".hs")]
    errors: list[str] = []
    if len(cabal_files) != 1:
        errors.append("bundle must contain exactly one .cabal file")
    if "app/Main.hs" not in files:
        errors.append("bundle must contain app/Main.hs")
    if len(haskell_files) < 3:
        errors.append("official anti-cheat requires at least three Haskell source files")
    if cabal_files:
        cabal = files[cabal_files[0]].lower()
        if "executable dart-style" not in cabal:
            errors.append("Cabal file must declare executable dart-style")
        if "build-type: custom" in cabal:
            errors.append("custom Setup/build hooks are outside the reviewed project shape")
    forbidden_suffixes = (".o", ".a", ".so", ".dylib", ".dill", ".snapshot")
    forbidden = [name for name in files if name.lower().endswith(forbidden_suffixes)]
    if forbidden:
        errors.append("generated or runtime artifacts are forbidden: " + ", ".join(forbidden))

    if errors:
        for error in errors:
            print(f"public_project_check: {error}", file=sys.stderr)
        return 2
    expected_tools = {"ghc": "9.6.7", "cabal": "3.14.1.1"}
    for executable, expected in expected_tools.items():
        try:
            completed = subprocess.run(
                [executable, "--numeric-version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except OSError as exc:
            print(f"public_project_check: missing {executable}: {exc}", file=sys.stderr)
            return 2
        found = completed.stdout.strip()
        if completed.returncode != 0 or found != expected:
            print(
                f"public_project_check: expected {executable} {expected}, found {found or 'unknown'}",
                file=sys.stderr,
            )
            return 2

    try:
        with tempfile.TemporaryDirectory(prefix="sla-dart-haskell-public-build-") as raw:
            project = Path(raw) / "dart-style"
            project.mkdir()
            for relative, content in files.items():
                target = project / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            environment = os.environ.copy()
            environment["HOME"] = str(Path(raw) / "home")
            Path(environment["HOME"]).mkdir()
            build = subprocess.run(
                ["cabal", "build", "all", "--offline"],
                cwd=project,
                env=environment,
                capture_output=True,
                text=True,
                timeout=1200,
                check=False,
            )
            if build.returncode != 0:
                if build.stdout:
                    print(build.stdout, end="", file=sys.stderr)
                if build.stderr:
                    print(build.stderr, end="", file=sys.stderr)
                return build.returncode or 2
            binary = subprocess.run(
                ["cabal", "list-bin", "exe:dart-style", "--offline"],
                cwd=project,
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if binary.returncode != 0 or not Path(binary.stdout.strip()).is_file():
                print("public_project_check: dart-style binary not produced", file=sys.stderr)
                return 2
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"public_project_check: build failed: {exc}", file=sys.stderr)
        return 2
    print(
        "public_project_check: ok "
        f"(haskell_files={len(haskell_files)}, ghc=9.6.7, cabal=3.14.1.1)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
