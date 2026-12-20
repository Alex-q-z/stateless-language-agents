#!/usr/bin/env python3
"""Public, verifier-free Zig 0.14.0 build check for Git-to-Zig bundles."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


EXPECTED_ZIG_VERSION = "0.14.0"
HEADER_RE = re.compile(r"^=== FILE: (.+?) ===$")
DEFAULT_BUILD_ZIG = """const std = @import(\"std\");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe_mod = b.createModule(.{
        .root_source_file = b.path(\"src/main.zig\"),
        .target = target,
        .optimize = optimize,
    });

    exe_mod.link_libc = true;
    exe_mod.linkSystemLibrary(\"z\", .{});

    const exe = b.addExecutable(.{
        .name = \"git\",
        .root_module = exe_mod,
    });

    b.installArtifact(exe);
}
"""
DEFAULT_BUILD_ZON = """.{
    .name = .zig_git,
    .version = \"0.0.1\",
    .fingerprint = 0xec3c024e4917a8ca,
    .minimum_zig_version = \"0.14.0\",
    .dependencies = .{},
    .paths = .{
        \"build.zig\",
        \"build.zig.zon\",
        \"src\",
    },
}
"""
DEFAULT_MAIN_ZIG = """const std = @import(\"std\");

pub fn main() !void {
    const allocator = std.heap.page_allocator;
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    const stderr = std.io.getStdErr().writer();

    if (args.len < 2) {
        try stderr.print(\"usage: git <command> [<args>]\\n\", .{});
        std.process.exit(1);
    }

    try stderr.print(\"git: '{s}' is not a git command. See 'git --help'.\\n\", .{args[1]});
    std.process.exit(1);
}
"""


def materialize_bundle(bundle: Path, destination: Path) -> None:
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
    files.setdefault("build.zig", DEFAULT_BUILD_ZIG.splitlines())
    files.setdefault("build.zig.zon", DEFAULT_BUILD_ZON.splitlines())
    files.setdefault("src/main.zig", DEFAULT_MAIN_ZIG.splitlines())
    for relative, content in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(content) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build-check a public Git-to-Zig bundle")
    parser.add_argument("bundle", nargs="?", default="candidate.bundle")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    bundle = Path(args.bundle)
    if not bundle.is_file():
        print(f"bundle not found: {bundle}", file=sys.stderr)
        return 2

    version = subprocess.run(
        ["zig", "version"], capture_output=True, text=True, timeout=10, check=False
    )
    if version.returncode != 0 or version.stdout.strip() != EXPECTED_ZIG_VERSION:
        found = version.stdout.strip() or version.stderr.strip() or "unknown"
        print(f"expected Zig {EXPECTED_ZIG_VERSION}, found {found}", file=sys.stderr)
        return 2

    try:
        with tempfile.TemporaryDirectory(prefix="sla-git-zig-public-build-") as temporary:
            project = Path(temporary) / "zig-port"
            project.mkdir()
            materialize_bundle(bundle, project)
            environment = os.environ.copy()
            environment["ZIG_GLOBAL_CACHE_DIR"] = str(Path(temporary) / "zig-cache")
            completed = subprocess.run(
                ["zig", "build", "-Doptimize=ReleaseSafe"],
                cwd=project,
                env=environment,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
            if completed.stdout:
                print(completed.stdout, end="")
            if completed.stderr:
                print(completed.stderr, end="", file=sys.stderr)
            if completed.returncode != 0:
                return completed.returncode
            if not (project / "zig-out/bin/git").is_file():
                print("build succeeded but zig-out/bin/git is missing", file=sys.stderr)
                return 2
    except (OSError, UnicodeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"public build check failed: {exc}", file=sys.stderr)
        return 2

    print(f"public_build_check: ok (zig={EXPECTED_ZIG_VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
