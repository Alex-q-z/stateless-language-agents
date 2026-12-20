#!/usr/bin/env python3
"""Reset a Claude Code adviser home, then exec one stateless CLI call."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sla.agents.claude_oauth_broker import sync_claude_credentials


def _regular_file(path: Path, label: str) -> Path:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise RuntimeError(f"{label} is unavailable: {path}") from exc
    if path.is_symlink() or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise RuntimeError(f"{label} must be one regular, unlinked file: {path}")
    return path


def _write_private_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _manager_owned(path)
    os.chmod(path, 0o600)


def _manager_owned(path: Path) -> None:
    metadata = path.lstat()
    if (metadata.st_uid, metadata.st_gid) != (os.geteuid(), os.getegid()):
        os.chown(path, os.geteuid(), os.getegid(), follow_symlinks=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", required=True)
    parser.add_argument("--credentials-seed", required=True)
    parser.add_argument("--mcp-seed", required=True)
    parser.add_argument("--credentials-source", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    home = Path(args.home)
    try:
        home_metadata = home.lstat()
    except OSError as exc:
        raise RuntimeError(f"adviser home is unavailable: {home}") from exc
    if home.is_symlink() or not stat.S_ISDIR(home_metadata.st_mode):
        raise RuntimeError(f"adviser home must be a real directory: {home}")
    if os.geteuid() != 0 and (
        home_metadata.st_uid != os.geteuid() or home_metadata.st_mode & 0o077
    ):
        raise RuntimeError(f"adviser home must be private to the SLA manager: {home}")
    credential_seed = _regular_file(Path(args.credentials_seed), "credential seed")
    mcp_seed = _regular_file(Path(args.mcp_seed), "MCP seed")
    credential_source = _regular_file(
        Path(args.credentials_source), "canonical credential source"
    )
    if os.geteuid() != 0:
        for seed in (credential_seed, mcp_seed, credential_source):
            metadata = seed.stat()
            if metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077:
                raise RuntimeError(f"adviser seed must be private to the SLA manager: {seed}")
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise RuntimeError("adviser reset wrapper requires a command")

    credentials = sync_claude_credentials(
        credential_source,
        (credential_seed,),
    )
    for child in list(home.iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
    _write_private_json(home / ".credentials.json", credentials)
    shutil.copy2(mcp_seed, home / "empty-mcp.json")
    _manager_owned(home / "empty-mcp.json")
    os.chmod(home / "empty-mcp.json", 0o600)
    _manager_owned(home)
    os.chmod(home, 0o700)
    os.execvpe(command[0], command, os.environ.copy())
    return 126


if __name__ == "__main__":
    raise SystemExit(main())
