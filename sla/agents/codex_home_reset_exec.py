#!/usr/bin/env python3
"""Prepare a trusted Codex adviser home, then exec one CLI call.

Every call deletes all prior runtime state in the adviser home and restores
the trusted authentication and configuration seeds, so each adviser epoch
starts from a fresh Codex session.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
from pathlib import Path
from typing import Any


def _regular_file(path: Path, label: str) -> Path:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise RuntimeError(f"{label} is unavailable: {path}") from exc
    if path.is_symlink() or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise RuntimeError(f"{label} must be one regular, unlinked file: {path}")
    return path


def _sanitized_auth(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("tokens"), dict):
        return None
    tokens = payload["tokens"]
    required = ("access_token", "account_id", "id_token", "refresh_token")
    if any(not isinstance(tokens.get(key), str) or not tokens[key] for key in required):
        return None
    auth_mode = payload.get("auth_mode")
    last_refresh = payload.get("last_refresh")
    api_key = payload.get("OPENAI_API_KEY")
    if not isinstance(auth_mode, str) or len(auth_mode) > 32:
        return None
    if not isinstance(last_refresh, str) or not re.fullmatch(
        r"[0-9T:Z+.-]{1,64}", last_refresh
    ):
        return None
    if api_key is not None and (not isinstance(api_key, str) or len(api_key) > 512):
        return None
    return {
        "auth_mode": auth_mode,
        "OPENAI_API_KEY": api_key,
        "tokens": {key: tokens[key] for key in required},
        "last_refresh": last_refresh,
    }


def _chown_tree(path: Path, uid: int, gid: int) -> None:
    _set_owner(path, uid, gid)
    for current, directories, files in os.walk(path):
        _set_owner(Path(current), uid, gid)
        for name in directories:
            _set_owner(Path(current) / name, uid, gid)
        for name in files:
            _set_owner(Path(current) / name, uid, gid)


def _set_owner(path: Path, uid: int, gid: int) -> None:
    metadata = path.lstat()
    if (metadata.st_uid, metadata.st_gid) != (uid, gid):
        os.chown(path, uid, gid, follow_symlinks=False)


def exec_command(command: list[str]) -> list[str]:
    """Drop ``--ephemeral`` and ``--color`` options from the adviser command.

    The home is wiped before every call, so the session is fresh regardless;
    this is the exact command form the reference runs executed.
    """
    cleaned: list[str] = []
    skip_next = False
    for part in command:
        if skip_next:
            skip_next = False
            continue
        if part == "--ephemeral":
            continue
        if part == "--color":
            skip_next = True
            continue
        if part.startswith("--color="):
            continue
        cleaned.append(part)
    return cleaned


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", required=True)
    parser.add_argument("--auth-seed", required=True)
    parser.add_argument("--config-seed", required=True)
    parser.add_argument("--exec-uid", type=int)
    parser.add_argument("--exec-gid", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    manager_uid, manager_gid = os.geteuid(), os.getegid()
    if (args.exec_uid is None) != (args.exec_gid is None):
        raise RuntimeError("--exec-uid and --exec-gid must be provided together")
    if manager_uid != 0 and args.exec_uid is not None and (
        args.exec_uid != manager_uid or args.exec_gid != manager_gid
    ):
        raise RuntimeError("a rootless adviser must use the manager's current UID and GID")

    home = Path(args.home)
    try:
        home_metadata = home.lstat()
    except OSError as exc:
        raise RuntimeError(f"advisor home is unavailable: {home}") from exc
    if home.is_symlink() or not stat.S_ISDIR(home_metadata.st_mode):
        raise RuntimeError(f"advisor home must be a real directory: {home}")
    if manager_uid != 0 and home_metadata.st_uid != manager_uid:
        raise RuntimeError(f"advisor home must be owned by the SLA manager: {home}")
    auth_seed = _regular_file(Path(args.auth_seed), "auth seed")
    config_seed = _regular_file(Path(args.config_seed), "config seed")
    if manager_uid != 0:
        for seed in (auth_seed, config_seed):
            metadata = seed.stat()
            if metadata.st_uid not in (0, manager_uid) or metadata.st_mode & 0o022:
                raise RuntimeError(f"advisor seed must be protected by the SLA manager: {seed}")
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise RuntimeError("advisor reset wrapper requires a command")

    refreshed = _sanitized_auth(home / "auth.json")
    for child in list(home.iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
    shutil.copy2(config_seed, home / "config.toml")
    if refreshed is None:
        shutil.copy2(auth_seed, home / "auth.json")
    else:
        (home / "auth.json").write_text(
            json.dumps(refreshed, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    for path in (home / "config.toml", home / "auth.json"):
        _set_owner(path, manager_uid, manager_gid)
        os.chmod(path, 0o600)
    _set_owner(home, manager_uid, manager_gid)
    os.chmod(home, 0o700)
    if args.exec_uid is not None and args.exec_gid is not None:
        _chown_tree(home, args.exec_uid, args.exec_gid)
    final_command = exec_command(command)
    os.execvpe(final_command[0], final_command, os.environ.copy())
    return 126


if __name__ == "__main__":
    raise SystemExit(main())
