"""Manager-owned, cross-run broker for rotating Claude Code OAuth credentials."""

from __future__ import annotations

import fcntl
import json
import os
import pwd
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable


FORBIDDEN_API_ENVIRONMENT = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)
DEFAULT_LOCK_PATH = Path("/var/lock/sla-claude-oauth.lock")
REFRESH_MARGIN_MS = 60 * 60 * 1000


def _default_lock_path() -> Path:
    if os.geteuid() == 0:
        return DEFAULT_LOCK_PATH
    # Adviser wrappers replace HOME with a per-run directory. Use the account's
    # stable home so independent runs still serialize rotating refresh tokens.
    configured = os.environ.get("XDG_STATE_HOME", "")
    state_root = (
        Path(configured) if configured and Path(configured).is_absolute()
        else Path(pwd.getpwuid(os.geteuid()).pw_dir) / ".local/state"
    )
    return state_root / "sla" / "claude-oauth.lock"


def sanitized_claude_credentials(path: Path) -> dict[str, Any] | None:
    try:
        metadata = path.lstat()
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if path.is_symlink() or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        return None
    # Claude Code 2.1.226 added a sibling `organizationUuid` top-level key and
    # dropped `refreshTokenExpiresAt` from the on-disk credential file; older
    # CLI versions wrote exactly {"claudeAiOauth": {...}} with that field
    # present. 2.1.353 added account metadata inside claudeAiOauth. Validate the
    # fields SLA uses and leave any others out of the copies given to agents.
    if not isinstance(payload, dict) or "claudeAiOauth" not in payload:
        return None
    oauth = payload["claudeAiOauth"]
    if not isinstance(oauth, dict):
        return None
    allowed = {
        "accessToken",
        "refreshToken",
        "expiresAt",
        "refreshTokenExpiresAt",
        "scopes",
        "subscriptionType",
        "rateLimitTier",
    }
    oauth = {key: value for key, value in oauth.items() if key in allowed}
    for key in ("accessToken", "refreshToken"):
        if not isinstance(oauth.get(key), str) or not 1 <= len(oauth[key]) <= 16_384:
            return None
    if type(oauth.get("expiresAt")) is not int or not 0 <= oauth["expiresAt"] <= 10**16:
        return None
    if "refreshTokenExpiresAt" in oauth:
        refresh_expiry = oauth["refreshTokenExpiresAt"]
        if type(refresh_expiry) is not int or not 0 <= refresh_expiry <= 10**16:
            return None
        if refresh_expiry <= int(time.time() * 1000):
            return None
    scopes = oauth.get("scopes")
    if (
        not isinstance(scopes, list)
        or len(scopes) > 32
        or any(not isinstance(item, str) or len(item) > 256 for item in scopes)
    ):
        return None
    for key, limit in (("subscriptionType", 64), ("rateLimitTier", 128)):
        if not isinstance(oauth.get(key), str) or not 1 <= len(oauth[key]) <= limit:
            return None
    return {"claudeAiOauth": {key: oauth[key] for key in sorted(oauth)}}


def _atomic_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        metadata = temporary.stat()
        if (metadata.st_uid, metadata.st_gid) != (os.geteuid(), os.getegid()):
            os.chown(temporary, os.geteuid(), os.getegid())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _refresh_credentials(source: Path, current: dict[str, Any]) -> dict[str, Any]:
    claude = shutil.which("claude")
    if not claude:
        raise RuntimeError("Claude Code executable is unavailable for OAuth refresh")
    with tempfile.TemporaryDirectory(prefix="sla-claude-oauth-", dir="/var/tmp") as tmp:
        home = Path(tmp)
        forced = json.loads(json.dumps(current))
        forced["claudeAiOauth"]["expiresAt"] = 0
        _atomic_private_json(home / ".credentials.json", forced)
        environment = os.environ.copy()
        for name in FORBIDDEN_API_ENVIRONMENT:
            environment.pop(name, None)
        environment.update(
            {
                "HOME": str(home),
                "CLAUDE_CONFIG_DIR": str(home),
            }
        )
        completed = subprocess.run(
            [
                claude,
                "--print",
                "--model",
                "claude-opus-4-8",
                "--effort",
                "high",
                "--tools",
                "",
                "--disable-slash-commands",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--mcp-config",
                '{"mcpServers":{}}',
                "--setting-sources",
                "",
                "--permission-mode",
                "dontAsk",
                "--no-chrome",
                "--safe-mode",
                "--output-format",
                "text",
                "Reply with exactly SLA_CLAUDE_AUTH_REFRESHED.",
            ],
            cwd="/var/tmp",
            env=environment,
            text=True,
            capture_output=True,
            timeout=300,
            check=False,
        )
        refreshed = sanitized_claude_credentials(home / ".credentials.json")
        now_ms = int(time.time() * 1000)
        if (
            refreshed is None
            or refreshed["claudeAiOauth"]["expiresAt"] <= now_ms + 2 * 60 * 60 * 1000
        ):
            detail = (completed.stderr or completed.stdout).strip()[:500]
            raise RuntimeError(f"Claude OAuth refresh failed: {detail or 'no valid token'}")
        # Keep metadata the CLI stored beside the tokens in the user's own file.
        original = json.loads(source.read_text(encoding="utf-8"))
        oauth = {**original["claudeAiOauth"], **refreshed["claudeAiOauth"]}
        _atomic_private_json(source, {**original, "claudeAiOauth": oauth})
        return refreshed


def sync_claude_credentials(
    source: Path,
    destinations: Iterable[Path] = (),
    *,
    lock_path: Path | None = None,
    refresh_margin_ms: int = REFRESH_MARGIN_MS,
) -> dict[str, Any]:
    """Return the canonical token and copy it under one cross-process lock.

    Claude rotates its refresh token. Every SLA run therefore reads and updates
    one manager-owned canonical credential instead of allowing copied worker homes
    to race independent refreshes.
    """
    source = source.expanduser()
    if os.geteuid() != 0:
        metadata = source.lstat()
        if (
            source.is_symlink()
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_uid != os.geteuid()
            or metadata.st_mode & 0o077
        ):
            raise RuntimeError(f"Claude credential must be private to the SLA manager: {source}")
    source = source.resolve()
    lock_path = _default_lock_path() if lock_path is None else lock_path.expanduser()
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.geteuid() != 0:
        metadata = lock_path.parent.lstat()
        if (
            lock_path.parent.is_symlink()
            or not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_mode & 0o077
        ):
            raise RuntimeError(
                "Claude OAuth lock directory must be private to the SLA manager: "
                f"{lock_path.parent}"
            )
    lock_fd = os.open(
        lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600
    )
    try:
        metadata = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_uid != os.geteuid()
        ):
            raise RuntimeError(f"Claude OAuth lock must be owned by the SLA manager: {lock_path}")
        os.fchmod(lock_fd, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        credentials = sanitized_claude_credentials(source)
        if credentials is None:
            raise RuntimeError(
                f"Claude subscription credential is invalid: {source}; "
                "run `claude auth login --claudeai`"
            )
        now_ms = int(time.time() * 1000)
        if credentials["claudeAiOauth"]["expiresAt"] <= now_ms + refresh_margin_ms:
            credentials = _refresh_credentials(source, credentials)
        for destination in destinations:
            destination = destination.expanduser().resolve()
            if destination != source:
                _atomic_private_json(destination, credentials)
        return credentials
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)
