from __future__ import annotations

import base64
import json
import time

import pytest

from sla.agents import claude_oauth_broker as broker
from sla.agents.codex import require_fresh_codex_login


def claude_login(**extra):
    now = int(time.time() * 1000)
    return {"claudeAiOauth": {
        "accessToken": "a", "refreshToken": "r", "expiresAt": now + 5 * 3600_000,
        "scopes": ["user:inference"], "subscriptionType": "max", "rateLimitTier": "t", **extra,
    }}


def test_new_claude_metadata_is_accepted_but_not_copied(tmp_path):
    path = tmp_path / ".credentials.json"
    path.write_text(json.dumps(claude_login(accountUuid="u", subscriptionTypeSource="s")))
    assert set(broker.sanitized_claude_credentials(path)["claudeAiOauth"]) == set(
        claude_login()["claudeAiOauth"]
    )


def test_claude_refresh_keeps_the_users_metadata(tmp_path, monkeypatch):
    source = tmp_path / ".credentials.json"
    source.write_text(json.dumps({**claude_login(accountUuid="u"), "organizationUuid": "o"}))

    def fake_cli(command, env, **_):
        new = claude_login(accessToken="new")
        (broker.Path(env["HOME"]) / ".credentials.json").write_text(json.dumps(new))
        return broker.subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(broker.shutil, "which", lambda name: "/bin/true")
    monkeypatch.setattr(broker.subprocess, "run", fake_cli)
    broker._refresh_credentials(source, broker.sanitized_claude_credentials(source))
    saved = json.loads(source.read_text())
    assert saved["claudeAiOauth"]["accessToken"] == "new"
    assert (saved["organizationUuid"], saved["claudeAiOauth"]["accountUuid"]) == ("o", "u")


@pytest.mark.parametrize("hours, ok", [(-1, False), (0.5, False), (48, True)])
def test_expired_codex_login_is_rejected(tmp_path, hours, ok):
    claims = base64.urlsafe_b64encode(json.dumps({"exp": int(time.time() + hours * 3600)}).encode())
    path = tmp_path / "auth.json"
    path.write_text(json.dumps({"tokens": {"access_token": f"h.{claims.decode().rstrip('=')}.s"}}))
    if ok:
        require_fresh_codex_login(path)
    else:
        with pytest.raises(RuntimeError, match="codex login"):
            require_fresh_codex_login(path)


def test_codex_api_key_login_has_no_expiry_check(tmp_path):
    path = tmp_path / "auth.json"
    path.write_text(json.dumps({"OPENAI_API_KEY": "placeholder", "tokens": None}))
    require_fresh_codex_login(path)
