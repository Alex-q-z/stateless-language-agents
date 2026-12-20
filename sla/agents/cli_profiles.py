"""Pinned CLI model profiles and authentication environment contract."""

from __future__ import annotations

import os

DISABLED_CODEX_FEATURES = (
    "apps",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "computer_use",
    "image_generation",
    "in_app_browser",
    "multi_agent",
    "plugins",
    "shell_tool",
    "unified_exec",
)

CLAUDE_COMMAND = "claude"

CLAUDE_MODEL = "claude-opus-4-8"

FORBIDDEN_API_ENVIRONMENT = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)

def require_no_api_environment(environment: dict[str, str] | None = None) -> None:
    active = environment if environment is not None else dict(os.environ)
    present = [name for name in FORBIDDEN_API_ENVIRONMENT if active.get(name)]
    if present:
        raise ValueError(
            "Claude Code subscription runs forbid API/provider environment: "
            + ", ".join(present)
        )
