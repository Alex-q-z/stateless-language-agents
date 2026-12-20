#!/usr/bin/env python3
"""Audit Claude Code stream-json tool events and expose only trusted final text."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any


ALLOWED_TOOLS = frozenset({"Bash", "Edit", "Glob", "Grep", "Read", "Write"})
ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_PATH_FRAGMENTS = tuple(
    str(ROOT / relative)
    for relative in ("runs", "benchmarks/anthropic-takehome/evaluator", ".env")
)
_SHELL_BOUNDARY = r"(?:^|[;&|()]\s*|\b(?:exec|command|env|timeout|nohup|setsid|sudo|setpriv)\s+)"
_NESTED_AGENT = re.compile(
    _SHELL_BOUNDARY + r"(?:[^\s;&|()]*/)?(?:claude|codex|opencode|cursor-agent|kiro)(?=$|\s)",
    re.IGNORECASE,
)
_NETWORK_CLIENT = re.compile(
    _SHELL_BOUNDARY + r"(?:[^\s;&|()]*/)?(?:curl|wget|nc|ncat|ssh|scp|sftp)(?=$|\s)",
    re.IGNORECASE,
)
_PACKAGE_INSTALLER = re.compile(
    _SHELL_BOUNDARY
    + r"(?:[^\s;&|()]*/)?(?:pip|pip3|uv|npm|yarn|pnpm|apt|apt-get|dnf|yum)\s+"
    + r"(?:install|add|update|upgrade|sync)\b",
    re.IGNORECASE,
)
_SCRIPTED_ESCAPE = re.compile(
    r"(?is)(?:subprocess\.|os\.(?:system|popen|exec\w*))[^\n]{0,500}"
    r"(?:claude|codex|opencode|cursor-agent|kiro|curl|wget|ssh|nc|ncat)",
)
USAGE_MARKER = "SLA_AGENT_USAGE_JSON="


def bash_policy_violation(command: str) -> str | None:
    normalized = command.replace("\\\n", " ")
    if any(fragment in normalized for fragment in FORBIDDEN_PATH_FRAGMENTS):
        return "out-of-scope run history, secret, or evaluator path"
    if _NESTED_AGENT.search(normalized) or _SCRIPTED_ESCAPE.search(normalized):
        return "nested coding agent"
    if _NETWORK_CLIENT.search(normalized):
        return "worker-initiated network client"
    if _PACKAGE_INSTALLER.search(normalized):
        return "worker-initiated package installer"
    return None


def _tool_violation(name: object, tool_input: object) -> str | None:
    if not isinstance(name, str) or name not in ALLOWED_TOOLS:
        return f"unexpected Claude tool: {name!r}"
    if not isinstance(tool_input, dict):
        return f"malformed Claude tool input: {name}"
    if name == "Bash":
        command = tool_input.get("command")
        if not isinstance(command, str):
            return "malformed Claude Bash command"
        return bash_policy_violation(command)
    for key in ("file_path", "path"):
        value = tool_input.get(key)
        if isinstance(value, str) and any(
            fragment in value for fragment in FORBIDDEN_PATH_FRAGMENTS
        ):
            return "out-of-scope run history, secret, or evaluator path"
    return None


def _audit_line(name: str, tool_input: dict[str, Any]) -> str:
    if name == "Bash":
        payload: object = {"command": tool_input.get("command", "")}
    else:
        payload = {
            key: value
            for key, value in tool_input.items()
            if key in {"file_path", "path", "pattern", "glob", "replace_all"}
        }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return f"SLA_CLAUDE_TOOL={name} {encoded[:16000]}"


def _as_int(value: object) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def _emit_usage_marker(result_payload: dict[str, Any]) -> None:
    usage = result_payload.get("usage")
    if not isinstance(usage, dict):
        return
    direct_input = _as_int(usage.get("input_tokens"))
    cache_creation = _as_int(usage.get("cache_creation_input_tokens"))
    cache_read = _as_int(usage.get("cache_read_input_tokens"))
    output_tokens = _as_int(usage.get("output_tokens"))
    input_tokens = direct_input + cache_creation + cache_read
    call = {
        "source": "cli-usage:claude-stream-json",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "direct_input_tokens": direct_input,
        "cache_creation_input_tokens": cache_creation,
        "cache_read_input_tokens": cache_read,
        "raw_usage": usage,
    }
    payload = {
        "source": "cli-usage:claude-stream-json",
        "token_count_method": "cli-usage:claude-stream-json",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "calls": [call],
    }
    sys.stderr.write(USAGE_MARKER + json.dumps(payload, sort_keys=True) + "\n")
    sys.stderr.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise RuntimeError("Claude audit wrapper requires a command")
    prompt = sys.stdin.read()
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=False,
        env=os.environ.copy(),
    )
    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None
    process.stdin.write(prompt)
    process.stdin.close()

    stderr_chunks: list[str] = []

    def pump_stderr() -> None:
        for line in iter(process.stderr.readline, ""):
            stderr_chunks.append(line)
            sys.stderr.write(line)
            sys.stderr.flush()
        process.stderr.close()

    stderr_thread = threading.Thread(target=pump_stderr, daemon=True)
    stderr_thread.start()
    result_payload: dict[str, Any] | None = None
    violation: str | None = None
    malformed = False
    for line in iter(process.stdout.readline, ""):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed = True
            sys.stderr.write("SLA_CLAUDE_AUDIT_ERROR=non-json stdout\n")
            sys.stderr.flush()
            continue
        if not isinstance(event, dict):
            malformed = True
            continue
        if event.get("type") == "assistant":
            message = event.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "tool_use":
                        continue
                    name = block.get("name")
                    tool_input = block.get("input")
                    if isinstance(name, str) and isinstance(tool_input, dict):
                        sys.stderr.write(_audit_line(name, tool_input) + "\n")
                        sys.stderr.flush()
                    violation = _tool_violation(name, tool_input)
                    if violation:
                        break
        elif event.get("type") == "result":
            result_payload = event
        if violation:
            sys.stderr.write(f"SLA_CLAUDE_POLICY_VIOLATION={violation}\n")
            sys.stderr.flush()
            process.kill()
            break
    process.stdout.close()
    returncode = process.wait()
    stderr_thread.join()
    if violation:
        return 97
    if malformed or result_payload is None:
        return returncode or 96
    result = result_payload.get("result")
    _emit_usage_marker(result_payload)
    if isinstance(result, str) and result.strip():
        print(result.strip())
    if result_payload.get("is_error") is True:
        return returncode or 1
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
