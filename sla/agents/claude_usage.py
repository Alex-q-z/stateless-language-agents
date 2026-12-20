"""Canonical Claude Code transcript token accounting.

Claude Code can write one ``assistant`` JSONL record per content block in a
single API response.  Every block repeats the response's complete usage under
the same ``message.id``.  Token ledgers must therefore accumulate usage by
unique response identity, not by transcript line.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

USAGE_FIELDS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


def claude_usage_delta(
    event: dict[str, Any],
    response_usage: MutableMapping[str, dict[str, int]],
) -> dict[str, int] | None:
    """Return the newly-accountable usage for one Claude transcript event.

    ``response_usage`` is scoped to one transcript file and retained across
    incremental scans.  Most repeated content-block records carry identical
    usage and consequently return a zero delta.  A few streamed responses
    expose a later, larger output-token snapshot; component-wise maxima charge
    only that genuine increase.
    """

    if event.get("type") != "assistant":
        return None
    message = event.get("message")
    if not isinstance(message, dict):
        return None
    usage = message.get("usage")
    if not isinstance(usage, dict):
        return None

    response_id = message.get("id") or event.get("requestId") or event.get("uuid")
    if not isinstance(response_id, str) or not response_id:
        return None

    current = {field: int(usage.get(field, 0) or 0) for field in USAGE_FIELDS}
    if min(current.values(), default=0) < 0:
        raise ValueError("negative Claude token usage")

    previous = response_usage.get(response_id, {})
    updated = {
        field: max(int(previous.get(field, 0) or 0), current[field])
        for field in USAGE_FIELDS
    }
    response_usage[response_id] = updated
    return {
        field: updated[field] - int(previous.get(field, 0) or 0)
        for field in USAGE_FIELDS
    }
