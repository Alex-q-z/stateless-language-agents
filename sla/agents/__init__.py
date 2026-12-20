"""Coding-agent backends (Codex, Claude Code) and their sandboxed runtimes."""

from __future__ import annotations

import importlib
from typing import Any

BACKENDS = ("codex", "claude")


def load_backend(name: str) -> Any:
    """Return the backend object exported by ``sla.agents.<name>``."""
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose one of {', '.join(BACKENDS)}")
    return importlib.import_module(f"sla.agents.{name}").BACKEND
