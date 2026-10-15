"""Reuse SeeSuite's ToolRegistry without its real (screen/browser/file) tools.

SeeSuite's core/agents/tools.py defines the ToolRegistry class *and* registers
~30 live tools onto a module-level singleton. We only want the class: a fresh
instance has zero tools, and its per-thread ``autonomy_hook`` (raise
PermissionError -> the call is blocked and returned as {"blocked": true})
is exactly the gate a debugger breakpoint needs before a tool executes.

If SeeSuite can't be imported (moved, missing deps), fall back to a minimal
local registry with the same interface so the debugger still runs.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

SEESUITE_ROOT = os.environ.get(
    "SEESUITE_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "SeeSuite", "SeeSuite")),
)

SOURCE = "local-fallback"
try:
    if SEESUITE_ROOT not in sys.path:
        sys.path.insert(0, SEESUITE_ROOT)
    from core.agents.tools import ToolRegistry, ToolCallResult  # type: ignore  # noqa: F401
    SOURCE = f"seesuite:{SEESUITE_ROOT}"
except Exception as _exc:  # pragma: no cover - depends on the machine
    IMPORT_ERROR = repr(_exc)

    @dataclass
    class ToolCallResult:  # type: ignore[no-redef]
        tool: str
        args: Dict[str, Any]
        output: str
        error: bool = False
        elapsed: float = 0.0

    @dataclass
    class _ToolDef:
        name: str
        description: str
        parameters: Dict[str, Any]
        handler: Callable[..., Any]
        group: str = "general"
        tags: List[str] = field(default_factory=list)

    class ToolRegistry:  # type: ignore[no-redef]
        def __init__(self):
            self._tools: Dict[str, _ToolDef] = {}
            self._local = threading.local()

        def set_autonomy_hook(self, hook):
            self._local.autonomy_hook = hook

        def clear_autonomy_hook(self):
            self._local.autonomy_hook = None

        def register(self, name, description, parameters, handler, group="general", tags=None, **_):
            self._tools[name] = _ToolDef(name, description, parameters, handler, group, tags or [])

        def get_tools_for_provider(self, provider):
            return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                      "parameters": t.parameters}} for t in self._tools.values()]

        def get_tool_names(self):
            return list(self._tools)

        def execute(self, name, arguments, app=None):
            t0 = time.monotonic()
            if name not in self._tools:
                return ToolCallResult(name, arguments, json.dumps({"error": f"Unknown tool: {name}"}), True)
            hook = getattr(self._local, "autonomy_hook", None)
            if hook is not None:
                try:
                    hook(name, arguments)
                except PermissionError as e:
                    return ToolCallResult(name, arguments, json.dumps({"blocked": True, "reason": str(e)}), True,
                                          time.monotonic() - t0)
            try:
                raw = self._tools[name].handler(app=app, **arguments)
                if not isinstance(raw, str):
                    raw = json.dumps(raw, default=str)
                return ToolCallResult(name, arguments, raw, False, time.monotonic() - t0)
            except Exception as e:
                return ToolCallResult(name, arguments, json.dumps({"error": str(e)}), True, time.monotonic() - t0)


def new_registry() -> "ToolRegistry":
    """A fresh, empty registry (never SeeSuite's populated singleton)."""
    return ToolRegistry()
