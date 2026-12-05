"""Fault injection for the telemetry MCP server (FastMCP middleware). Test-only."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal

import mcp.types as mt
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult

FaultMode = Literal["timeout", "tool_error", "malformed_payload"]

#: A sensor payload that cannot be a valid ``AnomalyReport``: wrong types, impossible values,
#: and a finding missing its required fields.
MALFORMED_REPORT: dict[str, object] = {
    "machines_scanned": ["CNC-02"],
    "readings_scanned": -3,
    "findings": [{"machine_id": "CNC-02", "signal": "vibration_mm_s", "peak_value": "NaN"}],
}


@dataclass
class TelemetryFault(Middleware):
    """Inject ``mode`` into the first ``times`` calls of ``tool`` (``None`` = every call)."""

    mode: FaultMode
    times: int | None = None
    tool: str = "detect_anomalies"
    hang_s: float = 5.0
    calls: int = field(default=0, init=False)
    injected: int = field(default=0, init=False)

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if context.message.name != self.tool:
            return await call_next(context)
        self.calls += 1
        if self.times is not None and self.injected >= self.times:
            return await call_next(context)
        self.injected += 1
        if self.mode == "timeout":
            await asyncio.sleep(self.hang_s)  # longer than the client's per-attempt timeout
            return await call_next(context)
        if self.mode == "tool_error":
            raise ToolError("telemetry backend unavailable (injected)")
        return ToolResult(structured_content=MALFORMED_REPORT)
