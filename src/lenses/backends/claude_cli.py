"""Backend that runs each request as a headless `claude -p` process.

It uses the existing Claude Code sign-in, gives the expert read-only file
tools inside the directory it is started in, and has the answer validated
against the schema by the command line itself.
"""

import json

from .base import BackendError, CommandLineBackend, Response

__all__ = ["BackendError", "ClaudeCli", "Response"]

DEFAULT_MODEL = "claude-opus-5-5"


class ClaudeCli(CommandLineBackend):
    executable = "claude"
    name = "claude command line"

    def __init__(self, project_root: str, timeout_seconds: float = 900.0,
                 call_budget: float = 10.0, effort: str = ""):
        super().__init__(project_root, timeout_seconds, effort)
        self.call_budget = call_budget  # 0 means no limit

    def describe(self) -> dict:
        return dict(super().describe(), call_budget=self.call_budget)

    def command(self, request) -> list:
        command = [
            self.executable, "-p",
            "--model", request.model,
            "--output-format", "json",
            "--tools", "Read,Grep,Glob" if request.tools else "",  # read-only, or none
            "--system-prompt", request.system,
            "--json-schema", json.dumps(request.schema),
            "--no-session-persistence",
            "--strict-mcp-config",  # no MCP servers
            "--setting-sources", "",  # no user or project settings, hooks or CLAUDE.md
        ]
        if self.call_budget > 0:
            command += ["--max-budget-usd", "%.2f" % max(self.call_budget, 0.01)]
        if self.effort:
            command += ["--effort", self.effort]
        return command

    def call(self, request) -> Response:
        output, errors, status, seconds = self.run(self.command(request), request.prompt)
        try:
            envelope = json.loads(output)
        except json.JSONDecodeError:
            raise BackendError("no JSON from %s (exit %d): %s" % (
                self.executable, status, (errors or output)[-300:].strip()), 0.0, errors[-300:])
        if not isinstance(envelope, dict):
            raise BackendError("unexpected output from %s" % self.executable)
        try:
            cost = float(envelope.get("total_cost_usd") or 0.0)
        except (TypeError, ValueError):
            cost = 0.0
        data = envelope.get("structured_output")
        if envelope.get("is_error") or not isinstance(data, dict):
            # With is_error the result is the command line's own error text;
            # without it, it is the model's answer and says nothing about limits.
            said = str(envelope.get("result", ""))[:300]
            raise BackendError("%s: %s" % (envelope.get("subtype", "error"), said), cost,
                               said if envelope.get("is_error") else "")
        return Response(data, cost, seconds, request.model)
