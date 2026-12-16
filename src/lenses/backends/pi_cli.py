"""Backend that runs each request as a headless `pi -p` process.

pi reaches many providers and local models with its own sign-ins. It has no
option that enforces an answer schema, so the schema is appended to the
system prompt, the JSON object is taken from the final assistant message,
and it is checked here against the schema; an answer that does not fit is a
failed call, which the caller asks for again.

The expert gets pi's read-only tools (read, grep, find, ls) inside the
directory it is started in, and nothing of the user's pi setup: no
extensions, MCP servers, skills, prompt templates, context files or
project-local files, and no saved session.
"""

import json
import re

from .base import BackendError, CommandLineBackend, Response, conforms, finite_cost
from ..calls import log

DEFAULT_MODEL = ""  # pi's own default model
READ_ONLY_TOOLS = "read,grep,find,ls"

SCHEMA_INSTRUCTIONS = """

ANSWER FORMAT
Your final message must be exactly one JSON object and nothing else: no prose before or after it, no code fence. It must conform to this JSON schema:
%s"""


_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.S | re.I)


def extract_object(text: str, schema: dict = None):
    """The JSON object in a model's message, tolerating a code fence or a
    sentence around it. When several JSON objects appear (for example `{}`
    in prose before the real answer), prefer a fenced block or one that fits
    `schema`. Returns None if there is none."""
    text = text.strip()
    try:
        whole = json.loads(text)
        if isinstance(whole, dict):
            return whole
    except ValueError:
        pass
    candidates = []
    for match in reversed(_FENCE.findall(text)):
        try:
            parsed = json.loads(match.strip())
            if isinstance(parsed, dict):
                candidates.append(parsed)
        except ValueError:
            pass
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            parsed, end = decoder.raw_decode(text, start)
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(parsed, dict):
            candidates.append(parsed)
        start = text.find("{", end)
    if not candidates:
        return None
    if schema is not None:
        for candidate in candidates:
            if not conforms(candidate, schema):
                return candidate
    return candidates[0]


class PiCli(CommandLineBackend):
    executable = "pi"
    name = "pi command line"

    def __init__(self, project_root: str, timeout_seconds: float = 900.0, effort: str = ""):
        super().__init__(project_root, timeout_seconds, effort)
        self.kept_default = ""  # pi's default model as the first answer named it

    def command(self, request) -> list:
        command = [
            self.executable, "-p", "--mode", "json",
            "--no-session",  # nothing is saved
            "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates",
            "--no-context-files",  # no AGENTS.md or CLAUDE.md, from the project or the user
            "--no-themes",
            "--no-approve",  # ignore project-local files: the project is material, not configuration
            "--system-prompt", request.system + SCHEMA_INSTRUCTIONS % json.dumps(request.schema),
        ]
        command += ["--tools", READ_ONLY_TOOLS] if request.tools else ["--no-tools"]
        with self._lock:
            model = request.model or self.kept_default
        if model:
            command += ["--model", model]
        if self.effort:
            command += ["--thinking", self.effort]
        return command

    def call(self, request) -> Response:
        output, errors, status, seconds = self.run(self.command(request), request.prompt)
        final, cost = None, 0.0
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("type") != "message_end":
                continue
            message = event.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            final = message
            usage = message.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("cost"), dict):
                cost += finite_cost(usage["cost"].get("total"))
        if final is None:
            raise BackendError("no answer from %s (exit %d): %s" % (
                self.executable, status, (errors or output)[-300:].strip()), cost, errors[-300:])
        if final.get("stopReason") in ("error", "aborted"):
            message = "" if final.get("errorMessage") is None else str(final.get("errorMessage"))[:300]
            raise BackendError("%s stopped with %s: %s" % (
                self.executable, final["stopReason"], message), cost, message)
        content = final.get("content")
        text = "".join(block.get("text", "") for block in content if isinstance(block, dict)
                       and block.get("type") == "text") if isinstance(content, list) else ""
        data = extract_object(text, request.schema)
        if not isinstance(data, dict):
            raise BackendError("the final message holds no JSON object: %s" % text[:200].strip(), cost)
        problem = conforms(data, request.schema)
        if problem:
            raise BackendError("the answer does not fit the schema: %s" % problem, cost)
        answered = "%s/%s" % (final["provider"], final["model"]) if final.get("provider") and final.get(
            "model") else str(final.get("model") or "")
        if not request.model and answered and not self.kept_default:
            # pi reads its default model anew for every call, and the user
            # may change it while a review runs. One run, one model: the
            # first answer's model is asked for by name from here on.
            with self._lock:
                first = not self.kept_default
                self.kept_default = self.kept_default or answered
            if first:
                log("  pi's default model is %s; this run keeps to it." % self.kept_default)
        return Response(data, cost, seconds, answered)
