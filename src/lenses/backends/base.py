"""What every backend returns and raises, and what command-line backends share."""

import math
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass


@dataclass
class Response:
    data: dict
    cost: float = 0.0  # usage in API-equivalent USD, as reported by the backend
    seconds: float = 0.0
    model: str = ""  # the model that answered, as the backend names it; "" if it does not say


class BackendError(Exception):
    """A call that produced no usable answer; `cost` is the usage it still
    consumed. `provider_text` is what the provider or the command line said
    about the failure, never the model's answer: only that text is searched
    for a rate limit."""

    def __init__(self, message: str, cost: float = 0.0, provider_text: str = ""):
        super().__init__(message)
        self.cost = finite_cost(cost)
        self.provider_text = provider_text


REAP_SECONDS = 10.0  # wait for a killed process to hand over its output


class CommandLineBackend:
    """Runs one headless process of an agent command line per request, in
    the directory the experts may read. Each process gets its own process
    group, so a timeout or an interrupt takes its children down with it."""

    executable = ""
    name = ""

    def __init__(self, project_root: str, timeout_seconds: float = 900.0, effort: str = ""):
        self.project_root = project_root
        self.timeout_seconds = timeout_seconds
        self.effort = effort
        self._running = set()
        self._stopped = False
        self._lock = threading.Lock()

    def describe(self) -> dict:
        try:
            version = subprocess.run([self.executable, "--version"], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            version = "unknown"
        return {"backend": self.name, "version": version, "effort": self.effort,
                "timeout_seconds": self.timeout_seconds}

    @staticmethod
    def _kill(process) -> None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGKILL)  # the process and its children
            else:
                process.kill()  # no process groups on this platform
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def stop(self) -> None:
        """Kill every call in flight; used when a run is interrupted."""
        with self._lock:
            self._stopped = True
            running = list(self._running)
        for process in running:
            self._kill(process)

    def run(self, command: list, prompt: str) -> tuple:
        """Returns (standard output, standard error, exit status, seconds)."""
        with self._lock:
            if self._stopped:
                raise BackendError("stopped")
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", cwd=self.project_root or None,
                start_new_session=True)
        except OSError as error:
            raise BackendError("cannot start %s: %s" % (self.executable, error))
        with self._lock:
            if self._stopped:
                self._kill(process)
                raise BackendError("stopped")
            self._running.add(process)
        try:
            output, errors = process.communicate(prompt, timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired:
            self._kill(process)
            try:
                output, errors = process.communicate(timeout=REAP_SECONDS)
            except subprocess.TimeoutExpired:
                # A descendant left the process group and still holds the pipes.
                for pipe in (process.stdin, process.stdout, process.stderr):
                    try:
                        pipe.close()
                    except (OSError, ValueError, AttributeError):
                        pass
                output, errors = "", "its pipes stayed open after it was killed"
            said = (errors or output or "").strip()[-300:]
            raise BackendError("timed out after %.0f s%s" % (
                self.timeout_seconds, ("; it last wrote: " + said) if said else ""))
        finally:
            with self._lock:
                self._running.discard(process)
        return output, errors, process.returncode, time.monotonic() - started


def finite_cost(value) -> float:
    """Non-negative finite usage cost, or 0.0 when missing or malformed."""
    if isinstance(value, bool):
        return 0.0
    try:
        cost = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return cost if math.isfinite(cost) and cost >= 0.0 else 0.0


def conforms(data, schema: dict, where: str = "answer") -> str:
    """Why `data` does not fit the JSON schema, or "" if it does. Covers what
    this project's schemas use: object, array, string, integer, number,
    boolean, required, enum. For backends that cannot enforce a schema."""
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(data, dict):
            return "%s must be an object" % where
        for key in schema.get("required", []):
            if key not in data:
                return "%s lacks \"%s\"" % (where, key)
        for key, sub in schema.get("properties", {}).items():
            if key in data:
                problem = conforms(data[key], sub, "%s.%s" % (where, key))
                if problem:
                    return problem
        return ""
    if kind == "array":
        if not isinstance(data, list):
            return "%s must be an array" % where
        for index, entry in enumerate(data):
            problem = conforms(entry, schema.get("items", {}), "%s[%d]" % (where, index))
            if problem:
                return problem
        return ""
    if kind == "string" and not isinstance(data, str):
        return "%s must be a string" % where
    if kind == "boolean" and not isinstance(data, bool):
        return "%s must be true or false" % where
    if kind == "integer" and (isinstance(data, bool) or not isinstance(data, int)):
        if not (isinstance(data, float) and data.is_integer()):
            return "%s must be an integer" % where
    if kind == "number" and (isinstance(data, bool) or not isinstance(data, (int, float)) or not math.isfinite(data)):
        return "%s must be a number" % where
    if "enum" in schema and data not in schema["enum"]:
        return "%s must be one of %s" % (where, ", ".join(map(str, schema["enum"])))
    return ""
