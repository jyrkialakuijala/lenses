"""Running model requests: in parallel, cached on disk, with usage counted
and a progress line about once a minute."""

import hashlib
import json
import os
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .backends.base import BackendError

PROGRESS_SECONDS = 60.0
CACHE_MARK = "lenses_cache"


def log(message: str) -> None:
    print(message, flush=True)


def write_atomically(path: str, text: str) -> None:
    """Write through a uniquely named temporary file in the same directory."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=directory, prefix=".tmp-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


class Caller:
    """Runs requests through a backend.

    An answer is cached only if `validate` accepts it, so a malformed or
    incomplete answer is asked for again on the next run instead of being
    replayed. The usage a cached answer cost when it was made is stored with
    it: `usage_total` is the same for a fresh and for a resumed run, while
    `usage_new` counts this process only.
    """

    def __init__(self, backend, cache_directory: str, parallel: int):
        self.backend = backend
        self.cache_directory = cache_directory
        self.parallel = max(1, parallel)
        self.usage_total = 0.0
        self.usage_new = 0.0
        self.calls = 0
        self.cached = 0
        self.failures = []  # (kind, message)
        self.stopping = threading.Event()

    def _path(self, request) -> str:
        key = hashlib.sha256(request.key_material().encode()).hexdigest()
        return os.path.join(self.cache_directory, key[:2], key + ".json")

    @staticmethod
    def _read(path: str):
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                entry = json.load(handle)
            if entry.get(CACHE_MARK) == 1 and isinstance(entry.get("data"), dict):
                return entry
        except (OSError, ValueError, AttributeError):
            pass
        try:  # unreadable or foreign: drop it and ask again
            os.remove(path)
        except OSError:
            pass
        return None

    def _one(self, request, validate):
        """Returns (data, usage, was cached)."""
        path = self._path(request)
        entry = self._read(path)
        if entry is not None:
            return entry["data"], float(entry.get("usage") or 0.0), True
        error, wasted = None, 0.0
        for _ in range(2):
            if self.stopping.is_set():
                raise BackendError("stopped", wasted)
            try:
                response = self.backend.call(request)
            except BackendError as caught:
                error, wasted = caught, wasted + caught.cost
                continue
            except Exception as caught:  # a failed expert must not stop the panel
                error = caught
                continue
            usage = response.cost + wasted
            if validate is None or validate(request, response.data):
                write_atomically(path, json.dumps({CACHE_MARK: 1, "usage": usage, "data": response.data}))
            return response.data, usage, False
        raise BackendError(str(error), wasted)

    def map(self, requests: list, label: str, validate=None) -> list:
        """Results in request order; None where a request failed twice."""
        results = [None] * len(requests)
        if not requests:
            return results
        started = last_print = time.monotonic()
        done_count = 0
        pool = ThreadPoolExecutor(self.parallel)
        pending = {pool.submit(self._one, r, validate): i for i, r in enumerate(requests)}
        try:
            while pending:
                finished, _ = wait(list(pending), timeout=5.0, return_when=FIRST_COMPLETED)
                for future in finished:
                    index = pending.pop(future)
                    done_count += 1
                    try:
                        data, usage, was_cached = future.result()
                    except BackendError as error:
                        self.failures.append((requests[index].kind, str(error)))
                        self.usage_total += error.cost
                        self.usage_new += error.cost
                        continue
                    results[index] = data
                    self.usage_total += usage
                    self.usage_new += 0.0 if was_cached else usage
                    self.calls += 1
                    self.cached += was_cached
                now = time.monotonic()
                if pending and now - last_print >= PROGRESS_SECONDS:
                    last_print = now
                    elapsed = now - started
                    left = elapsed / max(done_count, 1) * len(pending)
                    log("  %s: %d of %d done, %.0f s spent, about %.0f s left, usage so far %.2f "
                        "(API-equivalent USD)" % (label, done_count, len(requests), elapsed, left,
                                                  self.usage_total))
        except KeyboardInterrupt:
            self.stopping.set()
            for future in pending:
                future.cancel()
            if hasattr(self.backend, "stop"):
                self.backend.stop()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return results
