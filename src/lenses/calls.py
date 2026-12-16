"""Running model requests: in parallel, cached on disk, with usage counted
and a progress line about once a minute."""

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .backends.base import BackendError, finite_cost

PROGRESS_SECONDS = 60.0
CACHE_MARK = "lenses_cache"
RATE_LIMIT_ATTEMPTS = 10  # waits for the provider's rate limit before a call counts as failed
RATE_LIMIT_WAIT_MOST = 120.0  # seconds
_RATE_LIMITED = re.compile(r"\b429\b|rate.?limit|overloaded|too many requests|resource.?exhausted", re.I)
_RETRY_IN = re.compile(r"retry (?:in|after) (\d+(?:\.\d+)?) ?s", re.I)


def rate_limit_wait(message: str, attempt: int):
    """Seconds to wait if `message` reports a provider rate limit, else
    None. The provider's own hint is used when it gives one; otherwise the
    wait doubles from 5 s."""
    if not _RATE_LIMITED.search(message):
        return None
    hint = _RETRY_IN.search(message)
    wait = float(hint.group(1)) + 1.0 if hint else 5.0 * 2.0 ** min(max(attempt, 0), 20)
    return min(wait, RATE_LIMIT_WAIT_MOST)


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
        self.answered_by = {}  # model name -> answers, cached ones included
        self.failures = []  # (kind, message)
        self.rate_limit_waits = 0
        self.stopping = threading.Event()
        self._hold_until = 0.0  # no call starts before this time: a rate limit was hit
        self._hold_lock = threading.Lock()
        self.sleep = self.stopping.wait  # replaced in tests
        self._defect_shown = False
        self._cache_failure_shown = False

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
            raw_usage = entry.get("usage")
            usage = 0.0 if raw_usage is None else float(raw_usage)
            if (entry.get(CACHE_MARK) == 1 and isinstance(entry.get("data"), dict)
                    and not isinstance(raw_usage, bool) and math.isfinite(usage) and usage >= 0.0):
                return entry
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        try:  # unreadable or foreign: drop it and ask again
            os.remove(path)
        except OSError:
            pass
        return None

    def _one(self, request, validate):
        """Returns (data, usage, was cached, the model that answered)."""
        path = self._path(request)
        entry = self._read(path)
        if entry is not None:
            if validate is None or validate(request, entry["data"]):
                return entry["data"], float(entry.get("usage") or 0.0), True, str(entry.get("model") or "")
            try:
                os.remove(path)
            except OSError:
                pass
        error, wasted, attempts, limited = None, 0.0, 0, 0
        while attempts < 2:
            # A rate limit holds every call back, not only the one that met it.
            while not self.stopping.is_set():
                with self._hold_lock:
                    pause = self._hold_until - time.monotonic()
                if pause <= 0:
                    break
                self.sleep(pause)
            if self.stopping.is_set():
                raise BackendError("stopped", wasted)
            try:
                response = self.backend.call(request)
            except BackendError as caught:
                error, wasted = caught, wasted + caught.cost
                wait = rate_limit_wait(caught.provider_text, limited)
                if wait is not None and limited < RATE_LIMIT_ATTEMPTS:
                    limited += 1  # waiting for the limit is not a failed attempt
                    with self._hold_lock:
                        self._hold_until = max(self._hold_until, time.monotonic() + wait)
                        self.rate_limit_waits += 1
                    continue
                attempts += 1
                continue
            except Exception as caught:
                # A defect in a backend, not a provider failure: asking again
                # would repeat it. It must not stop the other experts, so it
                # is recorded as a failed call, with its type, and shown once.
                with self._hold_lock:
                    first, self._defect_shown = not self._defect_shown, True
                if first:
                    log("  a %s call raised %s; the traceback follows, later ones are only counted:\n%s" % (
                        request.kind, type(caught).__name__, traceback.format_exc()))
                raise BackendError("internal error, %s: %s" % (type(caught).__name__, caught), wasted)
            usage = finite_cost(response.cost) + wasted
            answered = str(getattr(response, "model", "") or "")
            if validate is None or validate(request, response.data):
                try:
                    write_atomically(path, json.dumps({CACHE_MARK: 1, "usage": usage, "data": response.data,
                                                       "model": answered}))
                except OSError as caught:  # the answer is still good: use it, uncached
                    with self._hold_lock:
                        first, self._cache_failure_shown = not self._cache_failure_shown, True
                    if first:
                        log("  cannot write the answer cache (%s); answers are used but not kept" % caught)
            return response.data, usage, False, answered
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
                        data, usage, was_cached, answered = future.result()
                    except BackendError as error:
                        self.failures.append((requests[index].kind, str(error)))
                        self.usage_total += error.cost
                        self.usage_new += error.cost
                        continue
                    results[index] = data
                    if answered and answered not in self.answered_by and self.answered_by:
                        log("  Warning: an answer came from %s, but earlier answers of this run came from %s. "
                            "Its results now mix models." % (answered, ", ".join(sorted(self.answered_by))))
                    if answered:
                        self.answered_by[answered] = self.answered_by.get(answered, 0) + 1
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
                        "(API-equivalent USD)%s" % (
                            label, done_count, len(requests), elapsed, left, self.usage_total,
                            ", %d waits for the provider's rate limit" % self.rate_limit_waits
                            if self.rate_limit_waits else ""))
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
