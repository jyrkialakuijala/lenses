"""Do the tests notice when guarded code is broken?

Each mutation below breaks one behaviour the review found untested or
tested by an assertion that could not fail. The script applies them one at
a time to a copy of the source and runs the tests: every mutation must make
some test fail. A mutation that survives is a hole in the tests.

    python3 bench/mutation_check.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TIMEOUT = 120.0  # seconds for one run of the tests; they take about 10

# (file, text to find, replacement, what breaks)
MUTATIONS = [
    ("src/lenses/rng.py", "if r >= threshold:", "if True:", "rejection in Rng.below"),
    ("src/lenses/rng.py", "_rotl((s[1] * 5) & _MASK, 7)", "_rotl((s[1] * 5) & _MASK, 8)", "xoshiro256** output"),
    ("src/lenses/snapshot.py", 'lines = text.replace("\\r\\n", "\\n").split("\\n")', "lines = text.splitlines()",
     "line splitting"),
    ("src/lenses/snapshot.py", "if os.path.islink(full):", "if False:", "symbolic links are skipped"),
    ("src/lenses/cli.py", "call_budget=arguments.call_budget, effort=arguments.effort,\n                                  timeout_seconds=arguments.call_seconds)",
     "call_budget=arguments.call_budget, effort=arguments.effort)", "the review passes --call-seconds on"),
    ("src/lenses/snapshot.py", "if path.startswith(runs) and runs:", "if False:",
     "earlier run directories are not part of the project"),
    ("src/lenses/snapshot.py", "if total + size > max_total_bytes:", "if False:", "total size limit"),
    ("src/lenses/run.py", 'while path.startswith("./"):\n        path = path[2:]', 'path = path.lstrip("./")',
     "dotfile paths"),
    ("src/lenses/run.py", "return number if math.isfinite(number) else default", "return number",
     "NaN and infinity in model-written numbers"),
    ("src/lenses/run.py", "continue  # stays unverified; tried again next round",
     'verdict = "confirmed"', "failed verification is not confirmation"),
    ("src/lenses/run.py", "if verdict == \"confirmed\" and not quotes.has(quote):", "if False:",
     "a confirmation must quote the project"),
    ("src/lenses/run.py", "if attempts[key] >= EXPERT_ATTEMPTS:", "if True:", "failed experts are tried again"),
    ("src/lenses/run.py", "if earlier != snapshot.digest:", "if False:", "one run directory, one project state"),
    ("src/lenses/run.py", "if round_index >= settings.min_rounds and smoothed < settings.stop_rate:",
     "if False:", "the stopping rule"),
    ("src/lenses/run.py", "if keep is drop:\n        return", "if False:\n        return", "duplicate loops"),
    ("src/lenses/merge.py", '"overlap": 0.30, "near"', '"overlap": 0.0, "near"', "place alone does not join"),
    ("src/lenses/merge.py", "decision = 1  # never join a refuted claim unseen", "pass  #",
     "refuted clusters do not swallow findings"),
    ("src/lenses/merge.py", "first, second = self.resolve(first), self.resolve(second)",
     "pass", "merge verdicts in any order"),
    ("src/lenses/merge.py", "if cluster.verified_member >= 0:", "if False:", "the shown finding is the verified one"),
    ("src/lenses/calls.py", "if validate is None or validate(request, response.data):", "if True:",
     "only valid answers are cached"),
    ("src/lenses/calls.py", "error, wasted = caught, wasted + caught.cost", "error = caught",
     "usage of failed calls"),
    ("src/lenses/calls.py", "if wait is not None and limited < RATE_LIMIT_ATTEMPTS:", "if False:",
     "waiting for a rate limit"),
    ("src/lenses/todo.py", 'raise QueueError("no open item has the id %s" % item_id)', "pass",
     "unknown item ids are refused"),
    ("src/lenses/todo.py", "if force:\n            return", "if True:\n            return",
     "only the holder finishes a claim"),
    ("src/lenses/todo.py", 'return FINISHED if all(state == "done" for state in states.values()) else WAITING',
     "return FINISHED", "waiting is told from finished"),
    ("src/lenses/todo.py", 'return " ".join(str(text).split())', "return str(text)", "markdown cannot be forged"),
    ("src/lenses/todo.py", "_lock(lock, exclusive=True)", "pass", "the queue's lock"),
    ("src/lenses/backends/claude_cli.py", '"--setting-sources", "",', '"--setting-sources", "user",',
     "experts run without user settings"),
    ("src/lenses/backends/claude_cli.py", '"Read,Grep,Glob" if request.tools else ""', '"Read,Grep,Glob,Bash"',
     "experts get read-only tools"),
    ("src/lenses/embedding.py", "if key not in store and key not in wanted:", "if key not in wanted:",
     "the per-text embedding cache"),
    ("src/lenses/embedding.py", "if longest > self.token_limit:", "if False:", "the token-length guard"),
    ("src/lenses/panel.py", "if best is None or closeness[index][rank] > best[0]:", "if best is None:",
     "promotion by closeness"),
    ("src/lenses/panel.py", "            values = missing + values  #", "            values = values  #",
     "required backgrounds"),
    ("src/lenses/panel.py", "    assigned, taken = [], set(reserved)", "    assigned, taken = [], set()",
     "names of pinned experts are not reused"),
    ("src/lenses/design.py", 'if selection == "adaptive":', "if False:", "adaptive selection uses the yield"),
    ("src/lenses/design.py", "or any(p in round_pairs for p in pairs)", "", "no value pair twice in a round"),
    ("src/lenses/statistics.py", "chao1 = seen + singletons * (singletons - 1) / (2.0 * (doubletons + 1))",
     "chao1 = seen + singletons * (singletons - 1) / 2.0", "the doubleton term of Chao1"),
    ("src/lenses/statistics.py", "arm.exposure *= self.keep", "arm.exposure *= 1.0", "the yield model's decay"),
]


def main() -> int:
    work = tempfile.mkdtemp(prefix="lenses-mutation-")
    for name in ("src", "tests", "pyproject.toml"):
        source = os.path.join(ROOT, name)
        (shutil.copytree if os.path.isdir(source) else shutil.copy)(source, os.path.join(work, name))
    survived, started, last = [], time.monotonic(), time.monotonic()
    for number, (path, old, new, what) in enumerate(MUTATIONS, 1):
        full = os.path.join(work, path)
        with open(full, encoding="utf-8") as handle:
            original = handle.read()
        if original.count(old) != 1:
            print("STALE  %s: the text to mutate occurs %d times in %s" % (what, original.count(old), path))
            survived.append(what)
            continue
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(original.replace(old, new))
        try:
            passed = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                                    cwd=work, capture_output=True, text=True, timeout=TIMEOUT).returncode == 0
        except subprocess.TimeoutExpired:
            passed = False  # the tests hang: nobody would miss that
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(original)
        if passed:
            survived.append(what)
            print("SURVIVED  %s (%s)" % (what, path), flush=True)
        now = time.monotonic()
        if now - last >= 60:
            last = now
            print("  %d of %d mutations, %.0f s spent, about %.0f s left, %d survived so far" % (
                number, len(MUTATIONS), now - started,
                (now - started) / number * (len(MUTATIONS) - number), len(survived)), flush=True)
    shutil.rmtree(work)
    print("%d of %d mutations were caught by the tests, %.0f s." % (
        len(MUTATIONS) - len(survived), len(MUTATIONS), time.monotonic() - started))
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
