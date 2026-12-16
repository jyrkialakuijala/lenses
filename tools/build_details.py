"""Write a compact full description of every algorithm in the library.

library/algorithms.json holds a two-sentence reminder per entry. This asks
a model, one category at a time, for a longer description of each: enough
to implement and apply it correctly from memory, in 250 to 600 words, and
for a rating of how much it pays off in practice. A second call checks
every category for factual errors. Writes library/algorithm_details.json
and docs/algorithms.md, the same texts to read, the highest rated first.

    python3 tools/build_details.py [--state runs/library] [--model MODEL]
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from lenses.calls import Caller, log, write_atomically
from lenses.cli import BACKENDS, make_backend
from lenses.requests import Request, object_schema

LIBRARY = os.path.join(HERE, "..", "src", "lenses", "library")
WORDS_LEAST, WORDS_MOST = 180, 900  # asked for 250 to 600; 1000 tokens are about 700 words
PASSES = 4
PAYOFF = {5: "decides outcomes across the whole field", 4: "a standard tool that pays off often",
          3: "the right tool in its own domain", 2: "narrow, but remarkable where it fits",
          1: "mostly of teaching or historical interest"}

WRITE_SYSTEM = """You write the entries of a compact reference of computer science algorithms for expert programmers. A reader goes through an entry just before writing or reviewing code, to have the technique exact in mind: the idea, the steps, the cost and the traps. Write densely and exactly, in plain prose with short pseudocode or formulas where they say it best; no history, no motivation beyond one sentence, no filler. Everything stated must be correct: complexities, invariants, constants, names."""
WRITE_SCHEMA = object_schema({"entries": {"type": "array", "items": object_schema({
    "name": {"type": "string", "description": "The entry's name exactly as given."},
    "detail": {"type": "string"},
    "payoff": {"type": "integer", "description": "1 to 5, as defined in the request."},
})}})

CHECK_SYSTEM = """You check entries of a technical reference for errors of fact: a wrong complexity, guarantee, invariant, formula or step, pseudocode that does not do what is claimed, a misattributed idea, unsound advice. Style, emphasis and omissions are not errors. Most entries are correct; list only those with a real error, and give for each the whole entry again, corrected, in the same length and shape."""
CHECK_SCHEMA = object_schema({"corrections": {"type": "array", "items": object_schema({
    "name": {"type": "string", "description": "The entry's name exactly as given."},
    "error": {"type": "string"},
    "detail": {"type": "string", "description": "The whole corrected entry."},
})}})


def words(text: str) -> int:
    return len(text.split())


def write_request(category: dict, entries: list, model: str) -> Request:
    scale = "\n".join("%d: %s" % (level, PAYOFF[level]) for level in sorted(PAYOFF, reverse=True))
    prompt = ("CATEGORY: %s\n\nWrite the full entry for each of these %d:\n%s\n\nEach entry, in 250 to 600 words "
              "(longer, up to 800, only where the algorithm is rich enough to earn it): the problem it solves and "
              "what it guarantees; the key idea; the steps, as tight pseudocode or formulas where that is "
              "clearest; time and space cost, with the constants or cache behaviour that matter in practice; "
              "when it is the right choice and what to use instead when it is not; the mistakes most often "
              "made implementing or applying it; the variants worth knowing. Plain text, line breaks allowed, "
              "no Markdown headings.\n\nAlso rate each entry's payoff in practice:\n%s" % (
                  category["name"], len(entries), "\n".join(
                      "- %s: %s" % (e["name"], e["description"]) for e in entries), scale))
    return Request("library-detail", WRITE_SYSTEM, prompt, WRITE_SCHEMA, model, meta={"category": category["id"]})


def check_request(category: dict, entries: list, details: dict, model: str) -> Request:
    prompt = "CATEGORY: %s\n\n%s" % (category["name"], "\n\n".join(
        "=== %s ===\n%s" % (e["name"], details[e["id"]]["detail"]) for e in entries))
    return Request("library-detail-check", CHECK_SYSTEM, prompt, CHECK_SCHEMA, model,
                   meta={"category": category["id"]})


REPAIR_SCHEMA = object_schema({"detail": {"type": "string", "description": "The whole corrected entry."}})


def repair_request(entry: dict, detail: str, error: str, model: str) -> Request:
    prompt = ("ENTRY: %s\n\n%s\n\nA checker found this error of fact in it:\n%s\n\nWrite the whole entry again "
              "with that error corrected and everything else kept: the same length, shape and plain-text form." % (
                  entry["name"], detail, error))
    return Request("library-detail-repair", WRITE_SYSTEM, prompt, REPAIR_SCHEMA, model, meta={"entry": entry["id"]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", default=os.path.join(HERE, "..", "runs", "library"))
    parser.add_argument("--backend", default="claude", choices=BACKENDS)
    parser.add_argument("--model", default=None)
    parser.add_argument("--parallel", type=int, default=8)
    arguments = parser.parse_args()

    os.makedirs(arguments.state, exist_ok=True)
    backend, model = make_backend(arguments.backend, arguments.state, arguments.model, timeout_seconds=1800)
    caller = Caller(backend, os.path.join(arguments.state, "cache"), arguments.parallel)
    with open(os.path.join(LIBRARY, "algorithms.json"), encoding="utf-8") as handle:
        categories = json.load(handle)["categories"]
    started = time.monotonic()
    details = {}  # entry id -> {"detail", "payoff"}

    for attempt in range(PASSES):
        # Half a category per call: ten entries of this length are too much for one answer.
        jobs = []
        for category in categories:
            missing = [e for e in category["entries"] if e["id"] not in details]
            jobs += [(category, missing[start:start + 5]) for start in range(0, len(missing), 5)]
        if not jobs:
            break
        answers = caller.map([write_request(c, entries, model) for c, entries in jobs],
                             "details, pass %d" % (attempt + 1))
        for (category, entries), answer in zip(jobs, answers):
            by_name = {e["name"]: e for e in entries}
            for given in (answer or {}).get("entries") or []:
                if not isinstance(given, dict):
                    continue
                entry = by_name.get(given.get("name"))
                text = str(given.get("detail") or "").strip()
                if entry is None or not WORDS_LEAST <= words(text) <= WORDS_MOST:
                    continue
                payoff = given.get("payoff")
                details[entry["id"]] = {
                    "detail": text,
                    "payoff": payoff if isinstance(payoff, int) and not isinstance(payoff, bool) and 1 <= payoff <= 5
                    else 3,
                }
        total = sum(len(c["entries"]) for c in categories)
        log("details after pass %d: %d of %d, %.0f s spent" % (
            attempt + 1, len(details), total, time.monotonic() - started))
    missing = [e["id"] for c in categories for e in c["entries"] if e["id"] not in details]
    if missing:
        raise SystemExit("no usable description after %d passes for: %s" % (PASSES, ", ".join(missing)))

    jobs = [(c, c["entries"][start:start + 5]) for c in categories for start in range(0, len(c["entries"]), 5)]
    checks = caller.map([check_request(c, entries, details, model) for c, entries in jobs], "details, checking")
    corrected, repairs = 0, []
    for (category, entries), answer in zip(jobs, checks):
        if answer is None:
            raise SystemExit("the check of %s failed" % category["id"])
        by_name = {e["name"]: e for e in entries}
        for correction in answer.get("corrections") or []:
            if not isinstance(correction, dict):
                continue
            entry = by_name.get(correction.get("name"))
            text = str(correction.get("detail") or "").strip()
            if entry is None:
                log("  a correction names no entry of %s: %s" % (category["id"], correction.get("name")))
            elif not WORDS_LEAST <= words(text) <= WORDS_MOST:
                # The checker gave the corrected passage and not the whole entry: have it rewritten.
                repairs.append((entry, str(correction.get("error", ""))))
            else:
                log("  corrected %s: %s" % (entry["id"], correction.get("error")))
                details[entry["id"]]["detail"] = text
                corrected += 1
    rewritten = caller.map([repair_request(entry, details[entry["id"]]["detail"], error, model)
                            for entry, error in repairs], "details, repairing")
    for (entry, error), answer in zip(repairs, rewritten):
        text = str((answer or {}).get("detail", "")).strip()
        if not WORDS_LEAST <= words(text) <= WORDS_MOST:
            raise SystemExit("%s has a known error and no usable rewrite: %s" % (entry["id"], error))
        log("  rewrote %s: %s" % (entry["id"], error))
        details[entry["id"]]["detail"] = text
        corrected += 1

    path = os.path.join(LIBRARY, "algorithm_details.json")
    write_atomically(path, json.dumps({"model": model, "details": details}, indent=1, ensure_ascii=False,
                                      sort_keys=True) + "\n")
    lengths = sorted(words(d["detail"]) for d in details.values())
    log("Wrote %s: %d descriptions, %d corrected by the check; words: median %d, longest %d; %.0f s spent" % (
        path, len(details), corrected, lengths[len(lengths) // 2], lengths[-1], time.monotonic() - started))

    lines = ["# Algorithms", "",
             "The %d algorithms of the lenses library, written by %s and checked by a second call of the same "
             "model (`tools/build_details.py`). Highest payoff first; within one payoff, by category." % (
                 len(details), model), ""]
    for level in sorted(PAYOFF, reverse=True):
        chosen = [(c, e) for c in categories for e in c["entries"] if details[e["id"]]["payoff"] == level]
        if not chosen:
            continue
        lines += ["## Payoff %d: %s (%d)" % (level, PAYOFF[level], len(chosen)), ""]
        for category, entry in chosen:
            lines += ["### %s" % entry["name"], "", "*%s.* %s" % (category["name"], entry["description"]), "",
                      "```text", details[entry["id"]]["detail"], "```", ""]
    document = os.path.join(HERE, "..", "docs", "algorithms.md")
    write_atomically(document, "\n".join(lines))
    log("Wrote %s" % document)
    if caller.failures:
        log("%d calls failed; first: %s" % (len(caller.failures), caller.failures[0][1]))


if __name__ == "__main__":
    main()
