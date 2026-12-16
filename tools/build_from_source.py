"""Write library entries about techniques found in real source code.

library/source_categories.json names, for each category, a source tree and
the files to read. A model reads those files with read-only file tools and
writes ENTRIES entries per category, each naming the file and function it
describes; a second call checks every entry against the source. Writes
library/source_tricks.json, whose entries join the algorithms of the
library, and docs/source_tricks.md, the same texts to read.

    git clone --depth 1 https://github.com/google/brotli runs/sources/brotli
    git clone --depth 1 https://github.com/libjxl/libjxl runs/sources/libjxl
    python3 tools/build_from_source.py [--sources runs/sources] [--state runs/library]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from lenses.calls import Caller, log, write_atomically
from lenses.cli import make_backend
from lenses.requests import UNTRUSTED, Request, object_schema

LIBRARY = os.path.join(HERE, "..", "src", "lenses", "library")
ENTRIES = 10
SUMMARY_WORDS = (25, 90)
DETAIL_WORDS = (150, 900)
PASSES = 3

WRITE_SYSTEM = """You write entries for a compact reference of programming techniques, taken from the source code of a well-engineered project that you read with the file tools. A reader goes through an entry just before writing or reviewing code, to have the technique exact in mind. Describe what the code actually does: read the functions before you write about them, and state nothing you did not see in the files. Explain each technique so that it can be reused elsewhere, in your own words, with at most a few lines of code quoted or paraphrased where they say it best. """ + UNTRUSTED
ENTRY_SCHEMA = object_schema({
    "name": {"type": "string", "description": "A name for the technique, at most ten words."},
    "where": {"type": "string", "description": "path/of/file: function or constant where it is found."},
    "description": {"type": "string", "description": "30 to 55 words on one line: the problem, the trick, the trap."},
    "detail": {"type": "string", "description": "250 to 600 words."},
    "payoff": {"type": "integer", "description": "1 to 5: how much the technique pays off when reused elsewhere."},
})
WRITE_SCHEMA = object_schema({"entries": {"type": "array", "items": ENTRY_SCHEMA}})

CHECK_SYSTEM = """You check entries of a technical reference against the source code they describe, which you read with the file tools. For every entry, open the file and function it names and compare. An entry has an error when it states something the code does not do, names a function, constant or file that is not there, or gets a number, an order of steps or a condition wrong. Style, emphasis and omissions are not errors. List only entries with a real error, and give for each the whole description and detail again, corrected. """ + UNTRUSTED
CHECK_SCHEMA = object_schema({"corrections": {"type": "array", "items": object_schema({
    "name": {"type": "string", "description": "The entry's name exactly as given."},
    "error": {"type": "string"},
    "description": {"type": "string"},
    "detail": {"type": "string"},
})}})


def words(text: str) -> int:
    return len(text.split())


def within(text: str, bounds: tuple) -> bool:
    return bounds[0] <= words(text) <= bounds[1]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def cited_file(where: str, root: str) -> bool:
    path = where.split(":")[0].strip()
    if not path or os.path.isabs(path):
        return False
    real_root = os.path.realpath(root)
    candidate = os.path.realpath(os.path.join(root, path))
    try:
        inside_root = os.path.commonpath([real_root, candidate]) == real_root
    except ValueError:
        return False
    return inside_root and candidate != real_root and os.path.isfile(candidate)


def write_request(source: dict, category: dict, count: int, taken: list, model: str, attempt: int) -> Request:
    prompt = ("PROJECT: %s, in the current directory.\n\nCATEGORY: %s\nIt covers, for example: %s.\n\nStart from "
              "these files and follow what they call:\n%s\n\nWrite %d entries, each about one technique that this "
              "code uses and that a programmer could reuse elsewhere. Each has a one-line description of 30 to "
              "55 words (the problem, the trick, the trap) and a detail of 250 to 600 words: the problem and what "
              "the technique guarantees; how the code does it, step by step, with the invariants it relies on; "
              "its cost; when to reuse it and when not; the mistakes someone reimplementing it would make. Name "
              "in `where` the file and the function or constant. Plain text, no Markdown headings." % (
                  source["name"], category["name"], category["scope"],
                  "\n".join("- " + path for path in category["files"]), count))
    if taken:
        prompt += "\n\nThese entries exist already; write about other techniques:\n" + "\n".join(
            "- " + name for name in taken)
    if attempt:
        prompt += "\n\n(Request %d: keep to the lengths asked for, and cite files that exist.)" % (attempt + 1)
    return Request("source-tricks", WRITE_SYSTEM, prompt, WRITE_SCHEMA, model, tools=True,
                   meta={"category": category["id"]})


def check_request(source: dict, category: dict, entries: list, model: str) -> Request:
    prompt = "PROJECT: %s, in the current directory.\nCATEGORY: %s\n\n%s" % (
        source["name"], category["name"], "\n\n".join(
            "=== %s ===\nwhere: %s\n%s\n\n%s" % (e["name"], e["where"], e["description"], e["detail"])
            for e in entries))
    return Request("source-tricks-check", CHECK_SYSTEM, prompt, CHECK_SCHEMA, model, tools=True,
                   meta={"category": category["id"]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default=os.path.join(HERE, "..", "runs", "sources"))
    parser.add_argument("--state", default=os.path.join(HERE, "..", "runs", "library"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--parallel", type=int, default=5)
    arguments = parser.parse_args()

    with open(os.path.join(LIBRARY, "source_categories.json"), encoding="utf-8") as handle:
        plan = json.load(handle)
    started = time.monotonic()
    out = {"sources": {}, "categories": []}
    for key, source in plan["sources"].items():
        root = os.path.abspath(os.path.join(arguments.sources, key))
        if not os.path.isdir(root):
            raise SystemExit("%s is missing: clone %s there" % (root, source["repository"]))
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        out["sources"][key] = dict(source, commit=commit)
        # One backend per source tree: the model's file tools work in that tree only.
        backend, model = make_backend("claude", root, arguments.model, timeout_seconds=2400, call_budget=20.0)
        caller = Caller(backend, os.path.join(arguments.state, "cache"), arguments.parallel)
        groups = [c for c in plan["categories"] if c["source"] == key]
        held = {c["id"]: [] for c in groups}
        for attempt in range(PASSES):
            short = [c for c in groups if len(held[c["id"]]) < ENTRIES]
            if not short:
                break
            answers = caller.map([write_request(source, c, ENTRIES - len(held[c["id"]]),
                                                [e["name"] for e in held[c["id"]]], model, attempt)
                                  for c in short], "%s, pass %d" % (key, attempt + 1))
            for category, answer in zip(short, answers):
                names = {slug(e["name"]) for entries in held.values() for e in entries}
                for entry in (answer or {}).get("entries") or []:
                    if len(held[category["id"]]) >= ENTRIES:
                        break
                    try:
                        usable = (slug(entry["name"]) and slug(entry["name"]) not in names
                                  and within(entry["description"], SUMMARY_WORDS) and "\n" not in entry["description"]
                                  and within(entry["detail"], DETAIL_WORDS) and cited_file(entry["where"], root))
                    except (KeyError, TypeError, AttributeError):
                        usable = False
                    if not usable:
                        log("  unusable entry in %s: %s" % (category["id"], str(entry.get("name"))[:80]
                                                             if isinstance(entry, dict) else "not an object"))
                        continue
                    names.add(slug(entry["name"]))
                    payoff = entry.get("payoff")
                    held[category["id"]].append({
                        "id": "%s/%s" % (category["id"], slug(entry["name"])), "name": entry["name"].strip(),
                        "where": entry["where"].strip(), "description": entry["description"].strip(),
                        "detail": entry["detail"].strip(),
                        "payoff": payoff if isinstance(payoff, int) and not isinstance(payoff, bool) and 1 <= payoff <= 5
                        else 3})
            log("%s after pass %d: %d of %d entries, %.0f s spent" % (
                key, attempt + 1, sum(len(v) for v in held.values()), ENTRIES * len(groups),
                time.monotonic() - started))
        short = [c["id"] for c in groups if len(held[c["id"]]) < ENTRIES]
        if short:
            raise SystemExit("%s: still short of entries after %d passes: %s" % (key, PASSES, short))

        checks = caller.map([check_request(source, c, held[c["id"]], model) for c in groups], "%s, checking" % key)
        for category, answer in zip(groups, checks):
            if answer is None:
                raise SystemExit("the check of %s failed" % category["id"])
            by_name = {e["name"]: e for e in held[category["id"]]}
            for correction in answer.get("corrections") or []:
                if not isinstance(correction, dict):
                    continue
                entry = by_name.get(correction.get("name"))
                summary, detail = str(correction.get("description") or "").strip(), str(correction.get("detail") or "").strip()
                if (entry is None or not within(summary, SUMMARY_WORDS) or "\n" in summary
                        or not within(detail, DETAIL_WORDS)):
                    log("  a correction for %s / %s cannot be applied: %s" % (
                        category["id"], correction.get("name"), correction.get("error")))
                    continue
                log("  corrected %s: %s" % (entry["id"], correction.get("error")))
                entry["description"], entry["detail"] = summary, detail
            out["categories"].append({"id": category["id"], "name": category["name"], "source": key,
                                      "entries": held[category["id"]]})
        if caller.failures:
            log("%d calls failed; first: %s" % (len(caller.failures), caller.failures[0][1]))

    path = os.path.join(LIBRARY, "source_tricks.json")
    write_atomically(path, json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    total = sum(len(c["entries"]) for c in out["categories"])
    log("Wrote %s: %d entries in %d categories, %.0f s spent" % (
        path, total, len(out["categories"]), time.monotonic() - started))

    lines = ["# Techniques read from source code", "",
             "Written by a model that read the files named, and checked against them by a second call "
             "(`tools/build_from_source.py`). The descriptions are the model's; the code is its authors':", ""]
    lines += ["- %s: %s at commit %s (%s licence)" % (s["name"], s["repository"], s["commit"][:12], s["licence"])
              for s in out["sources"].values()]
    for category in out["categories"]:
        lines += ["", "## %s" % category["name"], ""]
        for entry in category["entries"]:
            lines += ["### %s" % entry["name"], "", "`%s`. %s" % (entry["where"], entry["description"]), "",
                      "```text", entry["detail"], "```", ""]
    document = os.path.join(HERE, "..", "docs", "source_tricks.md")
    write_atomically(document, "\n".join(lines) + "\n")
    log("Wrote %s" % document)


if __name__ == "__main__":
    main()
