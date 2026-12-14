"""Fill the library of reminders: algorithms and Rust coding gems.

src/lenses/library/categories.json is written by hand. This asks a model
for ENTRIES entries in every category, replaces entries that say the same
as an entry elsewhere (judged by name and by embedding similarity), has a
second call check every category for factual errors, and writes
one file per kind (algorithms.json, rust_gems.json, ...) next to the categories.

    python3 tools/build_library.py [--state runs/library] [--model MODEL] [--similar 0.9]

Every answer is cached in the state directory, so a second run only asks
for what is still missing.
"""

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from lenses.calls import Caller, log
from lenses.cli import BACKENDS, make_backend
from lenses.requests import Request, object_schema

LIBRARY = os.path.join(HERE, "..", "src", "lenses", "library")
ENTRIES = 10
WORDS_LEAST, WORDS_MOST = 25, 90
REPLACE_PASSES = 6

KINDS = {
    "algorithms": {
        "title": "computer science algorithms, data structures and approaches",
        "entry": ("an algorithm, data structure or approach. Its description says, in 30 to 55 words: what it "
                  "computes or guarantees, the idea that makes it work, its cost, and the mistake most often made "
                  "when implementing or applying it."),
    },
    "rust_gems": {
        "title": "Rust coding gems: idioms and techniques that solve a particular problem well",
        "entry": ("one concrete Rust idiom or technique. Its description says, in 30 to 55 words: the problem it "
                  "solves, the idiom itself with the real names of the types, functions, methods or attributes "
                  "in backticks, and the trap it avoids or carries. It must hold for stable Rust; name no "
                  "compiler version."),
    },
    "cpp_gems": {
        "title": "C++ coding gems: idioms and techniques that solve a particular problem well",
        "entry": ("one concrete C++ idiom or technique. Its description says, in 30 to 55 words: the problem it "
                  "solves, the idiom itself with the real names of the types, functions, keywords or attributes "
                  "in backticks, and the trap it avoids or carries. It must hold for standard C++; where it needs "
                  "a standard newer than C++17, say which."),
    },
    "anti_patterns": {
        "title": "anti-patterns and traps: mistakes that recur in real code and that a reviewer should recognise",
        "entry": ("one concrete anti-pattern. Its description says, in 30 to 55 words: the mistake as it looks in "
                  "code, with the real names of functions, types or syntax in backticks where it has them, a "
                  "concrete case in which it fails, and what to do instead."),
    },
    "performance_rules": {
        "title": "performance rules of thumb: the numbers and habits an engineer estimates with",
        "entry": ("one rule of thumb. Its description says, in 30 to 55 words: the rule with its numbers, given as "
                  "orders of magnitude or ranges for a current desktop or server processor and stated in cycles, "
                  "seconds or bytes per second; the reason behind it; and the design or review decision it "
                  "settles. Give no number more exactly than it is known, and say what it depends on."),
    },
    "typescript_gems": {
        "title": "TypeScript and JavaScript coding gems: idioms and techniques that solve a particular problem well",
        "entry": ("one concrete TypeScript or JavaScript idiom or technique. Its description says, in 30 to 55 "
                  "words: the problem it solves, the idiom itself with the real names of the functions, methods, "
                  "types or syntax in backticks, and the trap it avoids or carries. Say when it applies to "
                  "TypeScript only, and when it needs a recent language version or run-time."),
    },
    "go_gems": {
        "title": "Go coding gems: idioms and techniques that solve a particular problem well",
        "entry": ("one concrete Go idiom or technique. Its description says, in 30 to 55 words: the problem it "
                  "solves, the idiom itself with the real names of the functions, types, packages or syntax in "
                  "backticks, and the trap it avoids or carries. Where it needs a recent Go version, say which."),
    },
    "physics_laws": {
        "title": "laws of physics: laws, principles, theorems, equations, effects and relations",
        "entry": ("one law, principle, theorem, equation, effect or relation of physics. Its description says, in "
                  "30 to 55 words: the statement, with its formula in plain text and the meaning of the symbols "
                  "in SI units; the conditions under which it holds; and where it breaks down or is commonly "
                  "misapplied."),
    },
    "machine_learning": {
        "title": "machine learning and data science algorithms and methods",
        "entry": ("an algorithm or method of machine learning or data science. Its description says, in 30 to 55 "
                  "words: what it computes or guarantees, the idea that makes it work, its cost or what it needs "
                  "of the data, and the mistake most often made when implementing or applying it."),
    },
    "python_gems": {
        "title": "Python coding gems: idioms and techniques that solve a particular problem well",
        "entry": ("one concrete Python idiom or technique. Its description says, in 30 to 55 words: the problem it "
                  "solves, the idiom itself with the real names of the functions, methods, modules or syntax "
                  "in backticks, and the trap it avoids or carries. It must hold for Python 3.10 and later; "
                  "where it needs a newer version, say which."),
    },
}

FILL_SYSTEM = """You write entries for a library of short reminders. A working programmer reads three of them before reviewing or writing code, so that the technique is fresh in mind. Each entry must be correct, specific and useful on its own: a reader who knows the field should nod, and one who has forgotten the detail should get it back. Prefer the entries a strong engineer actually reaches for, then the less known ones that deserve to be; no filler, no two entries that say the same thing."""
ENTRY_SCHEMA = object_schema({
    "name": {"type": "string", "description": "The usual name, at most eight words."},
    "description": {"type": "string"},
})
FILL_SCHEMA = object_schema({"entries": {"type": "array", "items": ENTRY_SCHEMA}})

CHECK_SYSTEM = """You check short technical reminders for errors of fact: a wrong complexity, a wrong guarantee, a function or type that does not exist or does not behave as said, a misattributed idea, advice that is unsound. Style, emphasis and omissions are not errors. Most entries are correct; list only those with a real error, and give for each a corrected description of the same length and shape."""
CHECK_SCHEMA = object_schema({"corrections": {"type": "array", "items": object_schema({
    "name": {"type": "string", "description": "The entry's name exactly as given."},
    "error": {"type": "string"},
    "description": {"type": "string", "description": "The corrected description."},
})}})


def plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def slug(name: str) -> str:
    return plain(name).replace(" ", "-")


def words(text: str) -> int:
    return len(text.split())


def usable(entry, taken: set) -> bool:
    return (isinstance(entry, dict) and isinstance(entry.get("name"), str) and plain(entry["name"])
            and plain(entry["name"]) not in taken and isinstance(entry.get("description"), str)
            and WORDS_LEAST <= words(entry["description"]) <= WORDS_MOST and "\n" not in entry["description"])


def usable_entries(answer, count: int, taken: set) -> list:
    """The first `count` usable entries with names new to `taken` and to each other."""
    kept, seen = [], set(taken)
    for entry in (answer or {}).get("entries") or []:
        if usable(entry, seen):
            seen.add(plain(entry["name"]))
            kept.append({"name": entry["name"].strip(), "description": entry["description"].strip()})
    return kept[:count]


def fill_request(kind: str, categories: list, category: dict, count: int, taken: list, model: str,
                 attempt: int = 0) -> Request:
    others = "; ".join(c["name"] for c in categories if c["id"] != category["id"])
    prompt = ("LIBRARY: %s.\n\nCATEGORY: %s\nIt covers, for example: %s.\n\nThe library's other categories are: %s. "
              "Leave to them what is theirs.\n\nWrite %d entries for this category. Each is %s" % (
                  KINDS[kind]["title"], category["name"], category["scope"], others, count, KINDS[kind]["entry"]))
    if taken:
        prompt += ("\n\nThese are already in the library; write nothing that says the same as one of them:\n" +
                   "\n".join("- " + name for name in taken))
    if attempt:  # an earlier answer was unusable; the same request would be answered from the cache
        prompt += "\n\n(Request %d. Keep every description under 60 words and on one line.)" % (attempt + 1)
    return Request("library", FILL_SYSTEM, prompt, FILL_SCHEMA, model, meta={"category": category["id"]})


def check_request(kind: str, category: dict, entries: list, model: str) -> Request:
    prompt = "LIBRARY: %s.\nCATEGORY: %s\n\n%s" % (KINDS[kind]["title"], category["name"], "\n\n".join(
        "%s\n%s" % (entry["name"], entry["description"]) for entry in entries))
    return Request("library-check", CHECK_SYSTEM, prompt, CHECK_SCHEMA, model, meta={"category": category["id"]})


def similar_pairs(entries: list, embedder, threshold: float) -> list:
    """(similarity, i, j) with i < j for entries that say nearly the same."""
    import numpy as np
    vectors = embedder.embed(["%s: %s" % (e["name"], e["description"]) for e in entries], "library entries")
    products = vectors @ vectors.T
    pairs = [(float(products[i, j]), i, j) for i, j in zip(*np.where(np.triu(products, 1) >= threshold))]
    return sorted(pairs, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", action="append", choices=list(KINDS), help="only this kind (may repeat)")
    parser.add_argument("--state", default=os.path.join(HERE, "..", "runs", "library"))
    parser.add_argument("--backend", default="claude", choices=BACKENDS)
    parser.add_argument("--model", default=None)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--similar", type=float, default=0.9,
                        help="cosine similarity of two entries from which one is replaced")
    arguments = parser.parse_args()

    from lenses.embedding import BgeEmbedder
    os.makedirs(arguments.state, exist_ok=True)
    backend, model = make_backend(arguments.backend, arguments.state, arguments.model)
    caller = Caller(backend, os.path.join(arguments.state, "cache"), arguments.parallel)
    embedder = BgeEmbedder(arguments.state)
    with open(os.path.join(LIBRARY, "categories.json"), encoding="utf-8") as handle:
        categories = json.load(handle)
    started = time.monotonic()

    for kind in arguments.kind or KINDS:
        groups = categories[kind]
        held = {c["id"]: [] for c in groups}  # category id -> entries kept so far
        dropped = {c["id"]: [] for c in groups}  # names an answer may not repeat
        for attempt in range(REPLACE_PASSES):
            short = [c for c in groups if len(held[c["id"]]) < ENTRIES]
            if not short:
                break
            requests = [fill_request(kind, groups, c, ENTRIES - len(held[c["id"]]),
                                     [e["name"] for e in held[c["id"]]] + dropped[c["id"]], model, attempt)
                        for c in short]
            answers = caller.map(requests, "%s, pass %d" % (kind, attempt + 1))
            for category, answer in zip(short, answers):
                taken = {plain(e["name"]) for entries in held.values() for e in entries}
                taken |= {plain(name) for name in dropped[category["id"]]}
                for entry in (answer or {}).get("entries") or []:  # a name held elsewhere: say so next time
                    if isinstance(entry, dict) and plain(str(entry.get("name", ""))) in taken:
                        dropped[category["id"]].append(str(entry["name"]))
                for entry in usable_entries(answer, ENTRIES - len(held[category["id"]]), taken):
                    held[category["id"]].append(dict(entry, category=category["id"]))
            flat = [e for c in groups for e in held[c["id"]]]
            removed = {}  # index of a replaced entry -> index of the entry it resembles
            for similarity, i, j in similar_pairs(flat, embedder, arguments.similar):
                if i in removed or j in removed:
                    continue
                removed[j] = i  # the later category gives way
                log("  %.3f  %s / %s  ~  %s / %s: the second is replaced" % (
                    similarity, flat[i]["category"], flat[i]["name"], flat[j]["category"], flat[j]["name"]))
            for index, partner in removed.items():
                entry = flat[index]
                held[entry["category"]].remove(entry)
                dropped[entry["category"]] += [entry["name"], flat[partner]["name"]]
            log("%s after pass %d: %d of %d entries, %d replaced for likeness, %.0f s spent" % (
                kind, attempt + 1, sum(len(v) for v in held.values()), ENTRIES * len(groups), len(removed),
                time.monotonic() - started))
        short = [c["id"] for c in groups if len(held[c["id"]]) < ENTRIES]
        if short:
            raise SystemExit("%s: still short of entries after %d passes: %s" % (kind, REPLACE_PASSES, short))

        checks = caller.map([check_request(kind, c, held[c["id"]], model) for c in groups], "%s, checking" % kind)
        corrected = 0
        for category, answer in zip(groups, checks):
            if answer is None:
                raise SystemExit("%s: the check of %s failed" % (kind, category["id"]))
            by_name = {plain(e["name"]): e for e in held[category["id"]]}
            for correction in answer.get("corrections") or []:
                entry = by_name.get(plain(str(correction.get("name", ""))))
                text = str(correction.get("description", "")).strip()
                if entry is None or not WORDS_LEAST <= words(text) <= WORDS_MOST + 15 or "\n" in text:
                    log("  a correction for %s / %s cannot be applied: %s" % (
                        category["id"], correction.get("name"), correction.get("error")))
                    continue
                log("  corrected %s / %s: %s" % (category["id"], entry["name"], correction.get("error")))
                entry["description"] = text
                corrected += 1
        out = {"kind": kind, "title": KINDS[kind]["title"], "model": model, "categories": []}
        ids = set()
        for category in groups:
            entries = []
            for entry in held[category["id"]]:
                identity = "%s/%s" % (category["id"], slug(entry["name"]))
                if identity in ids:
                    raise SystemExit("two entries are named %s" % identity)
                ids.add(identity)
                entries.append({"id": identity, "name": entry["name"], "description": entry["description"]})
            out["categories"].append({"id": category["id"], "name": category["name"], "entries": entries,
                                      **({"language": category["language"]} if "language" in category else {})})
        path = os.path.join(LIBRARY, kind + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1, ensure_ascii=False)
            handle.write("\n")
        log("Wrote %s: %d entries in %d categories, %d corrected by the check, %.0f s spent" % (
            path, len(ids), len(groups), corrected, time.monotonic() - started))
    if caller.failures:
        log("%d calls failed; first: %s" % (len(caller.failures), caller.failures[0][1]))


if __name__ == "__main__":
    main()
