"""Fill the library of reminders: algorithms and Rust coding gems.

src/lenses/library/categories.json is written by hand. This asks a model
for ten entries in every category, replaces entries that say the same as an
entry elsewhere (judged by name and by embedding similarity), has a second
call check every category for factual errors (lenses/library_builder.py),
and writes
one file per kind (algorithms.json, rust_gems.json, ...) next to the categories.

    python3 tools/build_library.py [--state runs/library] [--model MODEL] [--similar 0.9]

Every answer is cached in the state directory, so a second run only asks
for what is still missing.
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
from lenses.library_builder import fill_kind

LIBRARY = os.path.join(HERE, "..", "src", "lenses", "library")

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
    "human_factors": {
        "title": "human cognition, perception, user interfaces, mental health, accessibility and cultural information processing",
        "entry": ("a phenomenon, condition, principle or cultural difference in human cognition, perception, "
                  "user interfaces, mental health, disability/accessibility or cross-cultural information "
                  "processing. Its description says, in 35 to 58 words: what it is with concrete numbers or "
                  "mechanisms where known, how it affects people using software or information systems, and "
                  "the mistake designers or engineers most often make."),
    },
    "python_gems": {
        "title": "Python coding gems: idioms and techniques that solve a particular problem well",
        "entry": ("one concrete Python idiom or technique. Its description says, in 30 to 55 words: the problem it "
                  "solves, the idiom itself with the real names of the functions, methods, modules or syntax "
                  "in backticks, and the trap it avoids or carries. It must hold for Python 3.10 and later; "
                  "where it needs a newer version, say which."),
    },
}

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
        try:
            out = fill_kind(caller, model, kind, KINDS[kind]["title"], KINDS[kind]["entry"], categories[kind],
                            embedder, arguments.similar)
        except RuntimeError as error:
            raise SystemExit(str(error))
        path = os.path.join(LIBRARY, kind + ".json")
        write_atomically(path, json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        log("Wrote %s, %.0f s spent" % (path, time.monotonic() - started))
    if caller.failures:
        log("%d calls failed; first: %s" % (len(caller.failures), caller.failures[0][1]))


if __name__ == "__main__":
    main()
