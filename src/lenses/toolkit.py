"""Reminders dealt to each expert: a few algorithms and coding gems, and on
request anti-patterns, performance rules, laws of physics, machine learning
methods, and human factors (cognition, UI, mental health, accessibility,
cross-cultural information processing and perception).

The library (the JSON files in library/, written by the scripts in tools/)
holds short descriptions in categories. By default every expert gets three
algorithms and three Python gems, in two or three sentences each, as things
fresh in mind, so that two experts with similar viewpoints still attend to
different things. Other languages can be chosen for the gems; with several,
each gives two. The other kinds, and the full descriptions of the
algorithms, are dealt only when asked for: on the planted-defect benchmark
the short default found as much as no reminders, while everything at once
(about 2600 words a prompt) found less. See `counts`.

Entries are dealt like cards from a shuffled pack, not drawn independently:
the pack goes round before an entry comes again, so all are used about
equally often, and one expert never holds two entries of one category.
"""

import dataclasses
import hashlib
import json
import os
import re
import sys

LIBRARY = os.path.join(os.path.dirname(__file__), "library")
KINDS = (("algorithms", "Algorithms and approaches"), ("anti_patterns", "Anti-patterns and traps"),
         ("performance_rules", "Performance rules of thumb"), ("physics_laws", "Laws of physics"),
         ("machine_learning", "Machine learning and data science methods"),
         ("human_factors", "Human cognition, perception, accessibility and culture"),
         ("rust_gems", "Rust coding gems"),
         ("cpp_gems", "C++ coding gems"), ("python_gems", "Python coding gems"),
         ("typescript_gems", "TypeScript and JavaScript coding gems"), ("go_gems", "Go coding gems"))
# The languages that have gems and anti-patterns of their own. A review deals
# those of the languages asked for; "auto" tells them from the file names.
LANGUAGE_SUFFIXES = {
    "rust": (".rs",),
    "cpp": (".cc", ".cpp", ".cxx", ".c", ".h", ".hh", ".hpp", ".hxx"),
    "python": (".py", ".pyi"),
    "typescript": (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"),
    "go": (".go",),
}
DETAILS = os.path.join(LIBRARY, "algorithm_details.json")
FROM_SOURCE = os.path.join(LIBRARY, "source_tricks.json")
DEFAULT_COUNT = 3
DEFAULT_LANGUAGES = ("python",)
# What a review can deal besides algorithms and gems, by the name it is asked for.
EXTRAS = {"traps": "anti_patterns", "performance": "performance_rules", "physics": "physics_laws",
          "learning": "machine_learning", "humans": "human_factors"}
FULL = "full"  # asks for the full description of each algorithm, not only its summary
# Names a user's domain cannot take: they mean something else on the command line or as a file.
RESERVED = set(EXTRAS) | set(EXTRAS.values()) | {FULL, "algorithms", "categories", "source_categories",
                                               "source_tricks", "algorithm_details", "auto", "none"}

HEADING = "WHAT YOU HAVE FRESH IN MIND"
FOR_REVIEW = """You went through these again recently and know them well. They are part of how you look at this scope, not a checklist: where one sharpens a suspicion that belongs to your viewpoint, use it; where none applies, ignore them. A project is not at fault for not using an algorithm or a gem, nor for being written in another language than the examples; an anti-pattern counts only where you find it in the files, with a concrete case in which it fails."""
FOR_CODING = """You went through these again recently and know them well. They are tools at hand, not requirements: use one where it solves the problem in front of you better than the obvious way, in the language of the project, and leave the others alone."""


def domains_directory() -> str:
    """Where the domains a user added are kept: one JSON file each."""
    return os.environ.get("LENSES_LIBRARY") or os.path.join(os.path.expanduser("~"), ".lenses", "library")


def domains() -> dict:
    """name -> {"path", "title", "entries", "categories"} of the domains a
    user added with `lenses domain`. A file that cannot be read is skipped
    with a warning, so that one damaged file does not stop every review."""
    found, directory = {}, domains_directory()
    if not os.path.isdir(directory):
        return found
    for file_name in sorted(os.listdir(directory)):
        name, extension = os.path.splitext(file_name)
        path = os.path.join(directory, file_name)
        if extension != ".json" or not usable_domain_name(name):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                content = json.load(handle)
            categories = content["categories"]
            if not isinstance(content.get("title"), str) or not isinstance(categories, list) or not categories:
                raise ValueError("missing title or categories")
            total_entries = 0
            for category in categories:
                entries = category["entries"]
                if not isinstance(category.get("id"), str) or not isinstance(category.get("name"), str) \
                        or not isinstance(entries, list) or not entries:
                    raise ValueError("malformed category")
                for entry in entries:
                    if not isinstance(entry, dict) or not all(
                            isinstance(entry.get(key), str) and entry[key].strip()
                            for key in ("id", "name", "description")):
                        raise ValueError("malformed entry")
                total_entries += len(entries)
            found[name] = {"path": path, "title": content["title"], "categories": len(categories),
                           "entries": total_entries}
        except (OSError, ValueError, KeyError, TypeError) as error:
            print("lenses: the domain file %s cannot be read and is left out (%s: %s)" % (
                path, type(error).__name__, error), file=sys.stderr)
    return found


def usable_domain_name(name: str) -> bool:
    """A domain's name is its file name and its word on the command line."""
    return (bool(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name))
            and name not in RESERVED and not name.endswith("_gems"))


def all_kinds() -> list:
    """(kind, title) of the kinds that ship with lenses, then of the user's domains."""
    return list(KINDS) + [(name, domain["title"]) for name, domain in domains().items()]


def load_library() -> dict:
    """kind -> list of entries {id, name, description, category, category_name}."""
    library, added = {}, domains()
    for kind, _ in all_kinds():
        path = added[kind]["path"] if kind in added else os.path.join(LIBRARY, kind + ".json")
        with open(path, encoding="utf-8") as handle:
            content = json.load(handle)
        library[kind] = [dict(entry, category=category["id"], category_name=category["name"], kind=kind,
                              language=category.get("language", ""))
                         for category in content["categories"] for entry in category["entries"]]
    if os.path.exists(DETAILS):  # the full descriptions of the algorithms, where they are written
        with open(DETAILS, encoding="utf-8") as handle:
            details = json.load(handle)["details"]
        library["algorithms"] = [dict(entry, **details.get(entry["id"], {})) for entry in library["algorithms"]]
    if os.path.exists(FROM_SOURCE):  # techniques read from real source code join the algorithms
        with open(FROM_SOURCE, encoding="utf-8") as handle:
            content = json.load(handle)
        library["algorithms"] += [
            dict(entry, category=category["id"], category_name=category["name"], kind="algorithms", language="")
            for category in content["categories"] for entry in category["entries"]]
    return library


def library_hash() -> str:
    digest = hashlib.sha256()
    paths = [os.path.join(LIBRARY, kind + ".json") for kind, _ in KINDS] + [DETAILS, FROM_SOURCE]
    for path in paths + [domain["path"] for domain in domains().values()]:
        if os.path.exists(path):
            with open(path, "rb") as handle:
                digest.update(handle.read())
    return digest.hexdigest()[:16]


def deal(entries: list, hands: int, count: int, rng) -> list:
    """`hands` lists of `count` entries. The pack is shuffled and dealt out;
    an entry whose category a hand already holds waits for the next hand."""
    if count < 0:
        raise ValueError("count must be 0 or more")
    if count == 0:
        return [[] for _ in range(hands)]
    if count > len({entry["category"] for entry in entries}):
        raise ValueError("a hand of %d needs %d categories" % (count, count))
    pack, dealt = [], []
    for _ in range(hands):
        hand, waiting = [], []
        while len(hand) < count:
            if not pack:
                pack = list(entries)
                rng.shuffle(pack)
                # After a new shuffle an entry can meet itself in the hand that spans the two packs.
                pack = [e for e in pack if e not in hand] + [e for e in pack if e in hand]
            entry = pack.pop(0)
            if any(entry["category"] == held["category"] for held in hand):
                if entry not in waiting:
                    waiting.append(entry)
            else:
                hand.append(entry)
        pack = waiting + pack
        dealt.append(hand)
    return dealt


def shown(entry: dict, full: bool = False) -> str:
    line = "- %s (%s): %s" % (entry["name"], entry["category_name"], entry["description"])
    if full and entry.get("detail"):  # the full description, set off under its one-line summary
        line += "\n\n" + "\n".join("    " + text if text else "" for text in entry["detail"].splitlines()) + "\n"
    return line


def reminder_text(hands: dict, introduction: str = FOR_REVIEW, full: bool = False) -> str:
    """`hands`: kind -> entries; the block that goes into a prompt."""
    parts = [HEADING + "\n" + introduction]
    for kind, title in all_kinds():
        if hands.get(kind):
            parts.append(title + "\n" + "\n".join(shown(entry, full) for entry in hands[kind]))
    return "\n\n".join(parts)


def languages_of(paths) -> list:
    """The languages among `paths` that the library has entries for; the
    default when the project is written in none of them."""
    paths = [path.lower() for path in paths]
    found = [name for name, suffixes in LANGUAGE_SUFFIXES.items() if any(p.endswith(suffixes) for p in paths)]
    return found or list(DEFAULT_LANGUAGES)


def chosen(library: dict, languages) -> dict:
    """The library cut down to `languages`: the gems of those languages, and
    the entries that belong to no language or to one of them."""
    return {kind: [entry for entry in entries if not entry.get("language") or entry["language"] in languages]
            for kind, entries in library.items()
            if not kind.endswith("_gems") or kind[:-len("_gems")] in languages}


def counts(count: int, languages, also=()) -> dict:
    """How many entries of each kind one agent gets: `count` algorithms;
    `count` gems when one language is chosen, and one fewer of each language
    when several are; one fewer than `count` of each kind named in `also`
    (see EXTRAS; or the name of a domain the user added). Never fewer than
    one of a kind."""
    fewer = max(1, count - 1)
    numbers = {"algorithms": count}
    for name in also:
        if name != FULL:  # a kind that ships with lenses, or a domain the user added, under its own name
            numbers[EXTRAS.get(name, name)] = fewer
    for language in languages:
        numbers[language + "_gems"] = count if len(languages) == 1 else fewer
    return numbers


def equip(experts: list, count: int, rng, library: dict = None, languages=DEFAULT_LANGUAGES, also=()) -> tuple:
    """The experts with their reminders, and what each was given: expert
    id -> entry ids. `count` and `also`: see `counts`. The deal depends on
    the set of expert ids, not on their order."""
    if count <= 0:
        return list(experts), {}
    library = chosen(load_library() if library is None else library, languages)
    numbers = counts(count, languages, also)
    kinds = [kind for kind in library if kind in numbers]
    order = sorted(range(len(experts)), key=lambda index: experts[index].id)
    hands = [{} for _ in experts]
    for kind in kinds:
        available = len({entry["category"] for entry in library[kind]})
        if not available:
            continue
        dealt = deal(library[kind], len(experts), min(numbers[kind], available), rng.fork("toolkit:" + kind))
        for index, hand in zip(order, dealt):
            hands[index][kind] = hand
    equipped = [dataclasses.replace(expert, reminders=reminder_text(hand, full=FULL in also))
                for expert, hand in zip(experts, hands)]
    given = {expert.id: ["%s:%s" % (kind, entry["id"]) for kind in kinds for entry in hand.get(kind, ())]
             for expert, hand in zip(experts, hands)}
    return equipped, given


def hand_for(label: str, count: int, library: dict = None, languages=DEFAULT_LANGUAGES, also=()) -> dict:
    """kind -> entries for one coding agent, a pure function of `label`."""
    from .rng import Rng
    library = chosen(load_library() if library is None else library, languages)
    numbers = counts(count, languages, also)
    rng = Rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little"))
    out = {}
    for kind in library:
        if kind not in numbers:
            continue
        available = len({entry["category"] for entry in library[kind]})
        if available:
            out[kind] = deal(library[kind], 1, min(numbers[kind], available), rng.fork("toolkit:" + kind))[0]
    return out
