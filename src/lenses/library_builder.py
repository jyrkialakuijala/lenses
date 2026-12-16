"""Writing a kind of the library with a model: categories, entries, checks.

A kind (algorithms, the gems of a language, a domain a user adds such as
toxicology) is a list of categories with a fixed number of short entries
each. `propose_categories` has a model divide a domain into categories;
`fill_kind` has it write the entries of every category, replaces entries
that say the same as an entry elsewhere (by name, and by embedding
similarity when an embedder is given), and has a second call check every
category for errors of fact.

The purpose is breadth with little repetition: an entry is a reminder that
an expert reads in a few seconds, so each must stand alone, and two that
say the same waste a place in a prompt.
"""

import re
import time

from .calls import log
from .requests import Request, object_schema

ENTRIES = 10
WORDS_LEAST, WORDS_MOST = 25, 90
REPLACE_PASSES = 6

FILL_SYSTEM = """You write entries for a library of short reminders. A working programmer reads three of them before reviewing or writing code, so that the technique is fresh in mind. Each entry must be correct, specific and useful on its own: a reader who knows the field should nod, and one who has forgotten the detail should get it back. Prefer the entries a strong engineer actually reaches for, then the less known ones that deserve to be; no filler, no two entries that say the same thing."""
DOMAIN_FILL_SYSTEM = """You write entries for a library of short reminders about one field of knowledge. An expert reviewer reads a few of them before examining a piece of work, so that the idea is fresh in mind. Each entry must be correct, specific and useful on its own: a reader who knows the field should nod, and one who has forgotten the detail should get it back. Prefer what a strong practitioner of the field actually reaches for, then the less known things that deserve to be; no filler, no two entries that say the same thing."""
ENTRY_SCHEMA = object_schema({
    "name": {"type": "string", "description": "The usual name, at most eight words."},
    "description": {"type": "string"},
})
FILL_SCHEMA = object_schema({"entries": {"type": "array", "items": ENTRY_SCHEMA}})

CHECK_SYSTEM = """You check short technical reminders for errors of fact: a wrong complexity, a wrong guarantee, a function or type that does not exist or does not behave as said, a wrong number, formula, date or attribution, a misstated result, advice that is unsound. Style, emphasis and omissions are not errors. Most entries are correct; list only those with a real error, and give for each a corrected description of the same length and shape."""
CHECK_SCHEMA = object_schema({"corrections": {"type": "array", "items": object_schema({
    "name": {"type": "string", "description": "The entry's name exactly as given."},
    "error": {"type": "string"},
    "description": {"type": "string", "description": "The corrected description."},
})}})

CATEGORIES_SYSTEM = """You divide a field of knowledge into categories for a library of short reminders. Together the categories cover the working skill set of a broadly trained expert in the field: its foundations, its laws and standard models, its methods and instruments, its applied branches, its measures and units, its history where practitioners still use it, and its characteristic mistakes. Categories do not overlap, each is broad enough for ten distinct entries and narrow enough that the entries belong together."""
CATEGORIES_SCHEMA = object_schema({"categories": {"type": "array", "items": object_schema({
    "id": {"type": "string", "description": "Short lowercase identifier, letters, digits and hyphens."},
    "name": {"type": "string", "description": "A title of a few words."},
    "scope": {"type": "string", "description": "Six or seven examples of what it covers, separated by commas."},
})}})

DOMAIN_ENTRY = ("one law, principle, method, technique, concept, standard result, rule of thumb or characteristic "
                "mistake of the field. Its description says, in 30 to 55 words: what it states or does, in exact "
                "terms and with its numbers, formula or defining example where it has one; when it applies; and "
                "where it breaks down or is commonly misapplied.")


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


def usable_categories(answer, count: int) -> list:
    """The first `count` categories with distinct ids and names; fewer if
    the answer has fewer."""
    kept, seen_ids, seen_names = [], set(), set()
    for category in (answer or {}).get("categories") or []:
        try:
            identity, name, scope = slug(category["id"]), category["name"].strip(), category["scope"].strip()
        except (KeyError, TypeError, AttributeError):
            continue
        if identity and name and scope and identity not in seen_ids and plain(name) not in seen_names:
            seen_ids.add(identity)
            seen_names.add(plain(name))
            kept.append({"id": identity, "name": name, "scope": scope})
    return kept[:count]


def categories_request(domain: str, count: int, model: str, attempt: int = 0) -> Request:
    prompt = "FIELD: %s\n\nGive %d categories that together cover this field." % (domain, count)
    if attempt:
        prompt += " (Request %d: exactly %d, with distinct identifiers and names.)" % (attempt + 1, count)
    return Request("library-categories", CATEGORIES_SYSTEM, prompt, CATEGORIES_SCHEMA, model, meta={"domain": domain})


def propose_categories(caller, model: str, domain: str, count: int) -> list:
    """`count` categories for `domain`, proposed by the model."""
    for attempt in range(3):
        answer = caller.map(
            [categories_request(domain, count, model, attempt)], "categories of %s" % domain,
            validate=lambda request, data: len(usable_categories(data, count)) == count)[0]
        categories = usable_categories(answer, count)
        if len(categories) == count:
            return categories
    raise RuntimeError("the model gave no usable list of %d categories for %s%s" % (
        count, domain, "; first failure: %s" % caller.failures[0][1] if caller.failures else ""))


def fill_request(title: str, entry_text: str, system: str, categories: list, category: dict, count: int,
                 taken: list, model: str, attempt: int = 0) -> Request:
    others = "; ".join(c["name"] for c in categories if c["id"] != category["id"])
    prompt = ("LIBRARY: %s.\n\nCATEGORY: %s\nIt covers, for example: %s.\n\nThe library's other categories are: %s. "
              "Leave to them what is theirs.\n\nWrite %d entries for this category. Each is %s" % (
                  title, category["name"], category["scope"], others, count, entry_text))
    if taken:
        prompt += ("\n\nThese are already in the library; write nothing that says the same as one of them:\n" +
                   "\n".join("- " + name for name in taken))
    if attempt:  # an earlier answer was unusable; the same request would be answered from the cache
        prompt += "\n\n(Request %d. Keep every description under 60 words and on one line.)" % (attempt + 1)
    return Request("library", system, prompt, FILL_SCHEMA, model, meta={"category": category["id"]})


def check_request(title: str, category: dict, entries: list, model: str) -> Request:
    prompt = "LIBRARY: %s.\nCATEGORY: %s\n\n%s" % (title, category["name"], "\n\n".join(
        "%s\n%s" % (entry["name"], entry["description"]) for entry in entries))
    return Request("library-check", CHECK_SYSTEM, prompt, CHECK_SCHEMA, model, meta={"category": category["id"]})


def similar_pairs(entries: list, embedder, threshold: float) -> list:
    """(similarity, i, j) with i < j for entries that say nearly the same;
    none without an embedder."""
    if embedder is None or len(entries) < 2:
        return []
    import numpy as np
    vectors = embedder.embed(["%s: %s" % (e["name"], e["description"]) for e in entries], "library entries")
    products = vectors @ vectors.T
    pairs = [(float(products[i, j]), i, j) for i, j in zip(*np.where(np.triu(products, 1) >= threshold))]
    return sorted(pairs, reverse=True)


def fill_kind(caller, model: str, kind: str, title: str, entry_text: str, groups: list, embedder=None,
              similar: float = 0.9, system: str = FILL_SYSTEM, entries: int = ENTRIES) -> dict:
    """The finished kind: {"kind", "title", "model", "categories": [{"id",
    "name", "entries": [{"id", "name", "description"}]}]}, with `entries`
    entries in each category of `groups` ({"id", "name", "scope"}). Raises
    RuntimeError when a category cannot be filled or checked."""
    started = time.monotonic()
    held = {c["id"]: [] for c in groups}  # category id -> entries kept so far
    dropped = {c["id"]: [] for c in groups}  # names an answer may not repeat
    for attempt in range(REPLACE_PASSES):
        short = [c for c in groups if len(held[c["id"]]) < entries]
        if not short:
            break
        requests = [fill_request(title, entry_text, system, groups, c, entries - len(held[c["id"]]),
                                 [e["name"] for e in held[c["id"]]] + dropped[c["id"]], model, attempt)
                    for c in short]
        answers = caller.map(requests, "%s, pass %d" % (kind, attempt + 1))
        for category, answer in zip(short, answers):
            taken = {plain(e["name"]) for kept in held.values() for e in kept}
            taken |= {plain(name) for name in dropped[category["id"]]}
            for entry in (answer or {}).get("entries") or []:  # a name held elsewhere: say so next time
                name = str(entry.get("name") or "").strip() if isinstance(entry, dict) else ""
                if name and plain(name) in taken and name not in dropped[category["id"]]:
                    dropped[category["id"]].append(name)
            for entry in usable_entries(answer, entries - len(held[category["id"]]), taken):
                held[category["id"]].append(dict(entry, category=category["id"]))
        flat = [e for c in groups for e in held[c["id"]]]
        removed = {}  # index of a replaced entry -> index of the entry it resembles
        for similarity, i, j in similar_pairs(flat, embedder, similar):
            if i in removed or j in removed:
                continue
            removed[j] = i  # the later category gives way
            log("  %.3f  %s / %s  ~  %s / %s: the second is replaced" % (
                similarity, flat[i]["category"], flat[i]["name"], flat[j]["category"], flat[j]["name"]))
        for index, partner in removed.items():
            entry = flat[index]
            held[entry["category"]].remove(entry)
            for name in (entry["name"], flat[partner]["name"]):
                if name not in dropped[entry["category"]]:
                    dropped[entry["category"]].append(name)
        log("%s after pass %d: %d of %d entries, %d replaced for likeness, %.0f s spent" % (
            kind, attempt + 1, sum(len(v) for v in held.values()), entries * len(groups), len(removed),
            time.monotonic() - started))
    short = [c["id"] for c in groups if len(held[c["id"]]) < entries]
    if short:
        raise RuntimeError("%s: still short of entries after %d passes: %s%s" % (
            kind, REPLACE_PASSES, ", ".join(short),
            "; first failed call: %s" % caller.failures[0][1] if caller.failures else ""))

    checks = caller.map(
        [check_request(title, c, held[c["id"]], model) for c in groups], "%s, checking" % kind,
        validate=lambda request, data: isinstance(data.get("corrections"), list))
    corrected = 0
    for category, answer in zip(groups, checks):
        if answer is None or not isinstance(answer.get("corrections"), list):
            raise RuntimeError("%s: the check of %s failed" % (kind, category["id"]))
        by_name = {plain(e["name"]): e for e in held[category["id"]]}
        for correction in answer["corrections"]:
            if not isinstance(correction, dict):
                continue
            entry = by_name.get(plain(str(correction.get("name") or "")))
            text = str(correction.get("description") or "").strip()
            if entry is None or not WORDS_LEAST <= words(text) <= WORDS_MOST + 15 or "\n" in text:
                log("  a correction for %s / %s cannot be applied: %s" % (
                    category["id"], correction.get("name"), correction.get("error")))
                continue
            log("  corrected %s / %s: %s" % (category["id"], entry["name"], correction.get("error")))
            entry["description"] = text
            corrected += 1
    out = {"kind": kind, "title": title, "model": model, "categories": []}
    ids = set()
    for category in groups:
        written = []
        for entry in held[category["id"]]:
            identity = "%s/%s" % (category["id"], slug(entry["name"]))
            if identity in ids:
                raise RuntimeError("two entries are named %s" % identity)
            ids.add(identity)
            written.append({"id": identity, "name": entry["name"], "description": entry["description"]})
        out["categories"].append({"id": category["id"], "name": category["name"], "entries": written,
                                  **({"language": category["language"]} if "language" in category else {})})
    log("%s: %d entries in %d categories, %d corrected by the check, %.0f s spent" % (
        kind, len(ids), len(groups), corrected, time.monotonic() - started))
    return out
