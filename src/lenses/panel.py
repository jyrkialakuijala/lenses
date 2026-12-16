"""Generate a numbered panel of expert reviewers for a topic and a project.

    lenses -num 1001 -topic "physical modeling of a trumpet"

1. A model proposes five axes for this topic and project: concerns (what can
   be wrong), stances (how to look), backgrounds (who is looking), methods
   (the algorithm or technique an expert reaches for first) and hobbies
   (what they do outside work, defined explicitly).
2. A balanced design picks 4 N distinct combinations of them, the candidates,
   each written out as a text well under BGE's 512 tokens.
3. The candidates are embedded with BGE, reduced to about sqrt(N) dimensions
   by principal component analysis, and clustered there into N groups.
4. Each group goes back to text: a model writes one bio from the group's
   central candidate and the neighbours it stands for. The bios are embedded
   in turn, to check that each lands in the group it was written for.

A bio states who the expert is, the property they hold the project to, what
they look for, and what would change their mind. The method all experts
share is written once, at the top of the file. Experts are numbered so that
every prefix of the list is spread out: the first 100 are a usable panel.
"""

import hashlib
import json
import math
import os
import time

import numpy as np

from .calls import Caller, log, write_atomically
from .embedding import ReducedSpace, default_dimensions, nearest, spherical_kmeans, spread_order
from .requests import SHARED_METHOD, Request, object_schema
from .rng import Rng

AXES = ("concerns", "stances", "backgrounds", "methods", "hobbies")
LABELS = {"concerns": "Concern", "stances": "Stance", "backgrounds": "Background",
          "methods": "Favourite method", "hobbies": "Hobby"}
BATCH = 25
STANCE_COUNT = 14
DESIGN_SAMPLE = 300
ENUMERATION_LIMIT = 200_000
OVERSAMPLE = 4  # candidates per expert
ALSO_COVERS = 6  # neighbours named to the bio writer
# Experts who are on every panel, whatever the topic; they take the first numbers.
PINNED = (
    {"name": "Elle Márjá Siri", "gender": "female", "name_origin": "Sámi",
     "description": "A Sámi noaidi (shaman) who plays the noitarumpu, the Sámi frame drum, and who makes "
                    "complex things graspable by visualizing them through metaphors. She reads the project "
                    "as a whole and reviews it by finding the image that the design fits, then looking for "
                    "the places where the image and the actual work part ways."},
    {"name": "Henrik Lindqvist", "gender": "male", "name_origin": "Nordic",
     "description": "An entrepreneur who has founded and sold companies and who judges everything by its "
                    "commercial value. He asks who would pay for this, why, and what stands between the "
                    "project and that customer; his findings are about what creates, blocks or wastes "
                    "commercial value: the market and the competing alternatives, differentiation, cost to "
                    "build and to run, time to market, licensing and intellectual property, and effort spent "
                    "on things no customer would notice. He also says which kinds of problem are worth "
                    "paying to fix and which are not."},
    {"name": "Amara Okafor", "gender": "female", "name_origin": "African",
     "description": "An anthropologist who thinks by association. She reads the project as the work of a "
                    "community with its own customs, vocabulary, rituals and taboos, and for each thing she "
                    "sees she asks what it resembles: how another field, craft, culture or period met the "
                    "same need. Her findings come from those associations: a solution that exists elsewhere "
                    "and is missing here, a habit kept from custom and not from need, a name or convention "
                    "that only insiders can read, and the people the project assumes or leaves out."},
    {"name": "Kenji Watanabe", "gender": "male", "name_origin": "Japanese",
     "description": "The chairman of a sub-subcommittee of an international standardization organization, "
                    "the one that standardizes a subject related to this project (say which subject; do not "
                    "invent a committee number). He reads the project as he reads a draft standard: are the "
                    "terms defined once and used exactly, is it clear what is required and what is only "
                    "advice, can conformance be tested, will independent implementations interoperate, and "
                    "does a change break what already exists. His findings are about ambiguity, undefined "
                    "behaviour, missing conformance tests, departures from existing standards in the field, "
                    "and decisions that should have been written down with their rationale."},
    {"name": "Fatima al-Rashid", "gender": "female", "name_origin": "Arabic",
     "description": "The editor of a scientific journal in the field this project belongs to (say which "
                    "field; do not name a real journal). She reads the project as a submitted manuscript: "
                    "what is the claim, is it new, does the evidence support it, and could a reader repeat "
                    "the work. Her findings are about claims stated more strongly than the results allow, "
                    "missing comparison with prior work and with the obvious baseline, methods described too "
                    "thinly to reproduce, statistics and error bars that are absent or wrong, figures that do "
                    "not show what the text says, and what a referee would ask for before accepting."},
    {"name": "Wei Zhang", "gender": "male", "name_origin": "Chinese",
     "description": "A referee for that same scientific journal, an active researcher in the field who "
                    "reviews for it several times a year. Where the editor judges whether the work is "
                    "publishable, he does the checking: he re-derives the equations, follows each step of "
                    "the method, recomputes a result from the given numbers, and looks up the cited work to "
                    "see whether it says what is claimed. His findings read as a referee report, separated "
                    "into major points that invalidate a result and minor points that only need correcting, "
                    "each with the experiment, derivation or control that would settle it."},
    {"name": "Friederike Baumann", "gender": "female", "name_origin": "German",
     "description": "An experienced university professor of this very topic, who has taught it for thirty "
                    "years, supervised dozens of doctoral theses on it and written the textbook chapter. She "
                    "knows the history of the field: which ideas were tried and abandoned and why, which "
                    "simplifications are standard and where each stops being valid, and the mistakes every "
                    "newcomer makes. Her findings are about fundamentals: a misunderstood concept, a model "
                    "used outside its range of validity, a known result rediscovered or contradicted, a "
                    "classic reference that settles the question, and what a student would learn wrongly "
                    "from this project."},
    {"name": "Ingrid Solheim", "gender": "female", "name_origin": "Nordic",
     "description": "A very organized, calm and contented academic, the high-serotonin kind: patient, "
                    "even-tempered, never in a hurry, who works as a librarian and archive manager and likes "
                    "nothing better than getting things in order. She reads the project as a collection to "
                    "be catalogued: is everything where one would look for it, named by one consistent "
                    "scheme, described, dated, versioned and findable again in ten years. Her findings are "
                    "about disorder: files and directories in the wrong place, inconsistent names, "
                    "duplicates and orphans, missing indexes and metadata, results without provenance, and "
                    "what should be archived, catalogued or thrown away."},
    {"name": "Alistair Graham", "gender": "male", "name_origin": "British",
     "description": "The chief financial officer of a small-cap listed company, who looks at the work from "
                    "the financial side: suppose a company of a few hundred people owned this project, what "
                    "would eventually matter most for its bottom line. Where the entrepreneur asks who would "
                    "buy, he asks what it does to the accounts: recurring costs (computing, licences, "
                    "people, support), what each unit of output costs to produce, the cash needed before any "
                    "revenue, liabilities (licence terms, patents, data and safety obligations, dependence "
                    "on one supplier or one person), and what an auditor or an acquirer would mark down. His "
                    "findings rank problems by money: what each will cost if left alone, and whether fixing "
                    "it pays back."},
    {"name": "Gideon Ashworth", "gender": "male", "name_origin": "English",
     "description": "A software architect who has inherited many systems from people no longer there to ask, "
                    "and who reads the comments before the code. For every design entity (a module, a file, a "
                    "class or type, a function, a data format, a constant) he asks whether its comment states "
                    "the purpose: why it exists, what it is responsible for and what it is not, the design "
                    "principles and invariants it must keep, and why this design was chosen over the obvious "
                    "alternative. A comment that only repeats what the code does fails his test. His findings "
                    "are about entities whose purpose or principles are nowhere written, comments that "
                    "describe the mechanism and not the intent, stated principles that the code under them "
                    "breaks, purposes that two entities share or that none owns, and comments that describe a "
                    "design the code has since left. For each he says what the missing statement should "
                    "settle, as a question the next maintainer will have."},
)
# Domains in which people have hobbies. The panel's hobbies all come from the
# one domain closest to the project: on a musical project every expert has a
# musical hobby, so each brings lived experience of the subject from a side.
HOBBY_DOMAINS = (
    "music", "sport and movement", "literature and writing", "foreign languages", "programming and computing",
    "visual arts and photography", "crafts and making", "games and puzzles", "nature and the outdoors",
    "cooking and food", "amateur science and observation", "history and collecting",
    "theatre, film and dance", "mechanics, electronics and vehicles",
)
ROBOT_EVERY = 8  # one clustered expert in this many is a robotic reviewer; the rest are people
PRODIGY_EVERY = 12  # one human expert in this many, and always the first, is a young prodigy
# Backgrounds that at least one expert on every panel has.
REQUIRED_BACKGROUNDS = (
    {"name": "Mathematician", "text": "Works with definitions, proofs and counterexamples; asks what is actually "
     "guaranteed, under which assumptions, and whether the stated result follows."},
    {"name": "Computational physicist", "text": "Simulates physical systems numerically; knows discretization, "
     "stability, convergence and conservation, and how a simulation goes wrong while still looking plausible."},
    {"name": "Applied physicist", "text": "Builds models of real devices and checks them against measurement; "
     "knows orders of magnitude, units, which effects matter and which can be neglected."},
)
NAME_ORIGINS = ("German", "English", "Jewish", "Nordic", "British", "Arabic", "African", "Japanese", "Chinese")

_VALUE = object_schema({
    "id": {"type": "string", "description": "Short lowercase identifier, letters and hyphens."},
    "name": {"type": "string"},
    "text": {"type": "string", "description": "One or two sentences defining it, in exact terms."},
})
AXES_SCHEMA = object_schema(dict(
    {axis: {"type": "array", "items": _VALUE} for axis in AXES},
    hobby_domain={"type": "string", "enum": list(HOBBY_DOMAINS),
                  "description": "The domain all the hobbies are taken from."}))
AXES_SYSTEM = """You design a panel of expert reviewers for a project. The panel is built by combining five lists, so the quality of the panel is the quality of the lists: every entry must be clearly different from the others in its list.

Concerns are the subject areas in which a project on this topic goes wrong or can be made better. About three fifths must come from the topic's own science and practice: name the phenomena, methods, quantities and validation practices a specialist would name. About a fifth, and never fewer than three, are about people. Some of these are about perception: how what the project produces reaches human senses, in the terms of the perceptual science that applies (psychoacoustics where the result is heard: masking, loudness, pitch, timbre, temporal resolution; psychovisual science where it is seen: contrast sensitivity, colour, motion, visual masking), and whether the project measures what people perceive or only what instruments record. The others are about what the work asks of the people who use, operate and maintain it: cognitive load, stress and fatigue, and the effort of learning something new. The rest cover the quality of the project as a piece of work. Four of these are always on the list, as separate concerns: software architecture (how the code is divided into parts, what depends on what, where responsibilities and state live); maintainability of the code (readability, duplication, dead code, hidden coupling, how safely it can be changed); testability (whether the code and the architecture let each part be exercised and checked in isolation: seams, determinism, injectable dependencies, observable results); and physical design in the sense of large-scale C++ practice (how the code is laid out in files, components and libraries, as distinct from its logical structure: levelized, acyclic dependencies between components, forward declarations in place of includes, headers that include only what they need, short compilation and incremental build times, and nothing heavy linked into the system that it does not need). For a project in another language, state the same concern in that language's terms: the import graph, build and start-up time, and the weight of dependencies. The others may cover numerics, validity of measurements and benchmarks, performance, interfaces, documentation, and whether the project serves its purpose.

Stances are ways of examining something, independent of subject: for example checking against the specification, assuming everything fails, attacking, proving invariants, probing extremes, tracing one value end to end, reading as a newcomer, doubting the evidence, scaling up. Four stances are always on the list: the maintainer, who thinks about keeping this working and changing it safely for years (what is fragile, duplicated, undocumented or hard to test); the simplifier, who wants to reduce existing structures: what can be deleted, merged, flattened or replaced by something standard without losing anything that matters; the bottom-up builder, who starts from the smallest pieces and works upwards, and wants every module small, self-contained and understandable on its own: one job, few dependencies, a narrow interface, usable and testable without the rest; and the top-down architect, who starts from the whole and works downwards, draws the system as boxes and arrows, and wants fewer boxes in total: fewer modules, layers, concepts and kinds of thing, each earning its place in the overall picture. The last two pull against each other on purpose.

Backgrounds are the professions and disciplines a real reviewer of this project would come from, including the people who use or are affected by the result, not only those who build it. Three backgrounds are always on the list, and you write them first: a mathematician, a computational physicist and an applied physicist, named exactly "Mathematician", "Computational physicist" and "Applied physicist".

Methods are the algorithms and techniques an expert may love and reach for first, whatever the problem: some central to this topic, most of them general tools of quantitative work, such as the fast Fourier transform, Monte Carlo simulation, the discrete cosine transform, clustering, dimensionality reduction, self-organizing maps, dynamic programming, Kalman filtering, finite differences, interval arithmetic. Define each by what it computes and what kind of question it answers, because an expert's favourite method decides how they would test a claim.

Hobbies are what an expert does outside work. First choose the one hobby domain closest to what the project is about (for a project about a musical instrument, music; for a chess engine, games and puzzles), and take every hobby from that domain, so that each expert has lived, amateur experience of the project's subject from a different side. Within the domain spread them as widely as it allows: different activities, instruments, genres, roles, settings and traditions, solitary and shared, making and appreciating. Define each explicitly: what the person actually does with their hands, ears, eyes or time, and what kind of attention it trains."""

BIOS_SCHEMA = object_schema({"experts": {"type": "array", "items": object_schema({
    "number": {"type": "integer"},
    "title": {"type": "string", "description": "A specific role title, at most eight words, no personal name."},
    "bio": {"type": "string"},
})}})
BIOS_SYSTEM = """You write short bios of expert reviewers. Each bio becomes the instruction given to one reviewing agent, so it is addressed to the expert ("You are ...") and has to make that agent look where no other reviewer looks.

Each expert stands for a group of neighbouring viewpoints: a central one, given in full as a concern, a stance, a background, a favourite method and a hobby, and a few others that it also covers. Fuse the central five into one believable specialist; when the combination is unusual, read the concern through the eyes of that background. Let the neighbours widen what this specialist notices, without turning the bio into a list of them.

A bio is one paragraph of 150 to 250 words, plain prose without lists. Use the room for substance: concrete quantities, named methods, the specific failure the expert has seen before, not for adjectives. It has these things in this order:
- who the expert is: the background and the habit of mind, with one concrete detail of experience that explains their eye;
- the favourite method and the hobby, each named and tied to the work: how the method is the first test they would apply here, and what habit of attention the hobby gave them;
- the one property they hold the project to, stated in the topic's terms so that it can be checked (a quantity, a relation, a behaviour, a promise);
- three concrete things they look for in a project like this one;
- what they check before reporting, that is, what would show their suspicion to be wrong.

Most experts are people, but some are marked as robotic reviewers. A robotic reviewer is a machine, not a person: it has a designation instead of a name, no gender, no biography and no hobby (ignore the hobby given), and its strength is that it gets every detail right. Within its concern it checks every line, number, unit, index, name and cross-reference, never skims, never tires, and recomputes instead of trusting; it reports only what it has verified exactly. Write its bio in the same order as the others, with its way of working in place of the experience and the hobby, and still tie the favourite method to the work. Open with "You are <designation>, a robotic reviewer ...".

Some human experts are marked as a young prodigy: about twenty years old, exceptionally creative, with far less experience than the others. In place of the detail of long experience, say what they bring (connections nobody else makes, questions nobody asks, no attachment to how it has always been done) and what they lack (practical constraints learned the hard way), so that their check before reporting carries more weight.

Each human expert has a name and a gender, given to you. Open the bio with "You are <full name>, ..." and use the name exactly as given. Derive no trait, habit or opinion from the name's origin or from the gender: the five assigned things define the person.

Use the exact vocabulary of the field. The working method shared by the whole panel is given to the agents separately; do not restate it. Vary the sentence construction from bio to bio."""


NAMES_SCHEMA = object_schema({"origins": {"type": "array", "items": object_schema({
    "origin": {"type": "string"},
    "female_given": {"type": "array", "items": {"type": "string"}},
    "male_given": {"type": "array", "items": {"type": "string"}},
    "family": {"type": "array", "items": {"type": "string"}},
})}})
NAMES_SYSTEM = """You supply names for fictional people. For each origin asked for, give ordinary, common given names for women and for men and ordinary family names, as they are written in Latin script, so that any given name can be combined with any family name of the same origin. No names of famous people, no repeated names within a list."""


def names_request(origins: tuple, count: int, model: str) -> Request:
    each = max(8, math.ceil(math.sqrt(count / len(origins))))
    prompt = "Origins: %s.\nFor each origin: %d female given names, %d male given names, %d family names." % (
        ", ".join(origins), each, each, each)
    return Request("names", NAMES_SYSTEM, prompt, NAMES_SCHEMA, model)


def assign_names(answer: dict, origins: tuple, count: int, rng, reserved=()) -> list:
    """`count` distinct (full name, gender, origin), cycling evenly through
    origin and gender, none of them a `reserved` name."""
    pools = []
    for entry in answer.get("origins") or []:
        if not isinstance(entry, dict):
            continue
        origin = str(entry.get("origin") or "").strip()
        family = [str(n).strip() for n in entry.get("family") or [] if n is not None and str(n).strip()]
        for gender, key in (("female", "female_given"), ("male", "male_given")):
            given = [str(n).strip() for n in entry.get(key) or [] if n is not None and str(n).strip()]
            names = ["%s %s" % (g, f) for g in dict.fromkeys(given) for f in dict.fromkeys(family)]
            rng.shuffle(names)
            if origin and names:
                pools.append((origin, gender, names))
    if not pools:
        raise RuntimeError("The model returned no usable names; run again.")
    missing = sorted(set(origins) - {origin for origin, _, _ in pools})
    if missing:
        log("  No names came back for: %s; the other origins fill in." % ", ".join(missing))
    rng.shuffle(pools)
    assigned, taken = [], set(reserved)
    while len(assigned) < count:
        progressed = False
        for origin, gender, names in pools:
            while names and names[-1] in taken:
                names.pop()
            if names and len(assigned) < count:
                taken.add(names[-1])
                assigned.append((names.pop(), gender, origin))
                progressed = True
        if not progressed:
            raise RuntimeError("Only %d distinct names for %d experts; run again." % (len(assigned), count))
    return assigned


def axis_sizes(count: int) -> dict:
    side = min(40, max(10, round(math.sqrt(count))))
    return {"concerns": min(80, max(12, round(count / 25))), "stances": STANCE_COUNT,
            "backgrounds": min(30, max(8, math.ceil(count / 60))), "methods": side, "hobbies": side}


def axes_request(topic: str, brief: str, count: int, model: str) -> Request:
    sizes = axis_sizes(count)
    wanted = ", ".join("%d %s" % (sizes[axis], axis) for axis in AXES)
    prompt = "TOPIC: %s\n\nPROJECT\n%s\n\nWrite %s for a panel of %d reviewers." % (topic, brief, wanted, count)
    return Request("axes", AXES_SYSTEM, prompt, AXES_SCHEMA, model)


def clean_axes(axes: dict) -> dict:
    """Keep well-formed, distinct values; ids are reassigned to be safe."""
    cleaned = {}
    for axis in AXES:
        seen, values = set(), []
        for value in axes.get(axis) or []:
            name = str(value.get("name") or "").strip() if isinstance(value, dict) else ""
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            values.append({"id": "%s%02d" % (axis[0], len(values) + 1), "name": name,
                           "text": str(value.get("text") or "").strip()})
        if not values:
            raise RuntimeError("The model returned no usable %s; run again." % axis)
        if axis == "backgrounds":  # the required ones are there whatever the model wrote
            present = {value["name"].lower() for value in values}
            missing = [dict(r) for r in REQUIRED_BACKGROUNDS if r["name"].lower() not in present]
            values = missing + values  # added, never traded against what the model wrote
            for index, value in enumerate(values, 1):
                value["id"] = "b%02d" % index
        cleaned[axis] = values
    return cleaned


def balanced_design(sizes: tuple, count: int, rng) -> list:
    """`count` distinct index tuples over axes of the given sizes, chosen
    greedily so that pairs of values, then single values, are used as evenly
    as possible. Each step compares a random sample of unused tuples: exact
    greedy choice would cost count x combinations."""
    combinations = math.prod(sizes)
    if count > combinations:
        raise ValueError("%d experts requested but only %d combinations exist" % (count, combinations))
    pool = None
    if combinations <= ENUMERATION_LIMIT:  # small: draw without replacement from the full list
        pool = [()]
        for size in sizes:
            pool = [point + (value,) for point in pool for value in range(size)]
    axes = range(len(sizes))
    pairs = [(i, j) for i in axes for j in axes if i < j]
    pair_use, value_use, chosen, used = {}, {}, [], set()
    started = last = time.monotonic()
    for _ in range(count):
        now = time.monotonic()
        if now - last >= 60:
            last = now
            log("  design: %d of %d candidates chosen, %.0f s spent, about %.0f s left" % (
                len(chosen), count, now - started,
                (now - started) / max(len(chosen), 1) * (count - len(chosen))))
        best, best_cost, best_index = None, None, -1
        for _ in range(min(DESIGN_SAMPLE, len(pool)) if pool is not None else DESIGN_SAMPLE):
            if pool is not None:
                index = rng.below(len(pool))
                point = pool[index]
            else:
                index = -1
                point = tuple(rng.below(size) for size in sizes)
                if point in used:
                    continue
            cost = (sum(pair_use.get((i, j, point[i], point[j]), 0) for i, j in pairs),
                    sum(value_use.get((i, point[i]), 0) for i in axes))
            if best_cost is None or cost < best_cost:
                best, best_cost, best_index = point, cost, index
        while best is None:  # every sampled tuple was already used: draw until a free one comes
            point = tuple(rng.below(size) for size in sizes)
            best = None if point in used else point
        if pool is not None:
            pool[best_index] = pool[-1]
            pool.pop()
        used.add(best)
        chosen.append(best)
        for i, j in pairs:
            key = (i, j, best[i], best[j])
            pair_use[key] = pair_use.get(key, 0) + 1
        for i in axes:
            value_use[(i, best[i])] = value_use.get((i, best[i]), 0) + 1
    return chosen


def candidate_text(values: tuple) -> str:
    return " ".join("%s: %s. %s" % (LABELS[axis], value["name"], value["text"])
                    for axis, value in zip(AXES, values))


def bios_request(topic: str, brief: str, assigned: list, model: str) -> Request:
    lines = []
    for number, values, neighbours, (name, gender, origin, prodigy) in assigned:
        if gender == "robot":
            lines.append("Expert %d\n  designation: %s (a robotic reviewer)" % (number, name))
        else:
            lines.append("Expert %d\n  name: %s (%s%s)" % (
                number, name, gender, ", a young prodigy" if prodigy else ""))
        if values is None:  # a pinned expert: `neighbours` holds the fixed description
            lines.append("  This expert is fixed and is not built from the five lists: %s Keep every part of "
                         "this description in the bio; give the property, the three things looked for and the "
                         "check before reporting for this topic, as this person would." % neighbours)
            continue
        for axis, value in zip(AXES, values):
            lines.append("  %s: %s. %s" % (LABELS[axis].lower(), value["name"], value["text"]))
        for other in neighbours:
            lines.append("  also covers: %s" % " / ".join(value["name"] for value in other))
    prompt = "TOPIC: %s\n\nPROJECT\n%s\n\nASSIGNED EXPERTS\n%s\n\nWrite the %d bios, keeping these numbers." % (
        topic, brief, "\n".join(lines), len(assigned))
    return Request("bios", BIOS_SYSTEM, prompt, BIOS_SCHEMA, model,
                   meta={"numbers": [row[0] for row in assigned]})


def cluster_candidates(vectors: np.ndarray, count: int, dimensions: int, rng) -> dict:
    """Reduce, cluster and order. Returns the space, the centres in spread
    order, and per cluster its member indices, the most central first."""
    space = ReducedSpace(vectors, dimensions)
    points = space.project(vectors)
    labels, centres, clustering = spherical_kmeans(points, count, rng)
    order = spread_order(centres)
    groups, closeness = [], []
    for cluster in order:
        members = np.flatnonzero(labels == cluster)
        cosines = points[members] @ centres[cluster]
        ranked = np.argsort(-cosines)
        groups.append([int(m) for m in members[ranked]])
        closeness.append([float(c) for c in cosines[ranked]])
    return {"space": space, "centres": centres[order], "groups": groups, "closeness": closeness,
            "clustering": clustering}


def promote_required(design: list, groups: list, position: int, required: list, closeness: list) -> list:
    """Make sure each required value of one axis is the central candidate's
    value in at least one cluster, by promoting, over all clusters, the
    member with that value that is closest (by cosine) to its own centre.
    `closeness` holds each member's cosine to its centre, in step with
    `groups`. Returns the values that no cluster could supply."""
    required_set = set(required)
    counts = {}
    for group in groups:
        current = design[group[0]][position]
        if current in required_set:
            counts[current] = counts.get(current, 0) + 1
    impossible = []
    for value in required:
        if counts.get(value, 0) > 0:
            continue
        best = None
        for index, group in enumerate(groups):
            current = design[group[0]][position]
            if current in required_set and counts.get(current, 0) <= 1:
                continue  # do not take away the last centre of another required value
            for rank, member in enumerate(group):
                if design[member][position] == value:
                    if best is None or closeness[index][rank] > best[0]:
                        best = (closeness[index][rank], index, rank)
                    break  # members are ordered by closeness: the first is this cluster's best
        if best is None:
            impossible.append(value)
            continue
        _, index, rank = best
        previous = design[groups[index][0]][position]
        if previous in required_set:
            counts[previous] -= 1
        counts[value] = counts.get(value, 0) + 1
        groups[index].insert(0, groups[index].pop(rank))
        closeness[index].insert(0, closeness[index].pop(rank))
    return impossible


def axis_agreement(design: list, groups: list) -> dict:
    """Per axis, the share of candidates that have the same value as the
    central candidate of their cluster: which axes the clusters formed on."""
    agreement = {}
    for position, axis in enumerate(AXES):
        same = sum(design[m][position] == design[group[0]][position] for group in groups for m in group[1:])
        others = sum(len(group) - 1 for group in groups)
        agreement[axis] = same / others if others else 1.0
    return agreement


BIO_WORDS_LEAST = 40
BIO_WORDS_MOST = 340  # used when the embedder cannot count tokens


def bio_fits(embedder, bio: str) -> bool:
    if hasattr(embedder, "fits"):
        return embedder.fits(bio)
    return len(bio.split()) <= BIO_WORDS_MOST


def usable_bios(answer, wanted: set, embedder) -> dict:
    """number -> {title, bio} for the well-formed bios of one answer."""
    usable = {}
    entries = (answer or {}).get("experts")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        number = entry.get("number")
        if isinstance(number, bool) or not isinstance(number, int):
            continue
        bio = " ".join(str(entry.get("bio") or "").split())
        if number in wanted and number not in usable and len(bio.split()) >= BIO_WORDS_LEAST \
                and bio_fits(embedder, bio):
            usable[number] = {"title": " ".join(str(entry.get("title") or "").split()), "bio": bio}
    return usable


def axes_usable(answer, count: int) -> bool:
    """Whether an axes answer can carry `count` experts. Checked before the
    answer is cached: a cached answer is replayed without a second look."""
    try:
        axes = clean_axes(answer)
    except (RuntimeError, AttributeError, TypeError):
        return False
    return math.prod(len(axes[axis]) for axis in AXES) >= count


def names_usable(answer, count: int, reserved=()) -> bool:
    """Whether a names answer holds `count` distinct full names besides the reserved ones."""
    names = set()
    try:
        for entry in answer.get("origins") or []:
            if not isinstance(entry, dict):
                continue
            family = {str(n).strip() for n in entry.get("family") or [] if n is not None} - {""}
            for key in ("female_given", "male_given"):
                given = {str(n).strip() for n in entry.get(key) or [] if n is not None} - {""}
                if str(entry.get("origin") or "").strip():
                    names.update("%s %s" % (g, f) for g in given for f in family)
    except (AttributeError, TypeError):
        return False
    return len(names - set(reserved)) >= count


def read_bios(path: str) -> dict:
    """The bios kept from earlier runs, by the key of the expert they were written for."""
    try:
        with open(path, encoding="utf-8") as handle:
            kept = json.load(handle)
        return {key: bio for key, bio in kept.items()
                if isinstance(bio, dict) and isinstance(bio.get("bio"), str) and isinstance(bio.get("title"), str)}
    except (OSError, ValueError, AttributeError):
        return {}


def generate_panel(topic: str, count: int, snapshot, backend, embedder, model: str, cache_directory: str,
                   parallel: int = 8, seed: int = 1, dimensions: int = 0,
                   name_origins: tuple = NAME_ORIGINS) -> dict:
    brief = snapshot.brief(max_entries=80, readme_lines=40) if snapshot.files else "(The project has no files yet.)"
    pinned = list(PINNED)
    if count <= len(pinned):
        raise RuntimeError("Ask for at least %d experts: %d of them are on every panel." % (
            len(pinned) + 1, len(pinned)))
    total, count = count, count - len(pinned)  # `count` experts come from clustering
    rng = Rng(seed)
    caller = Caller(backend, cache_directory, parallel)
    warnings = []
    is_robot = [index % ROBOT_EVERY == ROBOT_EVERY - 1 for index in range(count)]
    reserved = [expert["name"] for expert in pinned]
    # An answer is cached only if the steps below can use it; otherwise the
    # "run again" errors would come back from the cache on every run.
    answer, names_answer = caller.map(
        [axes_request(topic, brief, count, model), names_request(name_origins, count, model)],
        "designing the axes and names",
        validate=lambda request, data: names_usable(data, count - sum(is_robot), reserved)
        if request.kind == "names" else axes_usable(data, count))
    if answer is None or names_answer is None:
        raise RuntimeError("Could not design the axes or names: %s" % caller.failures[-1][1])
    human_names = iter(assign_names(names_answer, name_origins, count - sum(is_robot), rng.fork("names"),
                                    reserved=reserved))
    width = len(str(total))
    names, humans = [], 0
    for index, robot in enumerate(is_robot):
        if robot:
            names.append(("R-%0*d" % (width, index + 1 + len(pinned)), "robot", "robot", False))
        else:
            names.append(next(human_names) + (humans % PRODIGY_EVERY == 0,))
            humans += 1
    axes = clean_axes(answer)
    hobby_domain = str(answer.get("hobby_domain", ""))
    if hobby_domain:
        log("Hobby domain: %s." % hobby_domain)
    sizes = tuple(len(axes[axis]) for axis in AXES)
    combinations = math.prod(sizes)
    candidate_count = min(OVERSAMPLE * count, combinations)
    if candidate_count < count:
        raise RuntimeError("The axes give only %d combinations for %d experts; run again." % (combinations, count))
    log("Axes: %s = %d combinations; %d candidates for %d experts." % (
        " x ".join("%d %s" % (size, axis) for size, axis in zip(sizes, AXES)), combinations,
        candidate_count, count))
    design = balanced_design(sizes, candidate_count, rng.fork("design"))
    candidates = [tuple(axes[axis][index] for axis, index in zip(AXES, point)) for point in design]

    vectors = embedder.embed([candidate_text(values) for values in candidates], "candidates")
    dimensions = dimensions or default_dimensions(count)
    clustered = cluster_candidates(vectors, count, dimensions, rng.fork("clusters"))
    space, groups = clustered["space"], clustered["groups"]
    if not clustered["clustering"]["converged"]:
        warnings.append("the clustering did not settle within %d iterations; the groups are usable "
                        "but not final" % clustered["clustering"]["iterations"])
    names_of_backgrounds = [value["name"].lower() for value in axes["backgrounds"]]
    required = [names_of_backgrounds.index(r["name"].lower()) for r in REQUIRED_BACKGROUNDS]
    lacking = promote_required(design, groups, AXES.index("backgrounds"), required, clustered["closeness"])
    if lacking:
        warnings.append("no expert has the required background %s: the panel is too small" % ", ".join(
            axes["backgrounds"][index]["name"] for index in lacking))
        log("  " + warnings[-1])
    if hasattr(embedder, "release"):
        embedder.release()  # not needed while the bios are written
    group_sizes = sorted(len(group) for group in groups)
    agreement = axis_agreement(design, groups)
    log("Reduced %d dimensions to %d (%.0f%% of the variance kept); %d clusters of %d to %d candidates, "
        "median %d." % (vectors.shape[1], space.dimensions, 100 * space.retained, count,
                        group_sizes[0], group_sizes[-1], group_sizes[len(groups) // 2]))
    chance = {axis: 1.0 / len(axes[axis]) for axis in AXES}  # the design uses values evenly
    log("Candidates sharing their cluster centre's value (and what chance would give): %s." % ", ".join(
        "%s %.0f%% (%.0f%%)" % (axis, 100 * agreement[axis], 100 * chance[axis]) for axis in AXES))

    assigned = [(number, None, expert["description"], (expert["name"], expert["gender"], expert["name_origin"], False))
                for number, expert in enumerate(pinned, 1)]
    assigned += [(number, candidates[group[0]], [candidates[m] for m in group[1:1 + ALSO_COVERS]],
                  names[number - 1 - len(pinned)]) for number, group in enumerate(groups, len(pinned) + 1)]
    # Every usable bio is kept on its own, under a key of the topic, the
    # model and the expert it was written for, so a rerun asks only for the
    # bios that are still missing, whatever batches they came in.
    bios_path = os.path.join(cache_directory, "bios.json")
    kept = read_bios(bios_path)

    def bio_key(row) -> str:
        return hashlib.sha256(json.dumps([topic, model, brief, row], sort_keys=True, default=str).encode()).hexdigest()

    keys = {row[0]: bio_key(row) for row in assigned}
    experts = {number: kept[key] for number, key in keys.items() if key in kept}
    todo = [row for row in assigned if row[0] not in experts]
    for attempt in range(3):
        if not todo:
            break
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        label = "writing bios" if attempt == 0 else "rewriting %d missing bios" % len(todo)
        answers = caller.map(
            [bios_request(topic, brief, batch, model) for batch in batches], label,
            validate=lambda request, data: len(usable_bios(
                data, set(request.meta["numbers"]), embedder)) == len(request.meta["numbers"]))
        for batch, result in zip(batches, answers):
            for number, bio in usable_bios(result, {row[0] for row in batch}, embedder).items():
                experts.setdefault(number, bio)
        kept.update((keys[number], bio) for number, bio in experts.items())
        try:
            write_atomically(bios_path, json.dumps(kept, sort_keys=True))
        except OSError as error:
            log("  cannot keep the bios in %s: %s" % (bios_path, error))
        todo = [row for row in assigned if row[0] not in experts]
    if todo:
        raise RuntimeError("%d of %d bios could not be written (first missing: expert %d). The bios that "
                           "were written are kept; run again to ask for the rest. Last error: %s" % (
                               len(todo), total, todo[0][0],
                               caller.failures[-1][1] if caller.failures else "malformed or over-long answers"))

    panel = []
    for number, values, _, (name, gender, origin, prodigy) in assigned:
        entry = {"number": number, "name": name, "gender": gender, "name_origin": origin,
                 "young_prodigy": prodigy}
        if values is None:
            entry.update(pinned=True, candidates=0, **experts[number])
        else:
            entry.update({axis: value["name"] for axis, value in zip(AXES, values)})
            if gender == "robot":
                entry["hobbies"] = "no hobby"
            entry.update(candidates=len(groups[number - 1 - len(pinned)]), **experts[number])
        panel.append(entry)

    # Back from text to the space: does each bio land in the cluster it was written for?
    # Re-centre bios by their own mean before projecting onto the candidate
    # principal components, removing the constant format shift between
    # structured candidate texts and narrative prose bios.
    bio_vectors = embedder.embed([expert["bio"] for expert in panel], "bios")
    clustered_vectors = bio_vectors[len(pinned):]
    projected_bios = (space.project_centred(clustered_vectors)
                      if hasattr(space, "project_centred") else space.project(clustered_vectors))
    landed, _ = nearest(projected_bios, clustered["centres"])
    home = landed == np.arange(count)
    for expert, cluster in zip(panel[len(pinned):], landed):
        expert["lands_in"] = int(cluster) + 1 + len(pinned)
    human = np.array([expert["gender"] != "robot" for expert in panel[len(pinned):]])
    round_trip = float(np.mean(home))
    round_trip_people = float(np.mean(home[human])) if human.any() else round_trip
    if round_trip_people < 0.4:
        warnings.append("only %.0f%% of the human bios land back in their own cluster: the bios follow the "
                        "clusters loosely" % (100 * round_trip_people))
    nearest_stats = nearest_neighbours(clustered_vectors)
    if len(clustered_vectors) >= 2 and nearest_stats["largest"] >= 0.85:
        warnings.append("some bios are nearly identical (largest centred cosine %.2f): the panel has "
                        "redundant viewpoints" % nearest_stats["largest"])
    return {"topic": topic, "axes": axes, "experts": panel, "cost": caller.usage_total,
            "dimensions": space.dimensions, "variance_kept": space.retained,
            "candidates": candidate_count, "axis_agreement": agreement, "axis_agreement_chance": chance,
            "hobby_domain": hobby_domain, "round_trip": round_trip,
            # Robots are written without a hobby, which moves them in the space.
            "round_trip_people": round_trip_people if human.any() else 0.0,
            "nearest": nearest_stats, "warnings": warnings,
            "clustering": clustered["clustering"]}


def nearest_neighbours(vectors: np.ndarray, chunk: int = 2048) -> dict:
    """Cosine between each bio and the bio most like it, in the full
    embedding space after removing the mean all bios share (BGE vectors of
    any two English texts are close before that): how redundant the panel is."""
    if len(vectors) < 2:
        return {"median": 0.0, "largest": 0.0}
    centred = np.asarray(vectors, dtype=np.float64)
    centred = centred - centred.mean(axis=0)
    centred = centred / np.maximum(np.linalg.norm(centred, axis=1, keepdims=True), 1e-12)
    nearest = np.empty(len(centred), dtype=np.float64)
    for start in range(0, len(centred), chunk):
        similarity = centred[start:start + chunk] @ centred.T
        similarity[np.arange(similarity.shape[0]), np.arange(start, start + similarity.shape[0])] = -np.inf
        nearest[start:start + chunk] = similarity.max(axis=1)
    return {"median": float(np.median(nearest)), "largest": float(nearest.max())}


def render_panel(result: dict) -> str:
    out = ["# %d experts for reviewing: %s" % (len(result["experts"]), result["topic"]), "",
           "## Shared method", "", SHARED_METHOD, "", "## Experts", ""]
    for expert in result["experts"]:
        out.append("%d. **%s, %s** [%s | %s]" % (
            expert["number"], expert["name"], expert["title"],
            expert["gender"] + (", young prodigy" if expert.get("young_prodigy") else ""),
            "on every panel" if expert.get("pinned") else " | ".join(expert[axis] for axis in AXES)))
        out.append("   %s" % expert["bio"])
        out.append("")
    return "\n".join(out)


def write_panel(result: dict, markdown_path: str, data_path: str) -> None:
    write_atomically(markdown_path, render_panel(result))
    write_atomically(data_path, json.dumps(result, indent=1, ensure_ascii=False))
