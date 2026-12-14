"""A simulated panel over a synthetic project with known hidden defects.

It answers the same four request kinds as a real backend, from a ground
truth, with noise: experts miss defects, paraphrase them, misplace lines and
invent false ones; the adjudicator and the verifier make mistakes too. This
makes the selection, merging and stopping logic measurable for free.

Three worlds, because a benchmark whose world matches the selection model's
assumptions proves little:

- "separable": a defect is visible to one concern (weakly to a second) and
  to a few stances, and defects concentrate in a few concerns and scopes.
  This is what the yield model assumes.
- "pairwise": a defect is visible only to particular concern-stance pairs,
  and no concern or stance is richer than another. The yield model's
  per-value estimates carry little here.
- "uniform": every expert sees every defect of its scope equally well, and
  scopes are equally rich. Adapting cannot help; it must not hurt.
"""

import threading

from ..experts import Expert
from ..requests import REVIEW_SYSTEM
from ..snapshot import WHOLE_PROJECT, Snapshot
from .base import Response

CANARY_REFUTE_RATE = 0.85  # how often the simulated verifier refutes a claim that is false by construction
WORLDS = ("separable", "pairwise", "uniform")
FILLER = ["handling", "missing", "value", "wrong", "check", "path", "state", "case", "input", "result"]
TOPIC_WORDS = 6  # words shared by all findings of one concern
OWN_WORDS = 5  # words only one defect has


def synthetic_snapshot(rng, file_count: int = 24, lines_per_file: int = 300) -> Snapshot:
    files = {}
    for index in range(file_count):
        files["part%02d/module%02d.txt" % (index // 4, index)] = [
            "line %d of module %d" % (n, index) for n in range(1, lines_per_file + 1)]
    return Snapshot.from_files(files, scope_chars=lines_per_file * 22 * 2)


def synthetic_experts(concerns: int = 20, stances: int = 12) -> list:
    """Experts on axes of the simulation's own, unrelated to any taxonomy file."""
    return [Expert("c%02d.s%02d" % (c, s), (("concern", "c%02d" % c), ("stance", "s%02d" % s)),
                   "Simulated concern c%02d, stance s%02d." % (c, s), REVIEW_SYSTEM)
            for c in range(concerns) for s in range(stances)]


class SimulatedPanel:
    def __init__(self, snapshot, experts: list, rng, defect_count: int = 150,
                 false_finding_rate: float = 0.2, judge_error: float = 0.1, world: str = "separable"):
        if world not in WORLDS:
            raise ValueError("world must be one of %s" % ", ".join(WORLDS))
        self.rng = rng
        self.lock = threading.Lock()
        self.false_finding_rate = false_finding_rate
        self.judge_error = judge_error
        self.snapshot = snapshot
        self.world = world
        concerns = sorted({dict(e.values)["concern"] for e in experts})
        stances = sorted({dict(e.values)["stance"] for e in experts})
        file_scopes = [s for s in snapshot.scopes if s.id != WHOLE_PROJECT]
        scope_order, concern_order = list(file_scopes), list(concerns)
        rng.shuffle(scope_order)
        rng.shuffle(concern_order)
        self.topic = {c: ["topic%sw%d" % (c, j) for j in range(TOPIC_WORDS)] for c in concerns}
        self.defects = []
        self.truth = {}  # finding title -> defect index or None
        for index in range(defect_count):
            project_wide = rng.uniform() < 0.1
            # In the separable world density over scopes and concerns follows
            # 1/rank: a few places and topics hold most of the problems.
            concentrated = world == "separable"
            scope = None if project_wide else (
                self._zipf(scope_order) if concentrated else rng.choice(scope_order))
            part = rng.choice(scope.parts) if scope else None
            concern = self._zipf(concern_order) if concentrated else rng.choice(concerns)
            self.defects.append({
                "scope": scope.id if scope else WHOLE_PROJECT,
                "file": part.path if part else "",
                "line": part.line_start + rng.below(part.line_end - part.line_start + 1) if part else 0,
                "concern": concern,
                "second_concern": rng.choice(concerns),
                "stances": set(rng.sample(stances, 3)),
                "pairs": {(rng.choice(concerns), rng.choice(stances)) for _ in range(4)},
                "detectability": 0.05 + 0.85 * rng.uniform() ** 2,  # most defects are hard
                "severity": 1 + rng.below(5),
                "words": ["kw%dx%d" % (index, j) for j in range(OWN_WORDS)],
            })

    def _zipf(self, ordered: list):
        weights = [1.0 / (rank + 1) for rank in range(len(ordered))]
        target = self.rng.uniform() * sum(weights)
        for item, weight in zip(ordered, weights):
            target -= weight
            if target <= 0:
                return item
        return ordered[-1]

    def describe(self) -> dict:
        return {"backend": "simulated", "world": self.world, "defects": len(self.defects)}

    def call(self, request) -> Response:
        with self.lock:  # one random stream, so calls must not interleave
            return Response(getattr(self, "_" + request.kind)(request.meta))

    def _finding(self, defect, defect_index, concern: str, serial: str) -> dict:
        """A finding's words: some of the defect's own, some shared by every
        finding of the concern, some filler. Two findings of one defect share
        only part of their own words, and two defects of one concern share
        topic words, so word overlap alone does not settle who is who."""
        rng = self.rng
        topic = rng.sample(self.topic[concern], 3)
        if defect:
            title = " ".join(rng.sample(defect["words"], 3) + topic + rng.sample(FILLER, 2))
        else:
            title = " ".join(["fp%sn%d" % (serial, rng.below(1 << 30))] + topic + rng.sample(FILLER, 3))
        self.truth[title] = defect_index
        if defect and defect["file"]:
            file, line = defect["file"], max(1, defect["line"] + rng.below(5) - 2)
        elif defect:
            file, line = "", 0
        else:
            file = rng.choice(list(self.snapshot.files))
            line = 1 + rng.below(len(self.snapshot.files[file]))
        severity = min(5, max(1, defect["severity"] + rng.below(3) - 1)) if defect else 1 + rng.below(4)
        return {
            "title": title, "kind": "defect", "file": file, "line_start": line,
            "line_end": line + rng.below(3) if line else 0,
            "claim": title, "evidence": "simulated", "consequence": "simulated",
            "suggested_action": "fix", "acceptance_check": "test",
            "severity": severity, "confidence": 0.5 + 0.45 * rng.uniform(),
            "effort": rng.choice(["small", "medium", "large"]),
        }

    def _visibility(self, defect: dict, concern: str, stance: str) -> float:
        if self.world == "uniform":
            return 0.25
        if self.world == "pairwise":
            return 1.0 if (concern, stance) in defect["pairs"] else 0.03
        factor = 1.0 if concern == defect["concern"] else 0.4 if concern == defect["second_concern"] else 0.02
        return factor * (1.0 if stance in defect["stances"] else 0.3)

    def _review(self, meta: dict) -> dict:
        rng, hits = self.rng, []
        concern, stance = meta["values"]["concern"], meta["values"]["stance"]
        for index, defect in enumerate(self.defects):
            if defect["scope"] == meta["scope"]:
                chance = defect["detectability"]
            elif meta["scope"] == WHOLE_PROJECT:
                chance = 0.15 * defect["detectability"]
            else:
                continue
            if rng.uniform() < chance * self._visibility(defect, concern, stance):
                hits.append((defect["severity"], index))
        hits.sort(reverse=True)
        findings = [self._finding(self.defects[i], i, concern, meta["expert"]) for _, i in hits[:4]]
        if rng.uniform() < self.false_finding_rate:
            findings.append(self._finding(None, None, concern, meta["expert"]))
        return {"findings": findings[:4]}

    def _adjudicate(self, meta: dict) -> dict:
        same = []
        for a, b in meta["pairs"]:
            truth = self.truth.get(a) is not None and self.truth.get(a) == self.truth.get(b)
            same.append(truth != (self.rng.uniform() < self.judge_error))
        return {"same": same}

    def _verify(self, meta: dict) -> dict:
        defect_index = self.truth.get(meta["title"])  # canaries and false findings: None
        roll = self.rng.uniform()
        if defect_index is None:
            verdict = "refuted" if roll < CANARY_REFUTE_RATE else "uncertain"
            return {"verdict": verdict, "reason": "simulated", "quote": "", "severity": 1,
                    "line_start": 0, "line_end": 0}
        defect = self.defects[defect_index]
        verdict = "confirmed" if roll < 0.9 else "uncertain"
        file = defect["file"] or next(iter(self.snapshot.files))
        return {"verdict": verdict, "reason": "simulated",
                "quote": self.snapshot.files[file][max(defect["line"], 1) - 1],
                "severity": defect["severity"], "line_start": defect["line"], "line_end": defect["line"]}

    def _plan(self, meta: dict) -> dict:
        return {"blocked_by": [], "duplicates": []}
