"""Online merging of findings into clusters: one cluster per underlying problem.

Two findings are compared by where they point (file and line overlap) and
by what they say (cosine of word and word-pair counts). Place alone never
joins two findings: an automatic join needs matching text as well, and
what lies between clearly the same and clearly different is queued as a
pair for a model to decide.
"""

import math
import re
from dataclasses import dataclass, field

# Thresholds on the text cosine, by how close the places are. They are set
# by hand, with bench/results/merge_calibration.txt as the guide: 236 pairs
# of findings from one real review, labelled by the adjudicating model. In
# that sample every pair at 0.30 or more was one problem, and none below
# 0.15 was, whatever the place. Where the constants differ from the file:
#   join, overlap 0.30:   as measured.
#   join, near 0.40 and same_file 0.40: one bin more cautious than the 0.30
#       measured, because few sampled pairs back it (2 for near, 14 for
#       same_file).
#   join, no_file 0.60 and ask, no_file 0.15: no labelled pair at all;
#       chosen cautiously, not measured.
#   ask, overlap 0.10, near 0.15, same_file 0.20: at or below the lowest bin
#       in which any sampled pair was one problem (0.15 to 0.20 for overlap;
#       for same_file 0.20 to 0.30, where one sample of 12 pairs held 3 such
#       pairs and a second sample none), since asking costs one call and a
#       missed duplicate costs a second to-do item.
# One project and one model: fit again (bench/calibrate_merge.py) for others.
JOIN_TEXT = {"overlap": 0.30, "near": 0.40, "same_file": 0.40, "no_file": 0.60}  # join without asking
ASK_TEXT = {"overlap": 0.10, "near": 0.15, "same_file": 0.20, "no_file": 0.15}  # below: not worth asking
OVERLAP_LINES = 3
NEAR_LINES = 15
COMPARED_MEMBERS = 8
ASK_CANDIDATES = 3  # ambiguous older clusters checked per new finding

_WORD = re.compile(r"[a-z_][a-z0-9_]*")
_STOP = frozenset("""a an the of to in on for and or is are was be been it its this that with as by at
from not no can may will would should could if then than when which who what into out over under
does do did has have had but so such there their they them these those any all some more most""".split())


def text_vector(text: str) -> dict:
    words = [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]
    counts = {}
    for word in words:
        counts[word] = counts.get(word, 0) + 1
    for a, b in zip(words, words[1:]):
        counts[a + " " + b] = counts.get(a + " " + b, 0) + 1
    weights = {k: 1.0 + math.log(v) for k, v in counts.items()}
    norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
    return {k: w / norm for k, w in weights.items()}


IDF_MIN_DOCS = 10  # wait for enough findings before IDF weighting activates


def cosine(a: dict, b: dict, doc_freq: dict = None, total_docs: int = 0) -> float:
    if doc_freq is None or total_docs < IDF_MIN_DOCS:
        if len(a) > len(b):
            a, b = b, a
        return sum(w * b.get(k, 0.0) for k, w in a.items())
    # Smooth IDF downweights project-wide boilerplate words while keeping unit scale.
    scale = total_docs + 1.0
    if len(a) > len(b):
        a, b = b, a
    dot = 0.0
    for k, wa in a.items():
        wb = b.get(k)
        if wb is not None:
            idf = math.log(scale / (doc_freq.get(k, 0) + 1.0)) + 1.0
            dot += (wa * idf) * (wb * idf)
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum((wa * (math.log(scale / (doc_freq.get(k, 0) + 1.0)) + 1.0)) ** 2
                           for k, wa in a.items()))
    norm_b = math.sqrt(sum((wb * (math.log(scale / (doc_freq.get(k, 0) + 1.0)) + 1.0)) ** 2
                           for k, wb in b.items()))
    return dot / (norm_a * norm_b) if norm_a > 0.0 and norm_b > 0.0 else 0.0


def place_relation(a: dict, b: dict) -> str:
    """"overlap", "near", "same_file", "no_file" (both project-wide) or ""."""
    if not a["file"] and not b["file"]:
        return "no_file"
    if a["file"] != b["file"]:
        return ""
    if not a["line_start"] or not b["line_start"]:
        return "same_file"
    gap = max(a["line_start"], b["line_start"]) - min(a["line_end"], b["line_end"])
    if gap <= OVERLAP_LINES:
        return "overlap"
    return "near" if gap <= NEAR_LINES else "same_file"


def compare(a: dict, b: dict, doc_freq: dict = None, total_docs: int = 0) -> tuple:
    """Returns (decision, text cosine): decision 2 join, 1 ask, 0 unrelated."""
    relation = place_relation(a, b)
    if not relation:
        return 0, 0.0
    text = cosine(a["vector"], b["vector"], doc_freq, total_docs)
    if text >= JOIN_TEXT[relation]:
        return 2, text
    return (1 if text >= ASK_TEXT[relation] else 0), text


@dataclass
class Cluster:
    id: int
    round: int
    founder: str  # id of the expert point that reported it first
    members: list = field(default_factory=list)  # finding indices
    verdict: str = ""  # "" (not verified), confirmed, refuted, uncertain
    verified: dict = field(default_factory=dict)
    verified_member: int = -1  # the finding the verdict is about
    verify_attempts: int = 0


class FindingBook:
    def __init__(self):
        self.findings = []
        self.clusters = {}
        self.by_file = {}  # file -> cluster ids
        self.pending = []  # (newer cluster id, older cluster id)
        self.folded = {}  # cluster id -> the cluster it was merged into
        self.doc_freq = {}  # term -> number of findings containing it
        self._next = 0

    def resolve(self, cluster_id: int) -> int:
        root = cluster_id
        while root in self.folded:
            root = self.folded[root]
        while cluster_id in self.folded:
            nxt = self.folded[cluster_id]
            self.folded[cluster_id] = root
            cluster_id = nxt
        return root

    def add(self, finding: dict, round_index: int) -> tuple:
        """Returns (cluster id, whether a new cluster was created)."""
        finding["vector"] = text_vector(finding["title"] + " " + finding["claim"])
        index = finding["index"] = len(self.findings)
        finding["round"] = round_index
        self.findings.append(finding)
        for term in finding["vector"]:
            self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
        total_docs = len(self.findings)
        scored = []
        for cluster_id in self.by_file.get(finding["file"], ()):
            cluster = self.clusters[cluster_id]
            sample = cluster.members[:COMPARED_MEMBERS]
            if cluster.verified_member >= 0 and cluster.verified_member not in sample:
                sample = sample + [cluster.verified_member]
            decision, text = max(
                compare(finding, self.findings[m], self.doc_freq, total_docs) for m in sample)
            if decision and cluster.verdict == "refuted":
                decision = 1  # never join a refuted claim unseen: it may be a different, true one
            if decision:
                scored.append((decision, text, -cluster_id))
        scored.sort(reverse=True)
        if scored and scored[0][0] == 2:
            best = self.clusters[-scored[0][2]]
            best.members.append(index)
            return best.id, False
        cluster = Cluster(self._next, round_index, finding["expert"], [index])
        self._next += 1
        self.clusters[cluster.id] = cluster
        self.by_file.setdefault(finding["file"], []).append(cluster.id)
        for _, _, negative_id in scored[:ASK_CANDIDATES]:
            self.pending.append((cluster.id, -negative_id))
        return cluster.id, True

    def take_pending(self) -> list:
        """Pairs (newer cluster, older cluster) still to be decided."""
        pairs, self.pending = self.pending, []
        out, seen = [], set()
        for a, b in pairs:
            a, b = self.resolve(a), self.resolve(b)
            if a == b or a not in self.clusters or b not in self.clusters:
                continue
            pair = (max(a, b), min(a, b))
            if pair not in seen:
                seen.add(pair)
                out.append(pair)
        return out

    def merge(self, first: int, second: int) -> None:
        """Fold the newer of two clusters into the older, following earlier
        merges, so the order in which verdicts arrive does not matter."""
        first, second = self.resolve(first), self.resolve(second)
        if first == second:
            return
        old, new = self.clusters[min(first, second)], self.clusters.pop(max(first, second))
        self.folded[new.id] = old.id
        old.members.extend(new.members)
        if not old.verdict and new.verdict:
            old.verdict, old.verified, old.verified_member = new.verdict, new.verified, new.verified_member
        for ids in self.by_file.values():
            if new.id in ids:
                ids.remove(new.id)
                if old.id not in ids:
                    ids.append(old.id)

    def representative(self, cluster: Cluster) -> dict:
        """The finding shown for a cluster: the verified one if there is one,
        otherwise the most confident and severe."""
        if cluster.verified_member >= 0:
            return self.findings[cluster.verified_member]
        return max((self.findings[m] for m in cluster.members),
                   key=lambda f: (f["confidence"] * f["severity"], -f["index"]))

    def supporters(self, cluster: Cluster) -> list:
        return sorted({self.findings[m]["expert"] for m in cluster.members})
