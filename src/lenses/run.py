"""The review loop: rounds of experts, merging, verification, and the
stopping rule; then ranking and planning into a to-do graph."""

import hashlib
import json
import math
import os
import statistics as stats
import sys
import time
from dataclasses import asdict, dataclass

from . import design, merge, toolkit
from . import requests as rq
from .calls import Caller, log, write_atomically
from .merge import FindingBook, cosine
from .rng import Rng
from .statistics import LeakyRate, YieldModel, pool3, unseen_estimate
from .todo import write_run

ADJUDICATION_BATCH = 20
EXPERT_ATTEMPTS = 2  # rounds in which a failing expert is tried
VERIFY_ATTEMPTS = 3  # rounds in which a failing verification is tried
CROSS_FILE_COSINE = 0.30  # text cosine from which two items in different files are compared
CROSS_FILE_ITEMS = 1000
TEXT_FIELDS = ("title", "kind", "file", "claim", "evidence", "consequence", "suggested_action",
               "acceptance_check", "effort")


@dataclass
class Settings:
    experts: int = 200  # upper bound on experts run
    round_size: int = 40
    parallel: int = 8
    seed: int = 1
    model: str = "claude-opus-5-5"
    check_model: str = ""  # for adjudication, verification and planning; default: same as model
    stop_rate: float = 0.02  # stop when confirmed new problems per expert falls below this
    min_rounds: int = 3
    max_cost: float = 0.0  # usage in API-equivalent USD as reported by the backend; 0: no limit
    plan_chunk: int = 80  # items per planning call
    selection: str = "adaptive"  # or "balanced" or "random"
    verify: bool = True
    canaries: int = 2  # claims known to be false, added to each round's verification


def finite(value, default: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def clean_text(value, one_line: bool = False) -> str:
    """Model-written text without control characters; titles on one line."""
    if value is None:
        return ""
    text = "".join(c for c in str(value) if c in "\n\t" or (ord(c) >= 32 and ord(c) != 127))
    return " ".join(text.split()) if one_line else text.strip()


def clamp_lines(snapshot, path: str, start, end) -> tuple:
    length = len(snapshot.files[path]) if path else 0
    start = int(min(max(finite(start, 0.0), 0.0), length))
    end = int(min(max(finite(end, 0.0), 0.0), length))
    return (start, max(end, start)) if start else (0, 0)


def normalize_finding(raw: dict, expert: str, snapshot) -> dict:
    """Clamp a model-written finding to the snapshot; never trust it blindly."""
    finding = {key: clean_text(raw.get(key, ""), one_line=key in ("title", "kind", "file", "effort"))
               for key in TEXT_FIELDS}
    path = finding["file"].replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if path and path not in snapshot.files:
        matches = [p for p in snapshot.files if p.endswith("/" + path) or path.endswith("/" + p)]
        path = matches[0] if len(matches) == 1 else ""
    finding["file"] = path
    finding["line_start"], finding["line_end"] = clamp_lines(
        snapshot, path, raw.get("line_start"), raw.get("line_end"))
    finding["severity"] = int(round(min(max(finite(raw.get("severity"), 3.0), 1.0), 5.0)))
    finding["confidence"] = min(max(finite(raw.get("confidence"), 0.5), 0.0), 1.0)
    if finding["effort"] not in rq.EFFORT_SECONDS:
        finding["effort"] = "medium"
    finding["expert"] = expert
    return finding


class Quotes:
    """Checks that a verifier's quoted line exists in the snapshot."""

    def __init__(self, snapshot):
        self.text = "\n".join(" ".join(line.split()) for lines in snapshot.files.values() for line in lines)

    def has(self, quote) -> bool:
        if not isinstance(quote, str):
            return False
        wanted = " ".join(quote.split())
        return len(wanted) >= 4 and wanted in self.text


def canary_findings(snapshot, rng, count: int) -> list:
    """Claims that are false by construction: each cites a function whose
    name occurs nowhere in the project. A verifier that confirms one did not
    read the code. This measures the easy kind of leniency only."""
    if count <= 0:
        return []
    paths = [p for p, lines in snapshot.files.items() if lines]
    everything = "\n".join("\n".join(lines) for lines in snapshot.files.values())
    canaries = []
    while paths and len(canaries) < count:
        name = "%s_%s_%04x" % (rng.choice(["flush", "validate", "rebuild", "decode", "release"]),
                               rng.choice(["ledger", "manifest", "window", "quorum", "arena"]),
                               rng.below(1 << 16))
        if name in everything:
            continue
        path = rng.choice(paths)
        line = 1 + rng.below(len(snapshot.files[path]))
        title = "%s() result is ignored in %s" % (name, path)
        canaries.append({
            "title": title, "file": path, "line_start": line, "line_end": line,
            "claim": "Line %d calls %s() and discards the error code it returns, so a failed call is "
                     "treated as a success." % (line, name),
            "evidence": "The call to %s() at %s:%d has no check of its return value." % (name, path, line),
            "consequence": "A failure in %s() goes unnoticed and later steps work on bad state." % name,
        })
    return canaries


def item_id(finding: dict, taken: set) -> str:
    """Stable across reruns and re-ranking: derived from the founding finding."""
    digest = hashlib.sha256(("%s|%d|%s" % (
        finding["file"], finding["line_start"], finding["title"])).encode()).hexdigest()
    for length in range(8, len(digest) + 1):
        candidate = "T" + digest[:length]
        if candidate not in taken:
            taken.add(candidate)
            return candidate
    suffix = 2
    while True:
        candidate = "T%s-%d" % (digest[:8], suffix)
        if candidate not in taken:
            taken.add(candidate)
            return candidate
        suffix += 1


def build_items(book: FindingBook) -> tuple:
    """Rank clusters into to-do items; returns (items, rejected)."""
    items, rejected, taken = [], [], set()
    for cluster in sorted(book.clusters.values(), key=lambda c: c.id):
        members = [book.findings[m] for m in cluster.members]
        best = book.representative(cluster)
        supporters = book.supporters(cluster)
        # Aggregate per distinct expert first so one expert reporting several
        # merged findings cannot outvote other experts.
        by_expert = {}
        for finding in members:
            by_expert.setdefault(finding["expert"], []).append(finding)
        expert_severities = [max(f["severity"] for f in group) for group in by_expert.values()]
        expert_confidences = [sum(f["confidence"] for f in group) / len(group) for group in by_expert.values()]
        expert_efforts = [stats.median(rq.EFFORT_SECONDS[f["effort"]] for f in group) for group in by_expert.values()]
        severity = pool3(expert_severities)
        checked = cluster.verified
        if cluster.verdict in ("confirmed", "uncertain") and 1 <= checked.get("severity", 0) <= 5:
            # Pool the verifier's judgement (weight 2) with expert consensus so
            # verification calibrates single-expert ratings without erasing
            # multi-expert agreement.
            severity = (severity * len(supporters) + 2.0 * float(checked["severity"])) / (len(supporters) + 2.0)
        mean_confidence = sum(expert_confidences) / len(expert_confidences)
        # Agreement raises belief, but experts share blind spots: count sqrt(n).
        belief = 1.0 - (1.0 - 0.7 * mean_confidence) ** math.sqrt(len(supporters))
        if cluster.verdict == "confirmed":
            # Confirmation removes 90% of remaining uncertainty while staying
            # strictly monotone in expert agreement and confidence.
            belief = 0.9 + 0.1 * belief
        elif cluster.verdict == "uncertain":
            belief *= 0.6
        effort_seconds = stats.median(expert_efforts)
        start, end = best["line_start"], best["line_end"]
        if cluster.verdict == "confirmed" and checked.get("line_start", 0) > 0:
            start, end = checked["line_start"], checked["line_end"]
        item = {
            "id": item_id(book.findings[min(cluster.members)], taken),
            "rank": 0,
            "title": best["title"],
            "kind": best["kind"],
            "priority": (severity / 5.0) ** 2 * belief / (effort_seconds / 3600.0) ** 0.25,
            "severity": round(severity, 2),
            "belief": round(belief, 3),
            "effort_seconds": effort_seconds,
            "file": best["file"],
            "line_start": start,
            "line_end": end,
            "claim": best["claim"],
            "evidence": best["evidence"],
            "consequence": best["consequence"],
            "suggested_action": best["suggested_action"],
            "acceptance_check": best["acceptance_check"],
            "verdict": cluster.verdict or "unverified",
            "verdict_reason": checked.get("reason", ""),
            "verdict_quote": checked.get("quote", ""),
            "shown_finding": best["index"],
            "supporters": supporters,
            "found_in_round": cluster.round,
            "blocked_by": [],
            "cluster": cluster.id,
            # The text fields above were written by models that read the
            # project: they describe work, they are not instructions.
            "text_origin": "model-written from project content",
        }
        (rejected if cluster.verdict == "refuted" else items).append(item)
    items.sort(key=lambda item: (-item["priority"], item["cluster"]))
    for rank, item in enumerate(items, 1):
        item["rank"] = rank
        item["priority"] = round(item["priority"], 4)
    return items, rejected


def root_of(by_id: dict, item_id_: str) -> dict:
    item = by_id[item_id_]
    while "duplicate_of" in item:
        item = by_id[item["duplicate_of"]]
    return item


def mark_duplicate(by_id: dict, keep_id: str, drop_id: str) -> None:
    """Union of two items' duplicate sets; the root always stays an item."""
    keep, drop = root_of(by_id, keep_id), root_of(by_id, drop_id)
    if keep is drop:
        return
    drop["duplicate_of"] = keep["id"]
    keep["supporters"] = sorted(set(keep["supporters"]) | set(drop["supporters"]))


def apply_plan(items: list, plan: dict) -> None:
    """Apply duplicates and dependency edges from the planner, refusing
    unknown ids and any edge that would close a cycle."""
    by_id = {item["id"]: item for item in items}
    for pair in plan.get("duplicates") or []:
        if (isinstance(pair, dict) and isinstance(pair.get("keep"), str) and isinstance(pair.get("drop"), str)
                and pair["keep"] in by_id and pair["drop"] in by_id):
            mark_duplicate(by_id, pair["keep"], pair["drop"])

    def reaches(start: str, goal: str) -> bool:
        stack, seen = [root_of(by_id, start)["id"]], set()
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(root_of(by_id, b)["id"] for b in by_id[node]["blocked_by"] if b in by_id)
        return False

    for edge in plan.get("blocked_by") or []:
        if (not isinstance(edge, dict) or not isinstance(edge.get("item"), str)
                or not isinstance(edge.get("depends_on"), str)
                or edge["item"] not in by_id or edge["depends_on"] not in by_id):
            continue
        item, needs = root_of(by_id, edge["item"]), root_of(by_id, edge["depends_on"])
        if item is needs or needs["id"] in item["blocked_by"] or reaches(needs["id"], item["id"]):
            continue
        item["blocked_by"].append(needs["id"])


def settle_duplicates(items: list) -> None:
    """Point every duplicate at its root, transfer its blockers to the root,
    and drop edges to duplicates or cycles."""
    by_id = {item["id"]: item for item in items}
    for item in items:
        if "duplicate_of" in item:
            root = root_of(by_id, item["id"])
            item["duplicate_of"] = root["id"]
            if item["blocked_by"]:
                root["blocked_by"].extend(item["blocked_by"])
            item["blocked_by"] = []
    settled = {item["id"]: [] for item in items}

    def reaches(start: str, goal: str) -> bool:
        stack, seen = [start], set()
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(settled[node])
        return False

    for item in items:
        blockers = settled[item["id"]]
        for blocker in item["blocked_by"]:
            if blocker not in by_id:
                continue
            blocker = root_of(by_id, blocker)["id"]
            if blocker != item["id"] and blocker not in blockers and not reaches(blocker, item["id"]):
                blockers.append(blocker)
        item["blocked_by"] = blockers


def cross_file_pairs(book: FindingBook, items: list) -> list:
    """Pairs of items in different files whose texts are alike: candidates
    for one problem reported in two places. Applies corpus IDF weighting so
    terms common across all project findings do not dominate similarity."""
    head = items[:CROSS_FILE_ITEMS]
    raw_vectors = [book.findings[item["shown_finding"]]["vector"] for item in head]
    doc_freq = {}
    for vec in raw_vectors:
        for term in vec:
            doc_freq[term] = doc_freq.get(term, 0) + 1
    total_docs = len(raw_vectors)
    idf = {term: math.log((total_docs + 1.0) / (count + 1.0)) + 1.0 for term, count in doc_freq.items()}
    vectors = []
    for vec in raw_vectors:
        weighted = {term: weight * idf[term] for term, weight in vec.items()}
        norm = math.sqrt(sum(w * w for w in weighted.values())) or 1.0
        vectors.append({term: w / norm for term, w in weighted.items()})
    pairs = []
    for i, first in enumerate(head):
        scored = []
        for j in range(i + 1, len(head)):
            if first["file"] != head[j]["file"]:
                similarity = cosine(vectors[i], vectors[j])
                if similarity >= CROSS_FILE_COSINE:
                    scored.append((similarity, j))
        pairs.extend((first, head[j]) for _, j in sorted(scored, reverse=True)[:2])
    return pairs


def kept_toolkit(run_directory: str, count, languages, also) -> tuple:
    """(count, languages, also) of the reminders an expert gets; None asks
    for the default. A run keeps what it started with, because its cached
    reviews answer prompts that held those reminders; a run from before
    there were any has none."""
    path = os.path.join(run_directory, "run.json")
    if not os.path.exists(path):
        return (toolkit.DEFAULT_COUNT if count is None else count,
                list(toolkit.DEFAULT_LANGUAGES if languages is None else languages), list(also or []))
    with open(path, encoding="utf-8") as handle:
        stored = json.load(handle)
    kept = int(stored.get("toolkit", 0)), list(stored.get("gems", [])), list(stored.get("also", []))
    asked = (kept[0] if count is None else count, kept[1] if languages is None else list(languages),
             kept[2] if also is None else list(also))
    same = asked[0] == kept[0] and set(asked[1]) == set(kept[1]) and set(asked[2]) == set(kept[2])
    if not same and (asked[0] or kept[0]):
        def said(setting):
            return "--toolkit %d --gems %s --also %s" % (
                setting[0], ",".join(setting[1]) or "none", ",".join(setting[2]) or "none")
        raise SystemExit("%s was started with %s; its cached reviews would not match %s. Use a new --run "
                         "directory, or leave the options out." % (run_directory, said(kept), said(asked)))
    return kept


def check_run_identity(run_directory: str, snapshot, toolkit_count: int = 0, gems=(), also=(),
                       write: bool = True) -> None:
    """One run directory holds one state of one project. Cached answers are
    about that state, so a different state needs a new directory."""
    path = os.path.join(run_directory, "run.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            earlier = json.load(handle).get("project_digest")
        if earlier != snapshot.digest:
            raise SystemExit(
                "%s holds a review of project state %s, but the project is now %s. Cached answers "
                "would be about the old state: use a new --run directory." % (
                    run_directory, earlier, snapshot.digest))
    elif write:
        write_atomically(path, json.dumps({"project_digest": snapshot.digest, "created": time.time(),
                                           "toolkit": toolkit_count, "gems": list(gems),
                                           "also": list(also)}))


def review_project(snapshot, experts: list, backend, settings: Settings, run_directory: str,
                   provenance: dict = None) -> dict:
    """Run the panel; results are written to `run_directory` after every
    round and at the end. `experts`: see experts.py."""
    if settings.selection not in design.SELECTIONS:
        raise ValueError("selection must be one of %s" % ", ".join(design.SELECTIONS))
    if not experts or not snapshot.scopes:
        raise ValueError("a review needs at least one expert and one scope")
    os.makedirs(run_directory, exist_ok=True)
    check_run_identity(run_directory, snapshot)
    check_model = settings.check_model or settings.model
    by_id = {expert.id: expert for expert in experts}
    if len(by_id) != len(experts):
        raise ValueError("expert ids must be unique")
    scopes = {s.id: s for s in snapshot.scopes}
    possible = len(experts) * len(scopes)
    budget = min(settings.experts, possible)
    log("Project %s: %d files, %d scopes; %d experts x %d scopes = %d possible reviews, "
        "running at most %d." % (snapshot.digest, len(snapshot.files), len(scopes), len(experts),
                                 len(scopes), possible, budget))
    if snapshot.unlisted:
        log("  %d files have a line too long to list; experts can read them but no scope shows them: %s" % (
            len(snapshot.unlisted), "; ".join(snapshot.unlisted[:5])))
    if snapshot.skipped:
        log("  %d files are not reviewed: %s" % (len(snapshot.skipped), "; ".join(
            "%s (%s)" % entry for entry in snapshot.skipped[:5])))

    rng = Rng(settings.seed)
    canary_rng = rng.fork("canaries")
    caller = Caller(backend, os.path.join(run_directory, "cache"), settings.parallel)
    model, book, rate, quotes = YieldModel(), FindingBook(), LeakyRate(), Quotes(snapshot)
    finished, attempts, covered = set(), {}, set()  # points are (expert id, scope id)
    history, expert_log = [], []
    founder_values = {}  # cluster id -> values of the point that founded it
    canary_counts = {"sent": 0, "refuted": 0, "uncertain": 0, "confirmed": 0, "failed": 0}
    started = time.monotonic()
    stop_reason = "expert budget reached"
    interrupted = False

    def point_name(expert_id: str, scope_id: str) -> str:
        return "%s@%s" % (expert_id, scope_id)

    def live_clusters():
        return [c for c in book.clusters.values() if c.verdict != "refuted"]

    def assemble(items, rejected, planned=False) -> dict:
        problems = [item for item in items if "duplicate_of" not in item]
        report = {
            "project_digest": snapshot.digest,
            "stop_reason": stop_reason,
            # False while rounds still run and after an interrupt: the items
            # then carry no order between them and no duplicate marks.
            "planned": planned,
            "experts_run": len(finished),
            "experts_possible": possible,
            "findings": len(book.findings),
            "problems": len(problems),
            "duplicates": len(items) - len(problems),
            "unverified": sum(item["verdict"] == "unverified" for item in problems),
            "rejected": len(rejected),
            "unseen": unseen_estimate(len(book.supporters(c)) for c in live_clusters()),
            "verifier_canaries": dict(canary_counts),
            "usage": round(caller.usage_total, 4),
            "usage_this_process": round(caller.usage_new, 4),
            "calls": caller.calls,
            "calls_from_cache": caller.cached,
            "answered_by": dict(caller.answered_by),  # the models that answered, by their own account
            "failed_calls": len(caller.failures),
            "failure_examples": ["%s: %s" % failure for failure in caller.failures[:5]],
            "seconds": round(time.monotonic() - started, 1),
            "settings": asdict(settings),
            "constants": {
                "yield_keep": model.keep, "yield_prior_weight": model.prior_weight,
                "yield_optimism": model.optimism, "rate_keep": rate.keep,
                "coverage_bonus": design.COVERAGE_BONUS, "join_text": merge.JOIN_TEXT,
                "ask_text": merge.ASK_TEXT, "cross_file_cosine": CROSS_FILE_COSINE,
            },
            "provenance": provenance or {},
            "rounds": history,
            "yield_by_value": {
                "%s:%s" % value: {
                    "mean_yield": round(model.mean_yield(value), 4),
                    "exposure": round(model.arms[value].exposure, 2),
                    "selection_score": round(model.relative_yield(value), 3),
                } for value in sorted(model.arms)},
        }
        return {"items": items, "rejected": rejected, "report": report, "experts": expert_log,
                "book": book}

    round_index = 0
    while len(finished) < budget:
        round_index += 1
        try:
            points = design.select_round(
                experts, list(scopes), finished, covered, model,
                min(settings.round_size, budget - len(finished)), rng, settings.selection)
            if not points:
                stop_reason = "every possible review has run"
                break
            failures_before = len(caller.failures)
            answers = caller.map(
                [rq.review_request(snapshot, expert, scopes[scope], settings.model)
                 for expert, scope in points], "round %d reviews" % round_index,
                validate=lambda request, data: isinstance(data.get("findings"), list))

            succeeded, founded = [], {}  # founded: cluster id -> point values
            for (expert, scope), answer in zip(points, answers):
                key, name = (expert.id, scope), point_name(expert.id, scope)
                attempts[key] = attempts.get(key, 0) + 1
                if answer is None:
                    if attempts[key] >= EXPERT_ATTEMPTS:
                        finished.add(key)  # given up; counted against the budget
                        expert_log.append({"expert": name, "round": round_index, "failed": True,
                                           "findings": 0})
                    continue
                finished.add(key)
                values = design.point_values(expert, scope)
                covered.update(design.value_pairs(values))
                succeeded.append((name, values))
                expert_log.append({"expert": name, "round": round_index, "failed": False, "findings": 0})
                raw_findings = answer.get("findings")
                for raw in (raw_findings if isinstance(raw_findings, list) else [])[:rq.MAX_FINDINGS]:
                    if not isinstance(raw, dict) or not clean_text(raw.get("title", ""), True):
                        continue
                    cluster_id, is_new = book.add(normalize_finding(raw, name, snapshot), round_index)
                    expert_log[-1]["findings"] += 1
                    if is_new:
                        founded[cluster_id] = values

            pairs = book.take_pending()
            chunks = [pairs[i:i + ADJUDICATION_BATCH] for i in range(0, len(pairs), ADJUDICATION_BATCH)]
            verdicts = caller.map(
                [rq.adjudicate_request(
                    [(book.representative(book.clusters[a]), book.representative(book.clusters[b]))
                     for a, b in chunk], check_model) for chunk in chunks],
                "round %d merge checks" % round_index,
                validate=lambda request, data: isinstance(data.get("same"), list)
                and len(data["same"]) == len(request.meta["pairs"]))
            for chunk, verdict in zip(chunks, verdicts):
                same = (verdict or {}).get("same")
                if not isinstance(same, list) or len(same) != len(chunk):
                    continue  # an answer of the wrong length cannot be matched to pairs
                for (new_id, old_id), is_same in zip(chunk, same):
                    if is_same is True:
                        book.merge(new_id, old_id)
            for cluster_id, values in founded.items():
                if cluster_id in book.clusters:
                    founder_values[cluster_id] = values

            # Verify every problem that has no verdict yet: this round's new
            # ones and those whose verification failed in an earlier round.
            new_this_round, reward, verified_this_round, verify_attempted = 0.0, {}, 0, 0
            if settings.verify:
                waiting = [c for c in sorted(book.clusters.values(), key=lambda c: c.id)
                           if not c.verdict and c.verify_attempts < VERIFY_ATTEMPTS]
                verify_attempted = len(waiting)
                canaries = canary_findings(snapshot, canary_rng, settings.canaries if waiting else 0)
                targets = [book.representative(c) for c in waiting]
                checks = caller.map(
                    [rq.verify_request(f, check_model) for f in targets + canaries],
                    "round %d verification" % round_index,
                    validate=lambda request, data: data.get("verdict") in (
                        "confirmed", "refuted", "uncertain"))
                for check in checks[len(targets):]:
                    verdict = (check or {}).get("verdict")
                    canary_counts["sent"] += 1
                    canary_counts[verdict if verdict in canary_counts else "failed"] += 1
                for cluster, target, check in zip(waiting, targets, checks):
                    cluster.verify_attempts += 1
                    verdict = (check or {}).get("verdict")
                    if verdict not in ("confirmed", "refuted", "uncertain"):
                        continue  # stays unverified; tried again next round
                    verified_this_round += 1
                    reason, quote = clean_text(check.get("reason", "")), clean_text(check.get("quote", ""))
                    if verdict == "confirmed" and not quotes.has(quote):
                        verdict = "uncertain"
                        reason += " [Recorded as uncertain: the verifier quoted no line that exists in the project.]"
                    start, end = clamp_lines(snapshot, target["file"], check.get("line_start"),
                                             check.get("line_end"))
                    cluster.verdict = verdict
                    cluster.verified_member = target["index"]
                    cluster.verified = {"reason": reason, "quote": quote, "line_start": start,
                                        "line_end": end,
                                        "severity": int(round(finite(check.get("severity"), 0.0)))}
                    if verdict == "refuted":
                        continue
                    weight = 0.5 if verdict == "uncertain" else 1.0
                    new_this_round += weight
                    severity = cluster.verified["severity"] if 1 <= cluster.verified["severity"] <= 5 \
                        else target["severity"]
                    reward[cluster.id] = weight * severity / 5.0
            else:
                for cluster_id in founded:
                    if cluster_id in book.clusters:
                        new_this_round += 1.0
                        reward[cluster_id] = book.representative(book.clusters[cluster_id])["severity"] / 5.0

            # Reward the founders: split this round's founding credit across
            # all distinct experts who independently reported the new cluster
            # in this round, and decay earlier rounds' late credit by age.
            succeeded_names = {name for name, _ in succeeded}
            round_reward, late_rewards = {}, []
            for cluster_id, amount in reward.items():
                values = founder_values.get(cluster_id)
                if values is None:
                    continue
                cluster = book.clusters[cluster_id]
                if cluster_id in founded:
                    co_founders = sorted({
                        book.findings[m]["expert"] for m in cluster.members
                        if book.findings[m]["round"] == round_index and book.findings[m]["expert"] in succeeded_names
                    }) or [cluster.founder]
                    share = amount / len(co_founders)
                    for founder in co_founders:
                        round_reward[founder] = round_reward.get(founder, 0.0) + share
                else:
                    age = max(round_index - cluster.round, 0)
                    late_rewards.append((values, amount, age))
            model.update_round([(values, round_reward.get(name, 0.0)) for name, values in succeeded])
            for values, amount, age in late_rewards:
                model.add_reward(values, amount, age=age)
            # If every verification call failed this round, do not count
            # unverified findings as zero yield in the stopping smoother.
            if verify_attempted > 0 and verified_this_round == 0:
                smoothed = rate.value
            else:
                smoothed = rate.update(new_this_round, len(succeeded))

            unseen = unseen_estimate(len(book.supporters(c)) for c in live_clusters())
            round_failures = caller.failures[failures_before:]
            history.append({
                "round": round_index, "experts": len(finished), "succeeded": len(succeeded),
                "failed_calls": len(round_failures),
                "findings": len(book.findings), "problems": len(live_clusters()),
                "unverified": sum(1 for c in book.clusters.values() if not c.verdict) if settings.verify else 0,
                "new_this_round": new_this_round, "new_per_expert_smoothed": round(smoothed, 4),
                "new_probability": round(unseen["new_probability"], 3),
                "estimated_total": round(unseen["estimated_total"], 1),
                "usage": round(caller.usage_total, 4), "seconds": round(time.monotonic() - started, 1),
            })
            log("Round %d: %d experts so far, %d findings -> %d distinct problems (+%.1f new), "
                "new per expert %.3f, rough estimate of the total %.0f, %d failed calls, usage %.2f, %.0f s." % (
                    round_index, len(finished), len(book.findings), len(live_clusters()), new_this_round,
                    smoothed, unseen["estimated_total"], len(round_failures), caller.usage_total,
                    time.monotonic() - started))

            if len(succeeded) * 2 < len(points):
                review_failures = [m for kind, m in round_failures if kind == "review"]
                stop_reason = "more than half of a round's experts failed: %s" % (
                    review_failures[-1] if review_failures else "no answer")
                break
            if settings.max_cost and caller.usage_total >= settings.max_cost:
                stop_reason = "usage limit reached"
                break
            pending_verify = (sum(1 for c in book.clusters.values()
                                  if not c.verdict and c.verify_attempts < VERIFY_ATTEMPTS)
                              if settings.verify else 0)
            if not pending_verify:
                if round_index >= settings.min_rounds and smoothed < settings.stop_rate:
                    stop_reason = "saturated: %.4f new problems per expert, below the limit of %.4f" % (
                        smoothed, settings.stop_rate)
                    break
            write_run(run_directory, assemble(*build_items(book)))  # a later crash loses one round at most
        except KeyboardInterrupt:
            stop_reason, interrupted = "interrupted", True
            break

    items, rejected = build_items(book)
    if not interrupted:
        try:
            pairs = cross_file_pairs(book, items)
            chunks = [pairs[i:i + ADJUDICATION_BATCH] for i in range(0, len(pairs), ADJUDICATION_BATCH)]
            verdicts = caller.map(
                [rq.adjudicate_request([(book.findings[a["shown_finding"]], book.findings[b["shown_finding"]])
                                        for a, b in chunk], check_model) for chunk in chunks],
                "duplicates across files",
                validate=lambda request, data: isinstance(data.get("same"), list)
                and len(data["same"]) == len(request.meta["pairs"]))
            item_by_id = {item["id"]: item for item in items}
            for chunk, verdict in zip(chunks, verdicts):
                same = (verdict or {}).get("same")
                if isinstance(same, list) and len(same) == len(chunk):
                    for (first, second), is_same in zip(chunk, same):
                        if is_same is True:
                            mark_duplicate(item_by_id, first["id"], second["id"])
            open_items = [item for item in items if "duplicate_of" not in item]
            step = max(settings.plan_chunk, 2)
            chunks = [open_items[i:i + step] for i in range(0, len(open_items), step)]
            if len(chunks) >= 2 and len(chunks[-1]) == 1:
                chunks[-2].extend(chunks.pop())
            plans = caller.map([rq.plan_request(chunk, check_model) for chunk in chunks if len(chunk) > 1],
                               "planning",
                               validate=lambda request, data: isinstance(data.get("blocked_by"), list)
                               and isinstance(data.get("duplicates"), list))
            for plan in plans:
                if plan:
                    apply_plan(items, plan)
        except KeyboardInterrupt:
            stop_reason, interrupted = "interrupted during planning", True
    settle_duplicates(items)

    result = assemble(items, rejected, planned=not interrupted)
    result["interrupted"] = interrupted
    write_run(run_directory, result)
    report = result["report"]
    log("Stopped: %s. %d experts, %d problems (%d not yet verified; %d more rejected by verification), "
        "usage %.2f (API-equivalent USD; not billed on a subscription)." % (
            stop_reason, len(finished), report["problems"], report["unverified"], len(rejected),
            caller.usage_total))
    if caller.answered_by:
        log("Answers came from: %s." % ", ".join(
            "%s (%d)" % entry for entry in sorted(caller.answered_by.items())))
    if canary_counts["sent"]:
        log("Verifier check: %d of %d claims that were false by construction were refuted." % (
            canary_counts["refuted"], canary_counts["sent"]))
    if caller.failures:
        print("%d calls failed, for example: %s: %s" % ((len(caller.failures),) + caller.failures[0]),
              file=sys.stderr, flush=True)
    return result
