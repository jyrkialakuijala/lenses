"""Score a review of bench/planted/project against the planted defects.

A model judge decides, for each planted defect, which to-do items describe
it. Reports recall, how recall grew round by round, and the items that match
no planted defect (new real problems or false ones: read them).

The planted defects and the general taxonomy were written by the same
author, so this is a smoke test of the pipeline, not a measure of how well
it finds defects in projects it was not built around.

    python3 bench/score.py RUN_DIRECTORY [--judge-model MODEL]
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from lenses.backends.claude_cli import ClaudeCli
from lenses.calls import Caller
from lenses.requests import UNTRUSTED, Request, object_schema
from lenses.snapshot import Snapshot
from lenses.todo import load_items

PROJECT = os.path.join(HERE, "planted", "project")
JUDGE_SYSTEM = """You match review findings against one known defect. A finding matches if fixing what it describes would fix the known defect, even if it is worded differently or also mentions other things. A finding about a different problem in the same place does not match. Give the ids exactly as listed. """ + UNTRUSTED
JUDGE_SCHEMA = object_schema({"matches": {"type": "array", "items": {"type": "string"},
                                          "description": "Ids of the matching findings; empty if none."}})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--judge-model", default="claude-opus-5-5")
    arguments = parser.parse_args()

    with open(os.path.join(HERE, "planted", "manifest.json"), encoding="utf-8") as handle:
        defects = json.load(handle)["defects"]
    with open(os.path.join(arguments.run, "report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    planted = Snapshot.from_directory(PROJECT).digest
    if report["project_digest"] != planted:
        raise SystemExit("%s is a review of project state %s, not of bench/planted/project (%s): "
                         "its items cannot be scored against the planted defects." % (
                             arguments.run, report["project_digest"], planted))
    items = [i for i in load_items(arguments.run) if "duplicate_of" not in i]
    with open(os.path.join(arguments.run, "findings.jsonl"), encoding="utf-8") as handle:
        findings = [json.loads(line) for line in handle if line.strip()]

    def shown_round(item):  # the round in which the text the item shows was reported
        index = item.get("shown_finding")
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(findings):
            return findings[index]["round"]
        return item["found_in_round"]

    requests = []
    for defect in defects:
        files = {place["file"] for place in defect["places"]}
        candidates = [i for i in items if not i["file"] or i["file"] in files]
        listing = "\n".join("%s | %s | %s -- %s" % (
            i["id"], i["file"] or "project-wide", i["title"], i["claim"][:400]) for i in candidates)
        prompt = "KNOWN DEFECT (in %s)\n%s\n\nFINDINGS\n%s" % (
            ", ".join(sorted(files)), defect["description"], listing or "(none)")
        requests.append(Request("judge", JUDGE_SYSTEM, prompt, JUDGE_SCHEMA, arguments.judge_model,
                                meta={"candidates": [i["id"] for i in candidates]}))
    # The judge has its own cache, apart from the run's, and no file tools.
    caller = Caller(ClaudeCli(""), os.path.join(arguments.run, "judge-cache"), parallel=8)
    answers = caller.map(requests, "judging",
                         validate=lambda request, data: isinstance(data.get("matches"), list))

    by_id = {i["id"]: i for i in items}
    matched_items, first_round, rows, unjudged, unknown_ids = set(), {}, [], 0, 0
    for defect, request, answer in zip(defects, requests, answers):
        if answer is None or not isinstance(answer.get("matches"), list):
            unjudged += 1
            rows.append((defect["id"], "?? not judged: the judge call failed"))
            continue
        ids = []
        for match in answer["matches"]:
            words = str(match).strip().strip("`[](). ").split()  # may be empty: "()" or "`"
            cleaned = words[0] if words else ""
            if cleaned in request.meta["candidates"]:
                if cleaned not in ids:
                    ids.append(cleaned)
            else:
                unknown_ids += 1
        matched_items.update(ids)
        if ids:
            first_round[defect["id"]] = min(shown_round(by_id[m]) for m in ids)
        rows.append((defect["id"], ", ".join(ids) or "-- missed --"))

    judged = len(defects) - unjudged
    print("Planted defects found: %d of %d judged (recall %.0f%%)%s" % (
        len(first_round), judged, 100.0 * len(first_round) / max(judged, 1),
        "; %d could not be judged and are not counted" % unjudged if unjudged else ""))
    if unknown_ids:
        print("  The judge named %d ids that are not in its list; those were ignored." % unknown_ids)
    for name, outcome in rows:
        print("  %-22s %s" % (name, outcome))
    print("\nRecall by round (a defect counts from the round its shown text was reported):")
    for entry in report["rounds"]:
        found = sum(1 for r in first_round.values() if r <= entry["round"])
        # Not the final item count: clusters are counted before duplicates across files are removed.
        print("  round %2d  %4d experts  %2d of %d planted  %3d clusters not refuted" % (
            entry["round"], entry["experts"], found, judged, entry["problems"]))
    unmatched = [i for i in items if i["id"] not in matched_items]
    print("\n%d of %d items match no planted defect. %d of them were confirmed by the pipeline's own "
          "verifier, which is not an independent judgement: read them." % (
              len(unmatched), len(items), sum(i["verdict"] == "confirmed" for i in unmatched)))
    for item in unmatched[:40]:
        print("  %s [%s, severity %.1f] %s: %s" % (
            item["id"], item["verdict"], item["severity"], item["file"] or "project-wide", item["title"]))
    canaries = report.get("verifier_canaries") or {}
    if canaries.get("sent"):
        print("\nThe verifier refuted %d of %d claims that were false by construction." % (
            canaries["refuted"], canaries["sent"]))
    print("\nRough estimate of the total number of problems: %.0f; listed: %d." % (
        report["unseen"]["estimated_total"], len(items)))


if __name__ == "__main__":
    main()
