"""Fit the merge thresholds to data instead of guessing them.

Takes the findings of a finished review, samples pairs of findings by how
close their places are and how alike their texts are, and asks the
adjudicating model whether each pair is one problem. Prints, per place
relation and text-cosine bin, how often the answer was "same". The
thresholds in src/lenses/merge.py (JOIN_TEXT: join without asking; ASK_TEXT:
below this, do not ask) are read off this table.

    python3 bench/calibrate_merge.py RUN_DIRECTORY [--per-cell 12] [--model MODEL]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from lenses.backends.claude_cli import ClaudeCli
from lenses.calls import Caller
from lenses.merge import cosine, place_relation, text_vector
from lenses.requests import adjudicate_request
from lenses.rng import Rng

EDGES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.01]
RELATIONS = ("overlap", "near", "same_file", "no_file")
BATCH = 20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--per-cell", type=int, default=12)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args()

    with open(os.path.join(arguments.run, "findings.jsonl"), encoding="utf-8") as handle:
        findings = [json.loads(line) for line in handle if line.strip()]
    for finding in findings:
        finding["vector"] = text_vector(finding["title"] + " " + finding["claim"])
    cells = {}
    for i, first in enumerate(findings):
        for second in findings[i + 1:]:
            relation = place_relation(first, second)
            if not relation or first["expert"] == second["expert"]:
                continue
            similarity = cosine(first["vector"], second["vector"])
            bin_index = max(k for k, edge in enumerate(EDGES[:-1]) if similarity >= edge)
            cells.setdefault((relation, bin_index), []).append((similarity, first, second))
    rng = Rng(arguments.seed)
    sample = []
    for key in sorted(cells):
        pairs = cells[key]
        rng.shuffle(pairs)
        sample += [(key, pair) for pair in pairs[:arguments.per_cell]]
    print("%d findings, %d pairs in the same file or both project-wide, %d sampled." % (
        len(findings), sum(len(v) for v in cells.values()), len(sample)), flush=True)

    chunks = [sample[i:i + BATCH] for i in range(0, len(sample), BATCH)]
    caller = Caller(ClaudeCli(""), os.path.join(arguments.run, "calibration-cache"), parallel=8)
    answers = caller.map(
        [adjudicate_request([(a, b) for _, (_, a, b) in chunk], arguments.model) for chunk in chunks],
        "adjudicating sampled pairs",
        validate=lambda request, data: isinstance(data.get("same"), list)
        and len(data["same"]) == len(request.meta["pairs"]))
    labelled = []  # (relation, cosine, same)
    for chunk, answer in zip(chunks, answers):
        same = (answer or {}).get("same")
        if not isinstance(same, list) or len(same) != len(chunk):
            continue
        labelled += [(key[0], pair[0], bool(is_same)) for (key, pair), is_same in zip(chunk, same)]
    print("%d pairs labelled, %d calls failed.\n" % (len(labelled), len(caller.failures)))

    print("Share of pairs the adjudicator called the same problem (sampled pairs / all pairs in the cell):")
    print("%-14s" % "text cosine" + "".join("%22s" % relation for relation in RELATIONS))
    for bin_index in range(len(EDGES) - 1):
        row = "%.2f to %.2f  " % (EDGES[bin_index], min(EDGES[bin_index + 1], 1.0))
        for relation in RELATIONS:
            got = [same for r, c, same in labelled if r == relation and EDGES[bin_index] <= c < EDGES[bin_index + 1]]
            total = len(cells.get((relation, bin_index), ()))
            row += "%22s" % ("%3.0f%% (%d / %d)" % (100.0 * sum(got) / len(got), len(got), total) if got else "-")
        print(row)
    print("\nPer relation: the lowest cosine from which at least 95% of the sampled pairs above it are the "
          "same (join without asking), and the highest below which at most 3% are (do not ask):")
    for relation in RELATIONS:
        rows = sorted((c, same) for r, c, same in labelled if r == relation)
        join = ask = None
        for edge in EDGES[:-1]:
            above = [same for c, same in rows if c >= edge]
            below = [same for c, same in rows if c < edge]
            if join is None and len(above) >= 8 and sum(above) / len(above) >= 0.95:
                join = edge
            if len(below) >= 8 and sum(below) / len(below) <= 0.03:
                ask = edge
        print("  %-10s join from %s, ask from %s  (%d pairs, %d same)" % (
            relation, "never" if join is None else "%.2f" % join, "0.00" if ask is None else "%.2f" % ask,
            len(rows), sum(same for _, same in rows)))


if __name__ == "__main__":
    main()
