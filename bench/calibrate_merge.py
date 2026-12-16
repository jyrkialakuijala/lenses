"""Measure what the merge thresholds should be, instead of guessing them.

Takes the findings of a finished review, samples pairs of findings by how
close their places are and how alike their texts are, and asks the
adjudicating model whether each pair is one problem. Prints, per place
relation and text-cosine bin, how often the answer was "same". The
thresholds in src/lenses/merge.py (JOIN_TEXT: join without asking; ASK_TEXT:
below this, do not ask) are set by hand with this table as the guide.

The pairs quote the reviewed project. They go to the backend and model that
made the run, as its report.json records them, so that a project reviewed
with a local model is not sent elsewhere; --backend and --model override.

    python3 bench/calibrate_merge.py RUN_DIRECTORY [--per-cell 12] [--backend B] [--model MODEL]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from lenses.calls import Caller
from lenses.cli import BACKENDS, make_backend, positive
from lenses.merge import cosine, place_relation, text_vector
from lenses.requests import adjudicate_request
from lenses.rng import Rng

EDGES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.01]
RELATIONS = ("overlap", "near", "same_file", "no_file")
BATCH = 20
PAIRS_LEAST = 8  # sampled pairs a threshold must rest on
JOIN_SHARE = 0.95  # "same" in every bin from the join threshold up
ASK_SHARE = 0.03  # "same" in no bin below the ask threshold more often than this


def recorded_backend(run_directory: str) -> tuple:
    """(backend name, model) the run was made with, or (None, None) if its
    report does not say."""
    try:
        with open(os.path.join(run_directory, "report.json"), encoding="utf-8") as handle:
            report = json.load(handle)
        name = str(report["provenance"]["backend"]["backend"]).split()[0]
        settings = report["settings"]
        return (name if name in BACKENDS else None), (settings.get("check_model") or settings.get("model"))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None, None


def thresholds(shares: list) -> tuple:
    """(join from, ask from) for one place relation, each an edge or None.

    `shares`: per cosine bin, in rising order, (lower edge, pairs sampled,
    pairs called the same). Each bin is judged on its own: the sample takes
    the same number of pairs from every bin, so pooling bins would let the
    many low bins, which are all "different", hide a bin that is not.
    Join from the lowest edge from which every sampled bin is at least
    JOIN_SHARE "same", on PAIRS_LEAST pairs or more. Ask from the lower edge
    of the lowest bin in which more than ASK_SHARE of the pairs are "same"."""
    join = None
    for index, (edge, pairs_here, _) in enumerate(shares):
        if not pairs_here:
            continue
        above = [(pairs, same) for _, pairs, same in shares[index:] if pairs]
        if sum(pairs for pairs, _ in above) < PAIRS_LEAST:
            break
        if all(same >= JOIN_SHARE * pairs for pairs, same in above):
            join = edge
            break
    ask = next((edge for edge, pairs, same in shares if pairs and same > ASK_SHARE * pairs), None)
    return join, ask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--per-cell", type=positive, default=12)
    parser.add_argument("--backend", choices=BACKENDS, default=None,
                        help="default: the backend that made the run")
    parser.add_argument("--model", default=None, help="default: the model that checked the run's findings")
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args()
    backend_name, model = recorded_backend(arguments.run)
    backend_name = arguments.backend or backend_name
    model = arguments.model if arguments.model is not None else model
    if backend_name is None:
        parser.error("%s does not record which backend made it: say --backend, and --model if it "
                     "is not the backend's default" % arguments.run)
    backend, model = make_backend(backend_name, "", model)
    print("The sampled pairs, which quote the reviewed project, go to the %s backend, model %s." % (
        backend_name, model or "its default"), flush=True)

    with open(os.path.join(arguments.run, "findings.jsonl"), encoding="utf-8") as handle:
        findings = [json.loads(line) for line in handle if line.strip()]
    doc_freq = {}
    for finding in findings:
        finding["vector"] = text_vector(finding["title"] + " " + finding["claim"])
        for term in finding["vector"]:
            doc_freq[term] = doc_freq.get(term, 0) + 1
    total_docs = len(findings)
    # Per cell only a count and a fixed-size uniform sample are kept
    # (reservoir sampling), so memory does not grow with the number of pairs.
    rng = Rng(arguments.seed)
    counts, kept = {}, {}
    for i, first in enumerate(findings):
        for second in findings[i + 1:]:
            relation = place_relation(first, second)
            if not relation or first["expert"] == second["expert"]:
                continue
            similarity = cosine(first["vector"], second["vector"], doc_freq, total_docs)
            bin_index = max(k for k, edge in enumerate(EDGES[:-1]) if similarity >= edge)
            key = (relation, bin_index)
            counts[key] = seen = counts.get(key, 0) + 1
            reservoir = kept.setdefault(key, [])
            if len(reservoir) < arguments.per_cell:
                reservoir.append((similarity, first, second))
            else:
                slot = rng.below(seen)
                if slot < arguments.per_cell:
                    reservoir[slot] = (similarity, first, second)
    sample = [(key, pair) for key in sorted(kept) for pair in kept[key]]
    print("%d findings, %d pairs in the same file or both project-wide, %d sampled." % (
        len(findings), sum(counts.values()), len(sample)), flush=True)

    chunks = [sample[i:i + BATCH] for i in range(0, len(sample), BATCH)]
    caller = Caller(backend, os.path.join(arguments.run, "calibration-cache"), parallel=8)
    answers = caller.map(
        [adjudicate_request([(a, b) for _, (_, a, b) in chunk], model) for chunk in chunks],
        "adjudicating sampled pairs",
        validate=lambda request, data: isinstance(data.get("same"), list)
        and len(data["same"]) == len(request.meta["pairs"]))
    labelled = {}  # (relation, bin_index) -> list of bool
    for chunk, answer in zip(chunks, answers):
        same = (answer or {}).get("same")
        if not isinstance(same, list) or len(same) != len(chunk):
            continue
        for (key, _), is_same in zip(chunk, same):
            labelled.setdefault(key, []).append(bool(is_same))
    print("%d pairs labelled, %d calls failed.\n" % (sum(len(v) for v in labelled.values()), len(caller.failures)))

    print("Share of pairs the adjudicator called the same problem (sampled pairs / all pairs in the cell):")
    print("%-14s" % "text cosine" + "".join("%22s" % relation for relation in RELATIONS))
    for bin_index in range(len(EDGES) - 1):
        row = "%.2f to %.2f  " % (EDGES[bin_index], min(EDGES[bin_index + 1], 1.0))
        for relation in RELATIONS:
            got = labelled.get((relation, bin_index), [])
            total = counts.get((relation, bin_index), 0)
            row += "%22s" % ("%3.0f%% (%d / %d)" % (100.0 * sum(got) / len(got), len(got), total) if got else "-")
        print(row)
    print("\nPer relation, judging each bin on its own: join without asking from the lowest cosine from which "
          "every sampled bin is at least %.0f%% the same (on %d pairs or more); ask from the lowest bin in which "
          "more than %.0f%% are the same:" % (100 * JOIN_SHARE, PAIRS_LEAST, 100 * ASK_SHARE))
    for relation in RELATIONS:
        shares = []
        for bin_index in range(len(EDGES) - 1):
            got = labelled.get((relation, bin_index), [])
            shares.append((EDGES[bin_index], len(got), sum(got)))
        join, ask = thresholds(shares)
        print("  %-10s join from %s, ask from %s  (%d pairs, %d same)" % (
            relation, "never: too few pairs or not consistent" if join is None else "%.2f" % join,
            "never: no bin has pairs called the same" if ask is None else "%.2f" % ask,
            sum(pairs for _, pairs, _ in shares), sum(same for _, _, same in shares)))


if __name__ == "__main__":
    main()
