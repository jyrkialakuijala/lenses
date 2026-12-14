"""Benchmark on the simulated panel.

Three ways of choosing experts are compared on the same worlds and seeds:
uniformly random, balanced (coverage and caps, nothing learned) and adaptive
(balanced plus the learned yield). Three worlds: one that matches what the
yield model assumes, one that does not, and one where adapting cannot help.
Differences are paired by seed and given with their standard error.

Also reported, where the truth is known: how clean the merging is, and how
far the estimate of the total is from the real number of defects.

    python3 bench/simulation.py [--seeds 20] [--experts 600] [--out FILE]
"""

import argparse
import itertools
import math
import multiprocessing
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from lenses import calls, run
from lenses.backends.simulated import CANARY_REFUTE_RATE, WORLDS, SimulatedPanel, synthetic_experts, synthetic_snapshot
from lenses.design import SELECTIONS
from lenses.rng import Rng

METRICS = [
    ("found", "real defects found"),
    ("found_severity", "severity-weighted defects found"),
    ("items", "to-do items"),
    ("false_items", "items that are no real defect"),
    ("mixed_items", "items mixing two defects"),
    ("split_defects", "defects shown as more than one item"),
    ("estimate_error", "estimated total minus true total"),
]


def one_run(job: tuple) -> dict:
    world, selection, seed, experts = job
    directory = tempfile.mkdtemp(prefix="lenses-simulation-")
    log_path = os.path.join(directory, "log.txt")

    def to_file(message):  # the table stays readable, and a crashed run keeps its log
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    calls.log = run.log = to_file
    rng = Rng(seed).fork("world")
    snapshot = synthetic_snapshot(rng)
    panel_experts = synthetic_experts()
    panel = SimulatedPanel(snapshot, panel_experts, rng, world=world)
    settings = run.Settings(experts=experts, round_size=40, parallel=1, seed=seed, selection=selection,
                            stop_rate=0.0)
    try:
        result = run.review_project(snapshot, panel_experts, panel, settings, directory)
    except Exception as error:  # say where the run and its log are; they are kept
        raise RuntimeError("the run world=%s selection=%s seed=%d failed with %s: %s; its directory and "
                           "log are kept in %s" % (world, selection, seed, type(error).__name__, error,
                                                   directory)) from error
    shutil.rmtree(directory)
    book = result["book"]
    shown = {}  # defect -> number of items whose shown text describes it
    mixed = false_items = 0
    items = [item for item in result["items"] if "duplicate_of" not in item]
    for item in items:
        # Credit goes only to the defect the item's shown text describes: an
        # item that swallowed a second defect hides it from whoever reads it.
        truth = panel.truth[item["title"]]
        members = {panel.truth[book.findings[m]["title"]] for m in book.clusters[item["cluster"]].members}
        mixed += len(members) > 1
        if truth is None:
            false_items += 1
        else:
            shown[truth] = shown.get(truth, 0) + 1
    return {
        "world": world, "selection": selection, "seed": seed,
        "found": len(shown), "defects": len(panel.defects),
        "found_severity": sum(panel.defects[i]["severity"] for i in shown),
        "items": len(items), "false_items": false_items, "mixed_items": mixed,
        "split_defects": sum(count > 1 for count in shown.values()),
        "estimate_error": result["report"]["unseen"]["estimated_total"] - len(panel.defects),
        "canaries_refuted": result["report"]["verifier_canaries"]["refuted"],
        "canaries_sent": result["report"]["verifier_canaries"]["sent"],
    }


def mean_and_error(values: list) -> tuple:
    """Mean and its standard error."""
    count = len(values)
    mean = sum(values) / count
    if count < 2:
        return mean, float("nan")
    variance = sum((v - mean) ** 2 for v in values) / (count - 1)
    return mean, math.sqrt(variance / count)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--experts", type=int, default=600)
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", default="", help="also write the table to this file")
    arguments = parser.parse_args()
    if arguments.seeds < 1:
        parser.error("--seeds must be at least 1")

    jobs = [(world, selection, seed, arguments.experts)
            for world in WORLDS for selection in SELECTIONS for seed in range(1, arguments.seeds + 1)]
    rows = {}
    started = last = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(arguments.processes) as pool:
        for number, row in enumerate(pool.imap_unordered(one_run, jobs), 1):
            rows[(row["world"], row["selection"], row["seed"])] = row
            now = time.monotonic()
            if now - last >= 60 and number < len(jobs):
                last = now
                print("  %d of %d runs, %.0f s spent, about %.0f s left; last: %s/%s found %d of %d" % (
                    number, len(jobs), now - started, (now - started) / number * (len(jobs) - number),
                    row["world"], row["selection"], row["found"], row["defects"]), flush=True)

    seeds = range(1, arguments.seeds + 1)
    out = ["%d experts per run, %d seeds, %d hidden defects, %.0f s" % (
        arguments.experts, arguments.seeds, next(iter(rows.values()))["defects"],
        time.monotonic() - started),
        "command: python3 bench/simulation.py --seeds %d --experts %d" % (arguments.seeds, arguments.experts)]
    for world in WORLDS:
        out += ["", "World: %s" % world,
                "%-38s" % "mean over seeds (standard error)" + "".join(" %16s" % s for s in SELECTIONS)]
        for key, label in METRICS:
            cells = []
            for selection in SELECTIONS:
                cells.append("%8.1f (%4.1f)" % mean_and_error(
                    [rows[(world, selection, seed)][key] for seed in seeds]))
            out.append("%-38s" % label + "".join(" %16s" % cell for cell in cells))
        for first, second in itertools.combinations(SELECTIONS, 2):
            mean, error = mean_and_error([rows[(world, first, seed)]["found"] -
                                          rows[(world, second, seed)]["found"] for seed in seeds])
            out.append("  real defects found, %s minus %s, paired by seed: %+.1f (standard error %.1f)" % (
                first, second, mean, error))
    refuted = sum(row["canaries_refuted"] for row in rows.values())
    sent = sum(row["canaries_sent"] for row in rows.values())
    out += ["", "False-by-construction claims refuted by the simulated verifier: %d of %d (%.0f%%; it is "
            "built to refute %.0f%%)." % (refuted, sent, 100.0 * refuted / max(sent, 1),
                                         100.0 * CANARY_REFUTE_RATE)]
    text = "\n".join(out)
    print(text)
    if arguments.out:
        with open(arguments.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
