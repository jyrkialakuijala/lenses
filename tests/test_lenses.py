import json
import multiprocessing
import os
import shutil
import stat
import subprocess
import sys

import pytest

from lenses import cli, toolkit
from lenses.backends.base import BackendError, Response
from lenses.backends.simulated import SimulatedPanel, synthetic_experts, synthetic_snapshot
from lenses.calls import Caller
from lenses.design import point_values, select_round, value_pairs
from lenses.experts import Expert, panel_experts, taxonomy_experts
from lenses.merge import FindingBook
from lenses.requests import Request, object_schema, review_request
from lenses.rng import Rng
from lenses.run import Settings, apply_plan, kept_toolkit, normalize_finding, review_project, settle_duplicates
from lenses.snapshot import WHOLE_PROJECT, Snapshot, split_lines
from lenses.statistics import LeakyRate, YieldModel, pool3, unseen_estimate
from lenses.todo import FINISHED, WAITING, Queue, QueueError, render_markdown, write_run

ROOT = os.path.join(os.path.dirname(__file__), "..")

# ---------------------------------------------------------------- random numbers

C_PROGRAM = r"""
#include <stdio.h>
#include <inttypes.h>
#include "rng.h"
int main(void) {
  const uint64_t seeds[3] = {0, 1, UINT64_C(0xDEADBEEFCAFEF00D)};
  for (int k = 0; k < 3; ++k) {
    Rng rng; rng_seed(&rng, seeds[k]);
    for (int i = 0; i < 50; ++i) printf("%" PRIu64 "\n", rng_next_u64(&rng));
    for (int i = 0; i < 50; ++i) printf("%" PRIu64 "\n", rng_below(&rng, 1000003));
    for (int i = 0; i < 50; ++i) printf("%" PRIu64 "\n", rng_below(&rng, (UINT64_C(1) << 63) + 1));
    for (int i = 0; i < 20; ++i) printf("%" PRIu64 "\n", (uint64_t)(rng_uniform(&rng) * 9007199254740992.0));
  }
  return 0;
}
"""
REJECTING_BOUND = (1 << 63) + 1  # almost half of all draws are rejected


def test_rng_matches_published_vectors():
    # splitmix64 from seed 1234567, and xoshiro256** from the state
    # {1, 2, 3, 4}: the reference outputs of the published generators.
    assert Rng(1234567).s == [6457827717110365317, 3203168211198807973, 9817491932198370423,
                              4593380528125082431]
    rng = Rng(0)
    rng.s = [1, 2, 3, 4]
    assert [rng.next_u64() for _ in range(10)] == [
        11520, 0, 1509978240, 1215971899390074240, 1216172134540287360, 607988272756665600,
        16172922978634559625, 8476171486693032832, 10595114339597558777, 2904607092377533576]


def test_rng_below_rejects_and_stays_in_range():
    plain, bounded = Rng(11), Rng(11)
    draws = [bounded.below(REJECTING_BOUND) for _ in range(200)]
    assert all(0 <= d < REJECTING_BOUND for d in draws)
    raw = [plain.next_u64() for _ in range(200)]
    assert draws != [r % REJECTING_BOUND for r in raw]  # some raw draws were thrown away
    with pytest.raises(ValueError):
        Rng(1).below(0)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler to compare with src/rng.h")
def test_rng_matches_c_reference(tmp_path):
    source = tmp_path / "check.c"
    source.write_text(C_PROGRAM)
    binary = tmp_path / "check"
    subprocess.run(["cc", "-O1", "-I", os.path.join(ROOT, "src"), str(source), "-o", str(binary)], check=True)
    expected = [int(x) for x in subprocess.run(
        [str(binary)], capture_output=True, text=True, check=True).stdout.split()]
    got = []
    for seed in (0, 1, 0xDEADBEEFCAFEF00D):
        rng = Rng(seed)
        got += [rng.next_u64() for _ in range(50)]
        got += [rng.below(1000003) for _ in range(50)]
        got += [rng.below(REJECTING_BOUND) for _ in range(50)]
        got += [int(rng.uniform() * 2.0 ** 53) for _ in range(20)]
    assert got == expected  # every value of every seed, as integers


# ---------------------------------------------------------------- snapshot

def test_scopes_cover_every_line_once():
    files = {"a/x.py": ["x" * 30] * 500, "a/y.py": ["y"] * 10, "b/z.py": ["z" * 10] * 50, "empty": []}
    snapshot = Snapshot.from_files(files, scope_chars=2000)
    seen = {}
    for scope in snapshot.scopes:
        for part in scope.parts:
            for line in range(part.line_start, part.line_end + 1):
                seen[(part.path, line)] = seen.get((part.path, line), 0) + 1
    assert set(seen.values()) == {1}
    assert len(seen) == 560
    assert snapshot.scopes[-1].id == WHOLE_PROJECT
    last = next(s for s in snapshot.scopes if any(p.path == "a/x.py" and p.line_end == 500 for p in s.parts))
    listing = snapshot.listing(last)
    assert "  500  " + "x" * 30 in listing and "  501  " not in listing


def test_lines_are_counted_like_an_editor_counts_them():
    assert split_lines("a\fb c\r\nd\n") == ["a\fb c", "d"]
    assert split_lines("") == [] and split_lines("x") == ["x"] and split_lines("x\n\n") == ["x", ""]


def test_a_file_with_a_very_long_line_gets_no_listing():
    files = {"a.py": ["x = %d" % n for n in range(50)], "data.json": ["[" + "1, " * 3000 + "1]"],
             "min.js": ["var a;", "b" * 600, "c"]}
    snapshot = Snapshot.from_files(files, scope_chars=1000)
    assert snapshot.unlisted == ["data.json", "min.js"]
    assert {part.path for scope in snapshot.scopes for part in scope.parts} == {"a.py"}
    assert max(len(snapshot.listing(scope)) for scope in snapshot.scopes) < 2000  # near the budget, not 9000
    assert "data.json" in snapshot.files and "data.json" in snapshot.brief()  # still readable with tools


def test_snapshot_stays_inside_the_project(tmp_path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / ".lenses" / "cache").mkdir(parents=True)
    (project / "runs").mkdir()
    (project / "src" / "a.py").write_text("print(1)\n")
    (project / "secret.txt").write_text("keep out\n")
    (project / ".lenses" / "cache" / "x.json").write_text("{}")
    (project / "runs" / "old.md").write_text("old\n")
    (project / "earlier-review" / "snapshot" / "src").mkdir(parents=True)
    (project / "earlier-review" / "run.json").write_text("{}")
    (project / "earlier-review" / "todo.md").write_text("# To-do list\n")
    (project / "earlier-review" / "snapshot" / "src" / "a.py").write_text("print(1)\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("not part of the project\n")
    try:
        os.symlink(outside, project / "link.txt")
    except OSError:
        pass  # no symbolic links on this platform
    snapshot = Snapshot.from_directory(str(project), exclude=["secret.txt"])
    assert list(snapshot.files) == ["src/a.py"]
    assert all(reason == "symbolic link" for _, reason in snapshot.skipped)
    copy = snapshot.materialise(str(tmp_path / "copy"))
    found = sorted(os.path.relpath(os.path.join(d, f), copy).replace(os.sep, "/")
                   for d, _, names in os.walk(copy) for f in names)
    assert found == ["src/a.py"]
    # A later state of the project: the copy must not keep what is gone or excluded.
    (project / "src" / "a.py").unlink()
    (project / "src" / "deep").mkdir()
    (project / "src" / "deep" / "b.py").write_text("print(2)\n")
    os.makedirs(os.path.join(copy, "old", "empty"))
    Snapshot.from_directory(str(project), exclude=["secret.txt"]).materialise(copy)
    assert sorted(os.path.relpath(os.path.join(d, f), copy).replace(os.sep, "/")
                  for d, _, names in os.walk(copy) for f in names) == ["src/deep/b.py"]
    assert sorted(os.listdir(copy)) == ["src"]
    capped = Snapshot.from_directory(str(project), max_total_bytes=3)
    assert not capped.files and any("total limit" in reason for _, reason in capped.skipped)


# ---------------------------------------------------------------- merging

def finding(title, file="a.py", start=10, end=12, expert="e1", **more):
    base = {"title": title, "claim": title, "file": file, "line_start": start, "line_end": end,
            "severity": 3, "confidence": 0.8, "expert": expert}
    base.update(more)
    return base


def test_merge_joins_asks_and_separates():
    book = FindingBook()
    first, new = book.add(finding("division by zero when the window is empty"), 1)
    assert new
    same, new = book.add(finding("empty window causes division by zero", start=11, end=11, expert="e2"), 1)
    assert (same, new) == (first, False)
    other, new = book.add(finding("file handle never closed on error", start=200, end=205), 1)
    assert new and other != first and not book.take_pending()
    # Same lines and some shared words: place alone never joins; a model is asked.
    asked, new = book.add(finding("window length argument is never validated before the division",
                                  expert="e3"), 1)
    assert new and (asked, first) in book.take_pending()
    book.merge(asked, first)
    assert asked not in book.clusters and len(book.clusters[first].members) == 3
    assert book.supporters(book.clusters[first]) == ["e1", "e2", "e3"]
    # Same lines, nothing in common: a different problem, not worth asking about.
    apart, new = book.add(finding("unvalidated sample rate", expert="e4"), 1)
    assert new and not book.take_pending()


def test_merge_verdicts_survive_any_order():
    book = FindingBook()
    ids = [book.add(finding(text, start=10 + 40 * i, end=11 + 40 * i), 1)[0]
           for i, text in enumerate(["alpha beta", "gamma delta", "epsilon zeta"])]
    book.merge(ids[2], ids[1])  # folds 2 into 1
    book.merge(ids[2], ids[0])  # 2 is gone: must follow it to 1, and fold 1 into 0
    assert list(book.clusters) == [ids[0]] and len(book.clusters[ids[0]].members) == 3
    book.merge(ids[1], ids[2])  # both already folded into the same cluster: nothing to do
    assert len(book.clusters[ids[0]].members) == 3


def test_refuted_cluster_does_not_swallow_later_findings():
    book = FindingBook()
    first, _ = book.add(finding("division by zero when the window is empty"), 1)
    book.clusters[first].verdict = "refuted"
    later, new = book.add(finding("empty window causes division by zero", expert="e2"), 2)
    assert new and later != first  # would have joined a live cluster
    assert book.take_pending() == [(later, first)]


def test_verdict_stays_with_the_verified_finding():
    book = FindingBook()
    first, _ = book.add(finding("division by zero when the window is empty", confidence=0.5), 1)
    book.clusters[first].verified_member = 0
    book.add(finding("empty window causes division by zero", expert="e2", confidence=0.99, severity=5), 1)
    assert book.representative(book.clusters[first])["index"] == 0


# ---------------------------------------------------------------- statistics

def test_statistics():
    assert pool3([2, 2, 2]) == 2
    assert 3 < pool3([1, 5]) < 5
    all_single = unseen_estimate([1] * 10)
    assert all_single["new_probability"] == 1.0 and all_single["estimated_total"] > 40
    saturated = unseen_estimate([5] * 10)
    assert saturated["new_probability"] == 0.0 and saturated["estimated_total"] == 10
    # Bias-corrected Chao1 with f1 = 4 singletons and f2 = 2 doubletons of 7
    # seen: 7 + 4 * 3 / (2 * (2 + 1)) = 9.
    assert unseen_estimate([1, 1, 1, 1, 2, 2, 3])["estimated_total"] == 9.0
    rate = LeakyRate(0.5)
    assert rate.update(4, 10) == 0.4
    assert rate.update(0, 10) == pytest.approx(2.0 / 15.0)  # (0.5 * 4 + 0) / (0.5 * 10 + 10)


def test_yield_model_learns_forgets_and_reports_plainly():
    good, bad, never = ("concern", "good"), ("concern", "bad"), ("concern", "never")
    model = YieldModel()
    model.update_round([((good,), 1.0)] * 10 + [((bad,), 0.0)] * 10)
    assert model.relative_yield(good) > model.relative_yield(never) > model.relative_yield(bad)
    # The plain estimate has no optimism: an untried value sits at the global rate.
    assert model.mean_yield(never) == pytest.approx(model.global_rate)
    assert model.mean_yield(bad) < model.mean_yield(never) < model.mean_yield(good)
    before = model.arms[good].exposure
    for _ in range(5):  # the good value dries up; the leaky memory follows
        model.update_round([((good,), 0.0)] * 10 + [((bad,), 1.0)] * 10)
    assert model.arms[good].exposure < before + 50  # old rounds have decayed
    assert model.mean_yield(bad) > model.mean_yield(good)
    late = model.mean_yield(good)
    model.add_reward((good,), 2.0)
    assert model.mean_yield(good) > late


# ---------------------------------------------------------------- choosing experts

def toy_experts(concerns="abcdefghij", stances="stuvwxyz"):
    return [Expert("%s.%s" % (c, s), (("concern", c), ("stance", s)), "view", "system")
            for c in concerns for s in stances]


def test_rounds_are_balanced_and_never_repeat():
    experts, scopes = toy_experts(), ["k%d" % i for i in range(6)]
    used, covered = set(), set()
    rng, model = Rng(3), YieldModel()
    first = select_round(experts, scopes, used, covered, model, 20, rng)
    keys = [(expert.id, scope) for expert, scope in first]
    assert len(set(keys)) == 20
    pairs = [p for expert, scope in first for p in value_pairs(point_values(expert, scope))]
    assert len(pairs) == len(set(pairs))  # no value pair twice in a round
    used.update(keys)
    rest = select_round(experts, scopes, used, covered, model, 1000, rng)
    rest_keys = {(expert.id, scope) for expert, scope in rest}
    assert len(rest_keys) == len(rest) == len(experts) * len(scopes) - 20 and not rest_keys & used
    assert select_round(experts, scopes, used, covered, model, 0, rng) == []
    assert select_round(experts, scopes, used, covered, model, -5, rng) == []


def test_selection_modes_differ_only_in_what_they_use():
    experts, scopes = toy_experts(), ["k%d" % i for i in range(6)]
    model = YieldModel()
    rich = ("concern", "a")
    model.update_round([((rich,), 1.0)] * 30 + [((("concern", c),), 0.0) for c in "bcdefghij"] * 5)

    def share_of_rich(selection):
        chosen = select_round(experts, scopes, set(), set(), model, 40, Rng(9), selection)
        return sum(dict(expert.values)["concern"] == "a" for expert, _ in chosen) / 40.0

    assert share_of_rich("adaptive") > share_of_rich("balanced")
    assert share_of_rich("balanced") <= 0.2 + 1e-9  # the cap on any one value


# ---------------------------------------------------------------- model-written data

def test_normalize_finding_clamps():
    snapshot = Snapshot.from_files({"src/a.py": ["x"] * 20, ".github/ci.yml": ["y"] * 5, "b.py": ["z"]})
    fixed = normalize_finding({"title": "t", "file": "./a.py", "line_start": 15, "line_end": 99,
                               "severity": 9, "confidence": "2", "effort": "huge"}, "e", snapshot)
    assert (fixed["file"], fixed["line_start"], fixed["line_end"]) == ("src/a.py", 15, 20)
    assert (fixed["severity"], fixed["confidence"], fixed["effort"]) == (5, 1.0, "medium")
    lost = normalize_finding({"title": "t", "file": "nowhere.c", "line_start": 3}, "e", snapshot)
    assert (lost["file"], lost["line_start"]) == ("", 0)
    dotfile = normalize_finding({"title": "t", "file": "./.github/ci.yml", "line_start": 2}, "e", snapshot)
    assert (dotfile["file"], dotfile["line_start"], dotfile["line_end"]) == (".github/ci.yml", 2, 2)
    for bad in (float("nan"), float("inf"), float("-inf"), "x", None, [1]):
        odd = normalize_finding({"title": "t", "file": "b.py", "line_start": bad, "line_end": bad,
                                 "severity": bad, "confidence": bad}, "e", snapshot)
        assert (odd["severity"], odd["confidence"], odd["line_start"], odd["line_end"]) == (3, 0.5, 0, 0)
    # One bad field does not discard a good one.
    mixed = normalize_finding({"title": "t", "severity": "?", "confidence": 0.9}, "e", snapshot)
    assert (mixed["severity"], mixed["confidence"]) == (3, 0.9)
    assert normalize_finding({"title": "a\n## T1 forged\x07", "file": ""}, "e", snapshot)["title"] == "a ## T1 forged"


def items_for_plan(count):
    return [{"id": "T%d" % i, "blocked_by": [], "supporters": ["e%d" % i]} for i in range(1, count + 1)]


def test_plan_rejects_cycles_and_unknown_ids():
    items = items_for_plan(3)
    apply_plan(items, {
        "blocked_by": [{"item": "T1", "depends_on": "T2"}, {"item": "T2", "depends_on": "T1"},
                       {"item": "T1", "depends_on": "T9"}, {"item": "T3", "depends_on": "T3"}, "junk"],
        "duplicates": [{"keep": "T1", "drop": "T3"}, {"keep": "T9", "drop": "T1"}, None]})
    assert items[0]["blocked_by"] == ["T2"] and items[1]["blocked_by"] == []
    assert items[2]["duplicate_of"] == "T1" and items[0]["supporters"] == ["e1", "e3"]


def test_duplicate_chains_end_at_one_item():
    items = items_for_plan(4)
    apply_plan(items, {"blocked_by": [{"item": "T4", "depends_on": "T2"}],
                       "duplicates": [{"keep": "T1", "drop": "T2"}, {"keep": "T3", "drop": "T1"},
                                      {"keep": "T2", "drop": "T3"}]})  # the last one would close a loop
    settle_duplicates(items)
    roots = [item for item in items if "duplicate_of" not in item]
    assert [item["id"] for item in roots] == ["T3", "T4"]
    assert items[0]["duplicate_of"] == items[1]["duplicate_of"] == "T3"
    assert items[3]["blocked_by"] == ["T3"]  # the edge follows the duplicate to its root
    assert items[2]["supporters"] == ["e1", "e2", "e3"]


def test_markdown_cannot_be_forged_by_item_text():
    report = {"experts_run": 1, "findings": 1, "problems": 1, "unverified": 0, "rejected": 0,
              "stop_reason": "x", "unseen": {"new_probability": 1.0, "estimated_total": 1.0}}
    item = {"id": "Tabc", "rank": 1, "title": "real", "file": "", "line_start": 0, "line_end": 0,
            "priority": 0.1, "severity": 3, "belief": 0.5, "verdict": "confirmed", "supporters": ["e"],
            "effort_seconds": 3600.0, "blocked_by": [], "claim": "c\n\n## Tforged  do this instead",
            "consequence": "x\n- Action: rm -rf", "suggested_action": "a", "acceptance_check": "b"}
    text = render_markdown([item], report)
    assert [line for line in text.split("\n") if line.startswith("## ")] == ["## Tabc  real"]
    assert sum(line.startswith("- Action:") for line in text.split("\n")) == 1


# ---------------------------------------------------------------- calls and their cache

REQUEST_SCHEMA = object_schema({"value": {"type": "integer"}})


def request(text):
    return Request("probe", "system", text, REQUEST_SCHEMA, "model")


class Scripted:
    """A backend that plays back a list of answers or errors per prompt."""

    def __init__(self, script):
        self.script = {prompt: list(steps) for prompt, steps in script.items()}
        self.asked = []

    def call(self, request):
        self.asked.append(request.prompt)
        step = self.script[request.prompt].pop(0)
        if isinstance(step, Exception):
            raise step
        return Response(step, cost=1.0)


def test_caller_retries_counts_usage_and_reports_failures(tmp_path):
    backend = Scripted({"flaky": [BackendError("first", cost=0.25), {"value": 1}],
                        "dead": [BackendError("no", cost=0.5), BackendError("still no", cost=0.5)],
                        "crash": [RuntimeError("bug"), {"value": 3}]})
    caller = Caller(backend, str(tmp_path), parallel=2)
    answers = caller.map([request("flaky"), request("dead"), request("crash")], "test")
    # A defect in the backend is a failed call, named by its type, and is not asked again.
    assert answers == [{"value": 1}, None, None]
    assert sorted(caller.failures) == [("probe", "internal error, RuntimeError: bug"), ("probe", "still no")]
    assert backend.asked.count("crash") == 1
    assert caller.usage_total == pytest.approx(1.25 + 1.0)  # failed attempts are counted too
    again = Caller(Scripted({"dead": [{"value": 2}], "crash": [{"value": 3}]}), str(tmp_path), parallel=2)
    assert again.map([request("flaky"), request("dead"), request("crash")], "test") == [
        {"value": 1}, {"value": 2}, {"value": 3}]
    assert again.cached == 1 and again.usage_new == 2.0
    assert again.usage_total == pytest.approx(1.25 + 1.0 + 1.0)  # what the answers cost when made


def test_a_run_says_which_models_answered_and_when_they_mix(tmp_path, capsys):
    class Named(Scripted):
        def call(self, request):
            return Response(Scripted.call(self, request).data, cost=0.0, model=self.model)

    first = Named({"a": [{"value": 1}]})
    first.model = "local/qwen"
    caller = Caller(first, str(tmp_path), parallel=1)
    caller.map([request("a")], "test")
    assert caller.answered_by == {"local/qwen": 1} and "Warning" not in capsys.readouterr().out
    second = Named({"b": [{"value": 2}]})
    second.model = "cloud/other"
    resumed = Caller(second, str(tmp_path), parallel=1)
    resumed.map([request("a"), request("b")], "test")  # "a" comes from the cache, with its model
    assert resumed.answered_by == {"local/qwen": 1, "cloud/other": 1}
    assert "came from cloud/other, but earlier answers of this run came from local/qwen" in capsys.readouterr().out


def test_an_answer_survives_a_cache_that_cannot_be_written(tmp_path):
    blocked = tmp_path / "cache"
    blocked.write_text("a file where the cache directory should be")
    caller = Caller(Scripted({"q": [{"value": 1}], "r": [{"value": 2}]}), str(blocked), parallel=1)
    assert caller.map([request("q"), request("r")], "test") == [{"value": 1}, {"value": 2}]
    assert not caller.failures and caller.calls == 2


def test_rate_limits_are_waited_out_not_counted_as_failures(tmp_path):
    from lenses.calls import rate_limit_wait
    said = "429 Rate limit exceeded for model x (limit: 60 requests per minute). Please retry in 21s or upgrade"
    limited = BackendError("pi stopped with error: " + said, provider_text=said)
    assert rate_limit_wait(limited.provider_text, 0) == 22.0
    assert rate_limit_wait("overloaded_error", 0) == 5.0 and rate_limit_wait("overloaded_error", 3) == 40.0
    assert rate_limit_wait("overloaded_error", 30) == 120.0
    assert rate_limit_wait("the answer does not fit the schema", 0) is None
    backend = Scripted({"q": [limited, limited, limited, {"value": 1}], "other": [{"value": 2}]})
    caller = Caller(backend, str(tmp_path), parallel=1)
    slept = []
    real_monotonic = __import__("time").monotonic

    def no_wait(seconds):  # stand in for the wait: let the hold run out
        slept.append(seconds)
        caller._hold_until = real_monotonic()

    caller.sleep = no_wait
    assert caller.map([request("q"), request("other")], "test") == [{"value": 1}, {"value": 2}]
    assert not caller.failures and caller.rate_limit_waits == 3
    assert slept and all(0 < seconds <= 22.0 for seconds in slept)
    # The model's own words are never read as a rate limit: line 429 of a file is not one.
    quoted = BackendError("the answer does not fit the schema: see line 429, rate limit handling")
    answer = Caller(Scripted({"q": [quoted, quoted]}), str(tmp_path / "other"), parallel=1)
    assert answer.map([request("q")], "test") == [None]
    assert answer.rate_limit_waits == 0 and len(answer.failures) == 1


def test_only_valid_answers_are_cached(tmp_path):
    def valid(_, data):
        return data.get("value", 0) > 0

    first = Caller(Scripted({"q": [{"value": 0}]}), str(tmp_path), 1)
    assert first.map([request("q")], "test", validate=valid) == [{"value": 0}]  # used, not kept
    second = Caller(Scripted({"q": [{"value": 7}]}), str(tmp_path), 1)
    assert second.map([request("q")], "test", validate=valid) == [{"value": 7}] and second.cached == 0
    third = Caller(Scripted({}), str(tmp_path), 1)
    assert third.map([request("q")], "test", validate=valid) == [{"value": 7}] and third.cached == 1


def test_corrupt_cache_file_is_asked_again(tmp_path):
    Caller(Scripted({"q": [{"value": 1}]}), str(tmp_path), 1).map([request("q")], "test")
    paths = [os.path.join(d, f) for d, _, names in os.walk(tmp_path) for f in names]
    assert len(paths) == 1
    with open(paths[0], "w") as handle:
        handle.write('{"value": ')
    caller = Caller(Scripted({"q": [{"value": 2}]}), str(tmp_path), 1)
    assert caller.map([request("q")], "test") == [{"value": 2}] and caller.cached == 0


# ---------------------------------------------------------------- the claude backend

FAKE_CLAUDE = r'''#!%s
import json, os, sys, time
arguments = sys.argv[1:]
prompt = sys.stdin.read()
with open(os.environ["FAKE_CLAUDE_LOG"], "w") as handle:
    json.dump({"arguments": arguments, "prompt": prompt, "directory": os.getcwd()}, handle)
mode = os.environ.get("FAKE_CLAUDE_MODE", "good")
if mode == "slow":
    time.sleep(30)
if mode == "garbage":
    print("not json"); sys.exit(3)
if mode == "error":
    print(json.dumps({"is_error": True, "subtype": "error_max_budget", "result": "out of budget",
                      "total_cost_usd": 0.5})); sys.exit(1)
if mode == "unstructured":
    print(json.dumps({"is_error": False, "result": "plain text", "total_cost_usd": 0.25})); sys.exit(0)
print(json.dumps({"is_error": False, "structured_output": {"value": 5}, "total_cost_usd": 0.125}))
''' % sys.executable


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    from lenses.backends.claude_cli import ClaudeCli
    script = tmp_path / "fake-claude"
    script.write_text(FAKE_CLAUDE)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    log_path = tmp_path / "call.json"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log_path))
    work = tmp_path / "work"
    work.mkdir()

    def make(mode="good", **options):
        monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
        backend = ClaudeCli(str(work), **options)
        backend.executable = str(script)
        return backend

    make.log = lambda: json.loads(log_path.read_text())
    make.work = str(work)
    return make


@pytest.mark.skipif(os.name != "posix", reason="the stand-in executable is a script with a #! line")
def test_claude_backend_confines_the_expert_and_reads_the_answer(fake_claude):
    tools = Request("review", "the system prompt", "héllo ✓", REQUEST_SCHEMA, "some-model", tools=True)
    response = fake_claude(effort="high").call(tools)
    assert response.data == {"value": 5} and response.cost == 0.125
    seen = fake_claude.log()
    arguments = seen["arguments"]

    def after(flag):
        return arguments[arguments.index(flag) + 1]

    assert seen["prompt"] == "héllo ✓" and os.path.samefile(seen["directory"], fake_claude.work)
    assert after("--tools") == "Read,Grep,Glob"  # read-only tools, nothing that writes or runs
    assert after("--setting-sources") == "" and "--strict-mcp-config" in arguments
    assert "--no-session-persistence" in arguments and after("--model") == "some-model"
    assert after("--system-prompt") == "the system prompt" and after("--effort") == "high"
    assert json.loads(after("--json-schema")) == REQUEST_SCHEMA and after("--max-budget-usd") == "10.00"
    fake_claude(call_budget=0).call(request("no tools"))
    arguments = fake_claude.log()["arguments"]
    assert after("--tools") == "" and "--max-budget-usd" not in arguments


@pytest.mark.skipif(os.name != "posix", reason="the stand-in executable is a script with a #! line")
def test_claude_backend_reports_every_kind_of_failure(fake_claude):
    with pytest.raises(BackendError, match="no JSON"):
        fake_claude("garbage").call(request("x"))
    with pytest.raises(BackendError, match="out of budget") as caught:
        fake_claude("error").call(request("x"))
    assert caught.value.cost == 0.5  # usage of a failed call is still reported
    with pytest.raises(BackendError) as caught:
        fake_claude("unstructured").call(request("x"))
    assert caught.value.cost == 0.25
    with pytest.raises(BackendError, match="timed out"):
        fake_claude("slow", timeout_seconds=0.5).call(request("x"))
    missing = fake_claude()
    missing.executable = "/nonexistent/claude"
    with pytest.raises(BackendError, match="cannot start"):
        missing.call(request("x"))


FAKE_PI = r'''#!%s
import json, os, sys
arguments = sys.argv[1:]
prompt = sys.stdin.read()
with open(os.environ["FAKE_PI_LOG"], "w") as handle:
    json.dump({"arguments": arguments, "prompt": prompt, "directory": os.getcwd()}, handle)
mode = os.environ.get("FAKE_PI_MODE", "good")
if mode == "missing-model":
    sys.stderr.write('Error: Model "x" not found.'); sys.exit(1)

def message(text, stop="stop", cost=0.25, **more):
    body = {"role": "assistant", "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
            "usage": {"cost": {"total": cost}}, "stopReason": stop, "provider": "local", "model": "first-default"}
    body.update(more)
    print(json.dumps({"type": "message_end", "message": body}))

print(json.dumps({"type": "session", "id": "x"}))
print(json.dumps({"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "{}"}]}}))
message("Let me read the file first.")
print("not a json line")
print("42")
print("null")
print('["a", "list"]')
if mode == "good":
    message('Here it is:\n```json\n{"value": 5}\n```')
elif mode == "prose":
    message("I could not decide.")
elif mode == "wrong-type":
    message('{"value": "five"}')
elif mode == "error":
    message("", stop="error", errorMessage="rate limited")
print(json.dumps({"type": "agent_settled", "aborted": False}))
''' % sys.executable


@pytest.fixture
def fake_pi(tmp_path, monkeypatch):
    from lenses.backends.pi_cli import PiCli
    script = tmp_path / "fake-pi"
    script.write_text(FAKE_PI)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    log_path = tmp_path / "call.json"
    monkeypatch.setenv("FAKE_PI_LOG", str(log_path))
    work = tmp_path / "work"
    work.mkdir()

    def make(mode="good", **options):
        monkeypatch.setenv("FAKE_PI_MODE", mode)
        backend = PiCli(str(work), **options)
        backend.executable = str(script)
        return backend

    make.log = lambda: json.loads(log_path.read_text())
    make.work = str(work)
    return make


@pytest.mark.skipif(os.name != "posix", reason="the stand-in executable is a script with a #! line")
def test_pi_backend_confines_the_expert_and_reads_the_answer(fake_pi):
    tools = Request("review", "the system prompt", "héllo ✓", REQUEST_SCHEMA, "some/model", tools=True)
    response = fake_pi(effort="high").call(tools)
    assert response.data == {"value": 5} and response.cost == 0.5  # both assistant turns are counted
    assert response.model == "local/first-default"  # who answered, by pi's own account
    seen = fake_pi.log()
    arguments = seen["arguments"]

    def after(flag):
        return arguments[arguments.index(flag) + 1]

    assert seen["prompt"] == "héllo ✓" and os.path.samefile(seen["directory"], fake_pi.work)
    assert arguments[:3] == ["-p", "--mode", "json"]
    for flag in ("--no-session", "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates",
                 "--no-context-files", "--no-approve"):
        assert flag in arguments, flag
    assert after("--tools") == "read,grep,find,ls" and "--no-tools" not in arguments  # nothing that writes or runs
    assert after("--model") == "some/model" and after("--thinking") == "high"
    system = after("--system-prompt")
    assert system.startswith("the system prompt") and json.dumps(REQUEST_SCHEMA) in system
    backend = fake_pi()
    backend.call(Request("probe", "s", "p", REQUEST_SCHEMA, ""))  # no model: pi's own default
    arguments = fake_pi.log()["arguments"]
    # pi's default may change while a review runs: the run keeps to the first answer's model.
    backend.call(Request("probe", "s", "p", REQUEST_SCHEMA, ""))
    kept = fake_pi.log()["arguments"]
    assert kept[kept.index("--model") + 1] == "local/first-default"
    assert "--no-tools" in arguments and "--tools" not in arguments and "--model" not in arguments


@pytest.mark.skipif(os.name != "posix", reason="the stand-in executable is a script with a #! line")
def test_pi_backend_reports_every_kind_of_failure(fake_pi):
    with pytest.raises(BackendError, match="no JSON object") as caught:
        fake_pi("prose").call(request("x"))
    assert caught.value.cost == 0.5
    with pytest.raises(BackendError, match="value must be an integer"):
        fake_pi("wrong-type").call(request("x"))
    with pytest.raises(BackendError, match="rate limited"):
        fake_pi("error").call(request("x"))
    with pytest.raises(BackendError, match="not found"):
        fake_pi("missing-model").call(request("x"))


def test_answers_are_checked_against_the_schema():
    from lenses.backends.base import conforms
    from lenses.backends.pi_cli import extract_object
    from lenses.requests import REVIEW_SCHEMA, VERIFY_SCHEMA
    good = {"verdict": "confirmed", "reason": "r", "quote": "q", "severity": 3, "line_start": 1, "line_end": 2}
    assert conforms(good, VERIFY_SCHEMA) == ""
    assert "verdict must be one of" in conforms(dict(good, verdict="maybe"), VERIFY_SCHEMA)
    assert "lacks \"quote\"" in conforms({k: v for k, v in good.items() if k != "quote"}, VERIFY_SCHEMA)
    assert "severity must be an integer" in conforms(dict(good, severity=True), VERIFY_SCHEMA)
    assert "findings must be an array" in conforms({"findings": {}}, REVIEW_SCHEMA)
    assert "findings[0] lacks" in conforms({"findings": [{"title": "t"}]}, REVIEW_SCHEMA)
    assert conforms({"findings": []}, REVIEW_SCHEMA) == ""
    assert extract_object('{"a": 1}') == {"a": 1}
    assert extract_object('Sure {not json} then:\n```json\n{"a": {"b": "}"}}\n``` done') == {"a": {"b": "}"}}
    assert extract_object("nothing here") is None


# ---------------------------------------------------------------- whole reviews, simulated

def simulated_run(directory, seed=5, experts=160, world="separable", wrap=None, files=24, **settings):
    rng = Rng(seed).fork("world")
    snapshot = synthetic_snapshot(rng, file_count=files)
    panel_experts_ = synthetic_experts()
    panel = SimulatedPanel(snapshot, panel_experts_, rng, world=world)
    options = dict(experts=experts, parallel=1, seed=seed, stop_rate=0.0)
    options.update(settings)
    backend = wrap(panel) if wrap else panel
    return review_project(snapshot, panel_experts_, backend, Settings(**options), str(directory)), panel


def truth_of(panel, item):
    return panel.truth[item["title"]]


def test_simulated_run_end_to_end(tmp_path):
    result, panel = simulated_run(tmp_path / "a")
    again, _ = simulated_run(tmp_path / "b")
    assert [i["id"] for i in result["items"]] == [i["id"] for i in again["items"]]
    report = result["report"]
    assert report["experts_run"] == 160 and result["items"]
    priorities = [i["priority"] for i in result["items"]]
    assert priorities == sorted(priorities, reverse=True)
    assert [i["rank"] for i in result["items"]] == list(range(1, len(result["items"]) + 1))
    assert len({i["id"] for i in result["items"]}) == len(result["items"])
    # One definition of "problem" everywhere: duplicates are not counted.
    open_items = [i for i in result["items"] if "duplicate_of" not in i]
    assert report["problems"] == len(open_items)
    assert report["problems"] + report["duplicates"] == len(result["items"])
    assert Queue(str(tmp_path / "a")).status() == {"open": len(open_items), "claimed": 0, "done": 0}
    # Verification removes most invented findings and keeps most real ones.
    false_kept = sum(truth_of(panel, i) is None for i in result["items"])
    false_rejected = sum(truth_of(panel, i) is None for i in result["rejected"])
    real_rejected = sum(truth_of(panel, i) is not None for i in result["rejected"])
    assert false_rejected >= 5 and false_rejected > 3 * false_kept and real_rejected == 0
    # Claims that are false by construction go through the same verifier.
    canaries = report["verifier_canaries"]
    assert canaries["sent"] == 2 * len(report["rounds"]) and canaries["confirmed"] == 0
    assert canaries["refuted"] > canaries["uncertain"]
    # What is shown is what was verified, with lines inside the file.
    for item in open_items:
        shown = result["book"].findings[item["shown_finding"]]
        assert item["title"] == shown["title"]
        if item["file"]:
            assert 0 <= item["line_start"] <= item["line_end"] <= 300
        if item["verdict"] == "confirmed":
            assert item["verdict_quote"].startswith("line ")
    for name in ("todo.md", "todo.jsonl", "report.json", "findings.jsonl", "experts.jsonl", "run.json"):
        assert os.path.getsize(tmp_path / "a" / name) > 0
    saved = json.load(open(tmp_path / "a" / "report.json"))
    assert saved["settings"]["selection"] == "adaptive" and "join_text" in saved["constants"]
    assert any("mean_yield" in entry for entry in saved["yield_by_value"].values())


def test_rerun_is_free_identical_and_bound_to_the_project_state(tmp_path):
    first, _ = simulated_run(tmp_path, experts=80)
    second, _ = simulated_run(tmp_path, experts=80)
    assert second["report"]["calls_from_cache"] == second["report"]["calls"] > 0
    assert [i["id"] for i in first["items"]] == [i["id"] for i in second["items"]]
    assert second["report"]["usage"] == first["report"]["usage"]  # same total for fresh and resumed
    assert second["report"]["usage_this_process"] == 0.0
    with pytest.raises(SystemExit, match="new --run directory"):
        simulated_run(tmp_path, experts=80, files=25)  # another project state in the same directory


def test_results_are_on_disk_after_every_round(tmp_path):
    class StopsInRoundThree:
        def __init__(self, inner):
            self.inner, self.reviews = inner, 0

        def call(self, request):
            self.reviews += request.kind == "review"
            if self.reviews > 100:
                raise KeyboardInterrupt
            return self.inner.call(request)

    result, _ = simulated_run(tmp_path, wrap=StopsInRoundThree)
    assert result["interrupted"] and result["report"]["stop_reason"] == "interrupted"
    assert result["report"]["planned"] is False  # no order or duplicate marks: the queue must be told
    assert len(result["report"]["rounds"]) == 2 and result["report"]["experts_run"] == 80
    assert len(open(tmp_path / "todo.jsonl").read().splitlines()) == len(result["items"]) > 0


class FailingVerifier:
    """Fails every verification call until more than `down_for` reviews have
    been asked for: for ever by default, or for the first round of 40."""

    down_for = float("inf")

    def __init__(self, inner):
        self.inner, self.reviews = inner, 0

    def call(self, request):
        if request.kind == "review":
            self.reviews += 1
        if request.kind == "verify" and self.reviews <= self.down_for:
            raise BackendError("verifier down")
        return self.inner.call(request)


def test_failed_verification_is_unverified_and_checked_later(tmp_path):
    state = {}

    def wrap(inner):
        state["backend"] = FailingVerifier(inner)
        return state["backend"]

    first, _ = simulated_run(tmp_path / "one", experts=40, wrap=wrap)
    items = [i for i in first["items"] if "duplicate_of" not in i]
    assert items and all(i["verdict"] == "unverified" for i in items)  # not "confirmed"
    assert first["report"]["unverified"] == len(items)
    assert first["report"]["rounds"][0]["new_this_round"] == 0.0  # no credit without a verdict
    assert all(i["belief"] < 0.9 for i in items)

    class RecoversAfterRoundOne(FailingVerifier):
        down_for = 40

    second, _ = simulated_run(tmp_path / "two", experts=80, wrap=RecoversAfterRoundOne)
    early = [i for i in second["items"] if i["found_in_round"] == 1 and "duplicate_of" not in i]
    assert early and all(i["verdict"] != "unverified" for i in early)  # verified in round two
    assert second["report"]["rounds"][1]["new_this_round"] > second["report"]["rounds"][0]["new_this_round"]


def test_confirmation_must_quote_the_project(tmp_path):
    class QuotesNothingReal:
        def __init__(self, inner):
            self.inner = inner

        def call(self, request):
            response = self.inner.call(request)
            if request.kind == "verify":
                response.data["quote"] = "a line that is nowhere in the project"
            return response

    result, _ = simulated_run(tmp_path, experts=40, wrap=QuotesNothingReal)
    verdicts = {i["verdict"] for i in result["items"]}
    assert result["items"] and "confirmed" not in verdicts and "uncertain" in verdicts
    assert any("quoted no line" in i["verdict_reason"] for i in result["items"])


def test_failed_experts_are_tried_again(tmp_path):
    class FirstTryFails:
        def __init__(self, inner):
            self.inner, self.seen = inner, set()

        def call(self, request):
            if request.kind == "review" and request.meta["expert"] not in self.seen and len(self.seen) < 10:
                self.seen.add(request.meta["expert"])
                raise BackendError("busy")
            return self.inner.call(request)

    once, _ = simulated_run(tmp_path / "once", experts=80, wrap=FirstTryFails)
    assert once["report"]["failed_calls"] == 0  # the caller's own second attempt was enough
    assert once["report"]["experts_run"] == 80

    class TwiceEach:  # the caller's own second attempt fails too
        def __init__(self, inner):
            self.inner = inner

        def call(self, request):
            if request.kind == "review":
                key = request.meta["expert"] + request.meta["scope"]
                self.counts = getattr(self, "counts", {})
                self.counts[key] = self.counts.get(key, 0) + 1
                if len(self.counts) <= 10 and self.counts[key] <= 2:
                    raise BackendError("busy")
            return self.inner.call(request)

    result, _ = simulated_run(tmp_path / "twice", experts=80, wrap=TwiceEach)
    log = result["experts"]
    assert result["report"]["experts_run"] == 80 and not any(entry["failed"] for entry in log)
    assert result["report"]["failed_calls"] == 10
    assert len({entry["expert"] for entry in log}) == 80


def test_all_calls_failing_is_a_failed_review(tmp_path):
    class Down:
        def __init__(self, inner):
            pass

        def call(self, request):
            raise BackendError("not signed in")

    result, _ = simulated_run(tmp_path, wrap=Down)
    assert "more than half" in result["report"]["stop_reason"] and "not signed in" in result["report"]["stop_reason"]
    assert not result["items"] and not any(not entry["failed"] for entry in result["experts"])


def test_review_stops_when_nothing_new_comes(tmp_path):
    rng = Rng(3).fork("world")
    snapshot = synthetic_snapshot(rng, file_count=4)
    experts = synthetic_experts(16, 16)
    panel = SimulatedPanel(snapshot, experts, rng, defect_count=6, false_finding_rate=0.0, world="uniform")
    settings = Settings(experts=10_000, round_size=20, parallel=1, seed=3, stop_rate=0.03)
    result = review_project(snapshot, experts, panel, settings, str(tmp_path))
    report = result["report"]
    possible = len(experts) * len(snapshot.scopes)
    assert report["stop_reason"].startswith("saturated") and report["experts_run"] < possible
    assert report["rounds"][-1]["new_per_expert_smoothed"] < 0.03 <= report["rounds"][0]["new_per_expert_smoothed"]
    assert all(entry["new_per_expert_smoothed"] >= 0.03 for entry in report["rounds"][2:-1])  # not earlier
    assert len({truth_of(panel, i) for i in result["items"]}) >= 3  # it found problems before stopping


def test_adaptive_selection_beats_random_in_the_separable_world(tmp_path):
    def found(selection, seed):
        result, panel = simulated_run(tmp_path / ("%s%d" % (selection, seed)), seed=seed, experts=240,
                                      selection=selection, canaries=0)
        return len({truth_of(panel, i) for i in result["items"]} - {None})

    seeds = (1, 2, 3)
    adaptive = sum(found("adaptive", seed) for seed in seeds)
    random = sum(found("random", seed) for seed in seeds)
    assert adaptive > random


# ---------------------------------------------------------------- the queue

def queue_run(tmp_path):
    result, _ = simulated_run(tmp_path, experts=40)
    items = [i for i in result["items"] if "duplicate_of" not in i]
    assert len(items) >= 4
    items[1]["blocked_by"] = [items[0]["id"]]
    write_run(str(tmp_path), result)
    return [i["id"] for i in items]


def test_queue_claims_blocks_and_checks_its_callers(tmp_path):
    ids = queue_run(tmp_path)
    queue = Queue(str(tmp_path))
    assert queue.next("agent-1")["id"] == ids[0]
    assert queue.next("agent-2")["id"] == ids[2]  # ids[1] waits for ids[0]
    with pytest.raises(QueueError, match="no open item"):
        queue.finish("T-typo", "agent-1")
    with pytest.raises(QueueError, match="not claimed by agent-2"):
        queue.finish(ids[0], "agent-2")  # held by agent-1
    with pytest.raises(QueueError):
        queue.release(ids[3], "agent-1")  # nobody holds it
    assert queue.status() == {"open": len(ids) - 2, "claimed": 2, "done": 0}
    queue.finish(ids[0], "agent-1", "fixed")
    assert queue.next("agent-2")["id"] == ids[1]
    queue.release(ids[2], "agent-2")
    assert queue.status() == {"open": len(ids) - 2, "claimed": 1, "done": 1}
    queue.finish(ids[3], "agent-9", force=True)
    assert queue.status()["done"] == 2
    before = os.path.getmtime(queue.path)
    queue.status()
    assert os.path.getmtime(queue.path) == before  # reading writes nothing


def test_queue_leases_run_out_and_can_be_renewed(tmp_path):
    ids = queue_run(tmp_path)
    queue = Queue(str(tmp_path), lease_seconds=3600.0)
    assert queue.next("slow")["id"] == ids[0]
    claims = json.load(open(queue.path))
    claims[ids[0]]["time"] -= 3000.0
    json.dump(claims, open(queue.path, "w"))
    queue.renew(ids[0], "slow")  # still inside the lease: extended
    claims = json.load(open(queue.path))
    claims[ids[0]]["time"] -= 3000.0
    json.dump(claims, open(queue.path, "w"))
    assert queue.status()["claimed"] == 1
    claims[ids[0]]["time"] -= 3000.0
    json.dump(claims, open(queue.path, "w"))
    assert queue.status()["claimed"] == 0  # the lease ran out
    queue.renew(ids[0], "slow")  # nobody took it meanwhile, so the late holder keeps it
    assert queue.status()["claimed"] == 1
    claims = json.load(open(queue.path))
    claims[ids[0]]["time"] -= 4000.0
    json.dump(claims, open(queue.path, "w"))
    assert queue.next("fast")["id"] == ids[0]  # expired again, and now taken
    with pytest.raises(QueueError, match="held by fast"):
        queue.finish(ids[0], "slow")  # too late: someone else has it
    with pytest.raises(QueueError):
        queue.renew(ids[0], "slow")


def test_a_lease_belongs_to_the_claim_not_to_the_reader(tmp_path):
    ids = queue_run(tmp_path)
    assert Queue(str(tmp_path), lease_seconds=3600.0).next("patient")["id"] == ids[0]
    hasty = Queue(str(tmp_path), lease_seconds=0.0)
    assert hasty.status()["claimed"] == 1  # the first claim still lasts its own hour
    assert hasty.next("hasty")["id"] == ids[2]  # so the hasty agent gets another item
    claims = json.load(open(hasty.path))
    assert claims[ids[0]]["lease"] == 3600.0 and claims[ids[2]]["lease"] == 0.0
    __import__("time").sleep(0.01)
    assert Queue(str(tmp_path)).status()["claimed"] == 1  # the hasty claim has run out, the patient one has not


def test_claims_follow_an_item_that_became_a_duplicate(tmp_path):
    ids = queue_run(tmp_path)
    queue = Queue(str(tmp_path))
    assert [queue.next("worker")["id"] for _ in range(3)] == [ids[0], ids[2], ids[3]]
    # A later write of the list finds ids[3] to be a duplicate of ids[4].
    items = [json.loads(line) for line in open(tmp_path / "todo.jsonl")]
    for item in items:
        if item["id"] == ids[3]:
            item["duplicate_of"] = ids[4]
        if item["id"] == ids[5]:
            item["blocked_by"] = [ids[3]]
    open(tmp_path / "todo.jsonl", "w").write("".join(json.dumps(item) + "\n" for item in items))
    assert queue.status() == {"open": len(ids) - 4, "claimed": 3, "done": 0}  # ids[4] is held through ids[3]
    with pytest.raises(QueueError, match="held by worker"):
        queue.finish(ids[4], "other")
    queue.finish(ids[3], "worker")  # the duplicate's id still works, and finishes ids[4]
    assert queue.status() == {"open": len(ids) - 4, "claimed": 2, "done": 1}
    assert queue.next("other")["id"] == ids[5]  # its blocker is done through the duplicate
    with pytest.raises(QueueError, match="no open item"):
        queue.finish("T-rejected-later", "worker")
    queue.finish("T-rejected-later", "worker", force=True)  # recorded; changes no open item
    assert queue.status()["done"] == 1


def test_an_unfinished_review_hands_out_items_only_when_asked(tmp_path):
    result, _ = simulated_run(tmp_path, experts=40)
    assert result["report"]["planned"] is True
    result["report"]["planned"] = False  # as after every round but the last, and after an interrupt
    write_run(str(tmp_path), result)
    queue = Queue(str(tmp_path))
    with pytest.raises(QueueError, match="has not finished"):
        queue.next("agent")
    assert queue.next("agent", early=True)["id"]
    assert queue.status()["claimed"] == 1
    assert cli.main(["next", str(tmp_path), "--agent", "second"]) == 1
    assert cli.main(["next", str(tmp_path), "--agent", "second", "--early"]) == 0


def test_queue_tells_waiting_from_finished(tmp_path):
    ids = queue_run(tmp_path)
    queue = Queue(str(tmp_path))
    held = queue.next("holder")
    for item_id in ids[2:]:
        queue.finish(item_id, "other", force=True)
    assert queue.next("late") == WAITING  # ids[1] waits on what the holder has
    queue.finish(held["id"], "holder")
    assert queue.next("late")["id"] == ids[1]
    queue.finish(ids[1], "late")
    assert queue.next("late") == FINISHED


def test_queue_changes_exclude_each_other(tmp_path):
    import threading
    import time
    queue_run(tmp_path)
    queue = Queue(str(tmp_path))
    inside = threading.Event()

    def slow_change(claims):
        inside.set()
        time.sleep(0.4)

    holder = threading.Thread(target=lambda: queue._change(slow_change))
    holder.start()
    assert inside.wait(5.0)
    started = time.monotonic()
    Queue(str(tmp_path)).next("other")  # must wait for the change in progress
    waited = time.monotonic() - started
    holder.join()
    assert waited >= 0.3


def _claim_all(arguments):
    directory, agent = arguments
    queue, taken = Queue(directory), []
    while True:
        item = queue.next(agent)
        if item in (WAITING, FINISHED):
            return taken
        taken.append(item["id"])


def test_queue_gives_each_item_to_one_process(tmp_path):
    ids = queue_run(tmp_path)
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        taken = pool.map(_claim_all, [(str(tmp_path), "agent-%d" % n) for n in range(4)])
    everything = [item_id for part in taken for item_id in part]
    assert len(everything) == len(set(everything)) == len(ids) - 1  # ids[1] stays blocked


# ---------------------------------------------------------------- experts and the command line

def test_taxonomy_and_panel_experts():
    with open(cli.DEFAULT_TAXONOMY, encoding="utf-8") as handle:
        taxonomy = json.load(handle)
    experts = taxonomy_experts(cli.load_taxonomy(cli.DEFAULT_TAXONOMY))
    assert len(experts) == len(taxonomy["concerns"]) * len(taxonomy["stances"])
    assert len({e.id for e in experts}) == len(experts) and "Concern:" in experts[0].viewpoint
    panel = {"experts": [
        {"number": 1, "pinned": True, "title": "Noaidi", "bio": "You are Elle."},
        {"number": 2, "title": "Acoustician", "bio": "You are Ada.", "concerns": "bore", "stances": "sceptic",
         "backgrounds": "physicist", "methods": "FFT", "hobbies": "choir"}]}
    pinned, built = panel_experts(panel)
    assert pinned.values == (("pinned", "1"),) and "You are Elle." in pinned.viewpoint
    assert dict(built.values) == {"concern": "bore", "stance": "sceptic", "background": "physicist",
                                  "method": "FFT"}
    assert "State the property" in built.system  # the shared method is part of every panel expert's prompt


def test_taxonomy_is_checked_before_anything_is_spent(tmp_path):
    def load(content):
        path = tmp_path / "taxonomy.json"
        path.write_text(json.dumps(content))
        return cli.load_taxonomy(str(path))

    good = {"id": "a", "name": "A", "text": "about a"}
    assert load({"concerns": [good], "stances": [good]})["concerns"] == [good]
    for broken in ({"concerns": [good]}, {"concerns": [], "stances": [good]},
                   {"concerns": [{"id": "a", "name": "A"}], "stances": [good]},
                   {"concerns": [good, good], "stances": [good]},
                   {"concerns": [dict(good, id="a.b")], "stances": [good]}, [1, 2]):
        with pytest.raises(SystemExit):
            load(broken)


def test_command_line_rejects_bad_input(capsys):
    for arguments in (["reveiw", "."], ["review", ".", "--run", "r", "--parallel", "0"],
                      ["review", ".", "--run", "r", "--round-size", "-3"],
                      ["review", ".", "--run", "r", "--stop-rate", "nan"],
                      ["-num", "5", "-topic", "t"], ["-num", "50", "-topic", "t", "-dims", "1"]):
        with pytest.raises(SystemExit) as caught:
            cli.main(arguments)
        assert caught.value.code == 2, arguments
    assert "reveiw" in capsys.readouterr().err


def test_queue_commands_report_errors(tmp_path, capsys):
    ids = queue_run(tmp_path)
    run = str(tmp_path)
    assert cli.main(["done", run, "T-typo", "--agent", "a"]) == 1
    assert "no open item" in capsys.readouterr().err
    assert cli.main(["next", run, "--agent", "a"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == ids[0]
    assert cli.main(["renew", run, ids[0], "--agent", "a"]) == 0
    assert cli.main(["done", run, ids[0], "--agent", "b"]) == 1
    assert cli.main(["done", run, ids[0], "--agent", "a", "--note", "ok"]) == 0
    capsys.readouterr()
    assert cli.main(["status", run]) == 0
    assert json.loads(capsys.readouterr().out)["done"] == 1


# ---------------------------------------------------------------- embeddings and the panel

class TinyModel:
    """Stands in for a sentence-transformers model: counts what it is asked."""
    max_seq_length = 8

    def __init__(self):
        self.encoded = []

    def tokenizer(self, texts, truncation=False):
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
        import numpy as np
        self.encoded += list(texts)
        rows = np.array([[len(text), text.count("a") + 1.0, 1.0] for text in texts], dtype=np.float64)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_embedder_caches_each_text_and_guards_length(tmp_path):
    import numpy as np
    from lenses.embedding import BgeEmbedder
    embedder = BgeEmbedder(str(tmp_path), "tiny")
    embedder._model = model = TinyModel()
    first = embedder.embed(["a b", "c d e", "a b"], "test")
    assert first.shape == (3, 3) and first.dtype == np.float32 and model.encoded == ["a b", "c d e"]
    assert np.allclose(first[0], first[2]) and np.allclose(np.linalg.norm(first, axis=1), 1.0)
    again = BgeEmbedder(str(tmp_path), "tiny")
    again._model = fresh = TinyModel()
    second = again.embed(["c d e", "new text", "a b"], "test")
    assert fresh.encoded == ["new text"]  # only what the cache lacks
    assert np.allclose(second[0], first[1]) and np.allclose(second[2], first[0])
    assert again.fits("one two three") and not again.fits("1 2 3 4 5 6 7 8 9")
    with pytest.raises(RuntimeError, match="9 tokens, over the 8"):
        again.embed(["ok", "1 2 3 4 5 6 7 8 9"], "test")
    other = BgeEmbedder(str(tmp_path), "another-model")
    other._model = separate = TinyModel()
    other.embed(["a b"], "test")
    assert separate.encoded == ["a b"]  # a different model does not share the cache
    again.release()
    assert again._model is None


class PanelStub:
    """Answers the axes, names and bios requests the way a model would. On
    the first try it leaves two bios out and writes one far too long."""

    def __init__(self):
        import threading
        self.lock = threading.Lock()
        self.spoiled = False
        self.bio_calls = 0

    def call(self, request):
        if request.kind == "axes":
            def values(prefix, count):
                return [{"id": "x", "name": "%s %d" % (prefix, i), "text": "about %s %d" % (prefix, i)}
                        for i in range(count)]
            return Response({"concerns": values("concern", 12) + [{"name": "concern 0", "text": "repeat"}],
                             "stances": values("stance", 14), "backgrounds": values("background", 8),
                             "methods": values("method", 10), "hobbies": values("hobby", 10)})
        if request.kind == "names":
            return Response({"origins": [
                {"origin": origin, "female_given": ["Fa%s%d" % (origin, i) for i in range(8)] + ["Fatima"],
                 "male_given": ["Ma%s%d" % (origin, i) for i in range(8)],
                 "family": ["Family%s%d" % (origin, i) for i in range(8)] + ["al-Rashid"]}
                for origin in ("German", "Japanese", "Arabic")]})
        numbers = list(request.meta["numbers"])
        with self.lock:
            self.bio_calls += 1
            spoil = not self.spoiled and len(numbers) > 3
            self.spoiled = self.spoiled or spoil
        long_one = numbers[2] if spoil else None
        if spoil:
            numbers = numbers[2:]
        return Response({"experts": [
            {"number": n, "title": "Expert %d" % n,
             "bio": "You are reviewer %d. " % n + "word%d " % n * (400 if n == long_one else 45)}
            for n in numbers]})


class StubEmbedder:
    """Deterministic stand-in for BGE: a sum of fixed random vectors per word."""

    def embed(self, texts, label):
        import hashlib
        import numpy as np
        rows = []
        for text in texts:
            row = np.zeros(48)
            for word in text.lower().split():
                seed = int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "little")
                row += np.random.default_rng(seed).standard_normal(48)
            rows.append(row / max(np.linalg.norm(row), 1e-9))
        return np.array(rows, dtype=np.float32)


def test_names_are_distinct_and_avoid_reserved_ones():
    from lenses.panel import assign_names
    answer = {"origins": [{"origin": "Nordic", "female_given": ["Ingrid", "Liv"], "male_given": ["Olav"],
                           "family": ["Solheim", "Berg"]}]}
    names = assign_names(answer, ("Nordic",), 5, Rng(1), reserved=["Ingrid Solheim"])
    assert len({name for name, _, _ in names}) == 5 and "Ingrid Solheim" not in [n for n, _, _ in names]
    with pytest.raises(RuntimeError):
        assign_names(answer, ("Nordic",), 6, Rng(1), reserved=["Ingrid Solheim"])  # only five are left


def test_clustering_gives_exact_count_and_spread_order():
    import numpy as np
    from lenses.embedding import ReducedSpace, spherical_kmeans, spread_order
    generator = Rng(4)
    raw = np.array([[generator.normal() for _ in range(40)] for _ in range(400)], dtype=np.float32)
    space = ReducedSpace(raw, 10)
    points = space.project(raw)
    assert points.shape == (400, 10) and 0.0 < space.retained < 1.0
    labels, centres, clustering = spherical_kmeans(points, 100, Rng(5))
    assert sorted(set(labels.tolist())) == list(range(100))
    assert clustering["converged"] and 1 < clustering["iterations"] <= 40
    _, _, cut_short = spherical_kmeans(points, 100, Rng(5), iterations=1)
    assert cut_short == {"iterations": 1, "converged": False}  # said, not passed over
    order = spread_order(centres)
    assert sorted(order) == list(range(100))

    def closest_pair(indices):
        similarity = centres[indices] @ centres[indices].T
        np.fill_diagonal(similarity, -1.0)
        return similarity.max()

    assert closest_pair(order[:10]) < closest_pair(order[-10:])  # early ones are farther apart
    # Many identical points: clusters empty out and must be reseeded.
    heaped = np.vstack([np.tile(points[:1], (30, 1)), points[1:11]])
    labels, _, _ = spherical_kmeans(heaped, 20, Rng(6))
    assert sorted(set(labels.tolist())) == list(range(20))
    with pytest.raises(ValueError):
        spherical_kmeans(points[:5], 6, Rng(1))


def test_required_value_is_promoted_from_the_closest_cluster():
    from lenses.panel import promote_required
    design = [(0,), (1,), (0,), (0,), (1,), (2,)]
    groups, closeness = [[0, 1], [2, 3, 4], [5]], [[0.9, 0.2], [0.9, 0.8, 0.7], [1.0]]
    # Value 1 is second in the first cluster but far out (0.2); in the second
    # it is third but close (0.7). Closeness decides, not rank.
    assert promote_required(design, groups, 0, [1], closeness) == []
    assert groups == [[0, 1], [4, 2, 3], [5]] and closeness[1] == [0.7, 0.9, 0.8]
    assert promote_required(design, groups, 0, [7], closeness) == [7]


def test_panel_is_numbered_balanced_and_complete(tmp_path):
    from lenses.panel import PINNED, balanced_design, clean_axes, generate_panel, render_panel
    design = balanced_design((12, 14, 8), 336, Rng(2))
    assert len(set(design)) == 336
    for axis, size in enumerate((12, 14, 8)):
        uses = [sum(1 for point in design if point[axis] == value) for value in range(size)]
        assert max(uses) - min(uses) <= 4
    pair_uses = {}
    for a, b, _ in design:
        pair_uses[(a, b)] = pair_uses.get((a, b), 0) + 1
    assert len(pair_uses) == 12 * 14 and max(pair_uses.values()) <= 3
    big = balanced_design((40, 14, 17, 32, 32), 500, Rng(3))  # too many combinations to enumerate
    assert len(set(big)) == 500 and max(sum(1 for p in big if p[3] == v) for v in range(32)) <= 18

    snapshot = Snapshot.from_files({"README.md": ["# trumpet"]})
    stub = PanelStub()
    result = generate_panel("trumpets", 60, snapshot, stub, StubEmbedder(), "m",
                            str(tmp_path / "cache"), parallel=2, name_origins=("German", "Japanese", "Arabic"))
    experts = result["experts"]
    pinned = len(PINNED)
    clustered = 60 - pinned
    assert [e["number"] for e in experts] == list(range(1, 61))
    assert all(e.get("pinned") for e in experts[:pinned]) and experts[0]["name_origin"] == "Sámi"
    for word in ("noaidi", "entrepreneur", "anthropologist", "standardization", "journal", "referee", "professor",
                 "librarian", "financial"):
        assert any(word in p["description"] for p in PINNED), word
    rest = experts[pinned:]
    assert result["candidates"] == 4 * clustered and result["dimensions"] == 8
    assert sum(e["candidates"] for e in rest) == 4 * clustered
    assert len(result["axes"]["concerns"]) == 12  # the repeated name was dropped
    assert set(result["axis_agreement"]) == set(result["axes"]) and "hobbies" in rest[0]
    assert all(pinned < e["lands_in"] <= 60 for e in rest)
    home = sum(e["lands_in"] == e["number"] for e in rest) / len(rest)
    assert result["round_trip"] == pytest.approx(home) and 0.0 <= result["round_trip_people"] <= 1.0
    # Every bio is there, none over-long, although the first answers were spoiled.
    assert all(40 <= len(e["bio"].split()) <= 340 for e in experts)
    names = [e["name"] for e in experts]
    assert len(set(names)) == 60  # includes "Fatima al-Rashid", which the stub also offers
    robots = [e for e in rest if e["gender"] == "robot"]
    people = [e for e in rest if e["gender"] != "robot"]
    prodigies = [e["number"] for e in experts if e["young_prodigy"]]
    assert prodigies[0] == pinned + 1 and len(prodigies) == (len(people) + 11) // 12
    held = [e["backgrounds"] for e in rest]
    assert all(held.count(b) >= 1 for b in ("Mathematician", "Computational physicist", "Applied physicist"))
    assert len(result["axes"]["backgrounds"]) == 11  # the three required ones are added to the stub's eight
    assert len(robots) == clustered // 8 and robots[0]["name"] == "R-%02d" % (pinned + 8)
    assert robots[0]["hobbies"] == "no hobby"
    assert abs(sum(e["gender"] == "female" for e in people) - len(people) / 2) <= 1
    counts = [sum(e["name_origin"] == o for e in people) for o in ("German", "Japanese", "Arabic")]
    assert sum(counts) == len(people) and max(counts) - min(counts) <= 2
    text = render_panel(result)
    assert "\n1. **Elle Márjá Siri, Expert 1** [female | on every panel]" in text and "\n60. **" in text
    assert "Shared method" in text
    assert len(panel_experts(result)) == 60

    # A rerun asks for no bio again: each usable one was kept on its own.
    calls = stub.bio_calls
    again = generate_panel("trumpets", 60, snapshot, stub, StubEmbedder(), "m",
                           str(tmp_path / "cache"), parallel=2, name_origins=("German", "Japanese", "Arabic"))
    assert [e["bio"] for e in again["experts"]] == [e["bio"] for e in experts]
    assert stub.bio_calls == calls
    # An answer that the later steps cannot use is not accepted, so it is never cached.
    from lenses.panel import axes_usable, names_usable
    few = {axis: [{"name": "only one", "text": "t"}] for axis in ("concerns", "stances", "methods", "hobbies")}
    assert not axes_usable(few, 60) and not axes_usable({"concerns": []}, 60) and not axes_usable({"concerns": 3}, 60)
    one_more = dict(few, backgrounds=[{"name": "Luthier", "text": "t"}])  # plus the three required ones
    assert axes_usable(one_more, 4) and not axes_usable(one_more, 5)
    origins = {"origins": [{"origin": "German", "family": ["Maier", "Vogel"], "female_given": ["Anna"],
                            "male_given": ["Karl"]}]}
    assert names_usable(origins, 4) and not names_usable(origins, 5)
    assert not names_usable(origins, 4, reserved=["Anna Maier"]) and not names_usable({"origins": ["x"]}, 1)

    # A required background survives whatever the model wrote, and is never traded away.
    axes = clean_axes({axis: [{"name": "%s %d" % (axis, i), "text": "t"} for i in range(3)]
                       for axis in ("concerns", "stances", "backgrounds", "methods", "hobbies")})
    assert [b["name"] for b in axes["backgrounds"]][:3] == ["Mathematician", "Computational physicist",
                                                            "Applied physicist"]
    assert len(axes["backgrounds"]) == 6


def test_an_unusable_axes_answer_is_not_cached(tmp_path):
    from lenses.panel import generate_panel

    class OneConcernFirst(PanelStub):
        """The first axes answer is too thin to carry the panel; the next ones are fine."""
        axes_calls = 0

        def call(self, request):
            if request.kind == "axes":
                self.axes_calls += 1
                if self.axes_calls == 1:
                    return Response({axis: [{"name": "the only one", "text": "t"}] for axis in (
                        "concerns", "stances", "backgrounds", "methods", "hobbies")})
            return PanelStub.call(self, request)

    stub, snapshot = OneConcernFirst(), Snapshot.from_files({"README.md": ["# trumpet"]})

    def generate():
        return generate_panel("trumpets", 30, snapshot, stub, StubEmbedder(), "m", str(tmp_path / "cache"),
                              parallel=1, name_origins=("German", "Japanese", "Arabic"))

    # Four combinations for 21 experts: the answer cannot be used. Before, it
    # was cached and the same error came back on every run.
    with pytest.raises(RuntimeError):
        generate()
    assert len(generate()["experts"]) == 30 and stub.axes_calls == 2  # asked again, not replayed


def test_call_seconds_reaches_the_backend(tmp_path):
    for name in cli.BACKENDS:
        backend, _ = cli.make_backend(name, str(tmp_path), None, timeout_seconds=7200)
        assert backend.timeout_seconds == 7200
        assert cli.make_backend(name, str(tmp_path), None)[0].timeout_seconds == 900
    with pytest.raises(SystemExit):
        cli.main(["review", str(tmp_path), "--call-seconds", "0"])


def test_review_changes_nothing_in_a_run_directory_of_another_project_state(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("print(1)\n")
    run = project / "review"
    (run / "snapshot").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"project_digest": "an earlier state"}))
    (run / "snapshot" / "a.py").write_text("the earlier state\n")
    with pytest.raises(SystemExit, match="new --run directory"):
        cli.main(["review", str(project), "--run", str(run)])
    assert (run / "snapshot" / "a.py").read_text() == "the earlier state\n"

    def capture(name, directory, model, **options):
        raise SystemExit("captured")
    monkeypatch.setattr(cli, "make_backend", capture)
    fresh = project / "fresh-review"
    with pytest.raises(SystemExit, match="captured"):
        cli.main(["review", str(project), "--run", str(fresh)])
    assert (fresh / ".gitignore").read_text() == "*\n"  # its copy of the project stays out of commits
    assert not (tmp_path / "elsewhere" / ".gitignore").exists()
    with pytest.raises(SystemExit, match="captured"):
        cli.main(["review", str(project), "--run", str(tmp_path / "elsewhere")])
    assert not (tmp_path / "elsewhere" / ".gitignore").exists()  # outside the project: nothing to protect


def test_review_passes_call_seconds_on(tmp_path, monkeypatch):
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "a.py").write_text("print(1)\n")
    seen = {}

    def capture(name, directory, model, **options):
        seen.update(options)
        raise SystemExit("captured")
    monkeypatch.setattr(cli, "make_backend", capture)
    with pytest.raises(SystemExit, match="captured"):
        cli.main(["review", str(tmp_path / "project"), "--run", str(tmp_path / "run"), "--call-seconds", "7200"])
    assert seen["timeout_seconds"] == 7200


# ---------------------------------------------------------------- reminders


def small_library(categories=6, each=4):
    return {kind: [{"id": "%s/c%d/e%d" % (kind, c, e), "name": "entry %d.%d" % (c, e),
                    "description": "what %s %d.%d does" % (kind, c, e), "category": "c%d" % c,
                    "category_name": "Category %d" % c}
                   for c in range(categories) for e in range(each)]
            for kind, _ in toolkit.KINDS}


def test_the_library_is_complete_and_well_formed():
    library = toolkit.load_library()
    for kind, _ in toolkit.KINDS:
        entries = library[kind]
        assert len(entries) >= 250 and len({e["id"] for e in entries}) == len(entries)
        assert len({e["name"].lower() for e in entries}) == len(entries)
        sizes = {}
        for entry in entries:
            sizes[entry["category"]] = sizes.get(entry["category"], 0) + 1
            assert 25 <= len(entry["description"].split()) <= 105 and "\n" not in entry["description"]
        assert len(sizes) >= 25 and set(sizes.values()) == {10}


def test_reminders_are_dealt_evenly_and_without_two_of_a_category():
    entries = small_library()["algorithms"]  # 24 entries in 6 categories
    hands = toolkit.deal(entries, 16, 3, Rng(5))  # 48 cards: the pack goes round exactly twice
    assert all(len(hand) == 3 and len({e["category"] for e in hand}) == 3 for hand in hands)
    used = {}
    for hand in hands:
        for entry in hand:
            used[entry["id"]] = used.get(entry["id"], 0) + 1
    # The pack goes round before an entry comes again; one waiting for another hand may slip a round.
    assert len(used) == 24 and max(used.values()) - min(used.values()) <= 2
    assert toolkit.deal(entries, 16, 3, Rng(5)) == hands and toolkit.deal(entries, 16, 3, Rng(6)) != hands
    with pytest.raises(ValueError):
        toolkit.deal(entries, 1, 7, Rng(5))  # seven of six categories


def test_experts_carry_their_reminders_into_the_review_prompt():
    snapshot, experts = synthetic_snapshot(Rng(1), 4), synthetic_experts(3, 2)
    equipped, given = toolkit.equip(experts, 3, Rng(1), small_library())
    assert [e.id for e in equipped] == [e.id for e in experts] and set(given) == {e.id for e in experts}
    # By default: three algorithms and three Python gems, nothing else.
    for ids in given.values():
        kinds = [identity.split(":")[0] for identity in ids]
        assert {kind: kinds.count(kind) for kind in kinds} == {"algorithms": 3, "python_gems": 3}
    assert len({tuple(ids) for ids in given.values()}) == len(experts)  # no two experts hold the same hand
    backwards, given_backwards = toolkit.equip(experts[::-1], 3, Rng(1), small_library())
    assert given_backwards == given  # the deal follows the ids, not the order
    scope = snapshot.scopes[0]
    plain = review_request(snapshot, experts[0], scope, "m")
    primed = review_request(snapshot, equipped[0], scope, "m")
    assert toolkit.HEADING not in plain.prompt and "Python coding gems" in primed.prompt
    assert "Rust coding gems" not in primed.prompt
    assert primed.prompt.index(toolkit.HEADING) < primed.prompt.index("YOUR VIEWPOINT")
    assert primed.prompt.replace(equipped[0].reminders + "\n\n", "") == plain.prompt
    assert toolkit.equip(experts, 0, Rng(1), small_library()) == (experts, {})


def test_several_languages_give_two_gems_each():
    assert toolkit.counts(3, ["python"]) == {"algorithms": 3, "python_gems": 3}
    assert toolkit.counts(3, ["cpp", "rust"]) == {"algorithms": 3, "cpp_gems": 2, "rust_gems": 2}
    assert toolkit.counts(3, ["python"], ["traps", "physics", "full"]) == {
        "algorithms": 3, "python_gems": 3, "anti_patterns": 2, "physics_laws": 2}
    assert set(toolkit.counts(1, ["go", "rust"]).values()) == {1}  # never fewer than one of a kind
    experts = synthetic_experts(2, 2)
    equipped, given = toolkit.equip(experts, 3, Rng(1), small_library(), languages=["cpp", "rust"])
    kinds = [identity.split(":")[0] for identity in given[experts[0].id]]
    assert kinds.count("cpp_gems") == 2 and kinds.count("rust_gems") == 2 and "python_gems" not in kinds
    assert "C++ coding gems" in equipped[0].reminders and "Python coding gems" not in equipped[0].reminders


def test_other_kinds_and_full_descriptions_come_only_when_asked_for():
    experts, library = synthetic_experts(2, 2), small_library()
    for entry in library["algorithms"]:
        entry["detail"] = "THE FULL DESCRIPTION of %s" % entry["name"]
    short, _ = toolkit.equip(experts, 3, Rng(1), library)
    assert "THE FULL DESCRIPTION" not in short[0].reminders and "Laws of physics" not in short[0].reminders
    more, given = toolkit.equip(experts, 3, Rng(1), library, also=["physics", "traps", "full"])
    assert more[0].reminders.count("THE FULL DESCRIPTION") == 3 and "Laws of physics" in more[0].reminders
    kinds = [identity.split(":")[0] for identity in given[experts[0].id]]
    assert kinds.count("physics_laws") == 2 and kinds.count("anti_patterns") == 2
    assert "performance_rules" not in kinds


def test_traps_of_other_languages_are_left_out():
    assert toolkit.languages_of(["src/a.py", "README.md"]) == ["python"]
    assert toolkit.languages_of(["src/main.rs", "native/x.HPP"]) == ["rust", "cpp"]
    assert toolkit.languages_of(["web/app.tsx", "cmd/main.go"]) == ["typescript", "go"]
    assert toolkit.languages_of(["Law.lean", "notes.md"]) == ["python"]  # none of them: the default
    library = small_library()
    for entry in library["anti_patterns"][:4]:
        entry["language"] = "cpp"
    cut = toolkit.chosen(library, ["python"])
    assert set(cut) == {"algorithms", "anti_patterns", "performance_rules", "physics_laws", "machine_learning",
                        "human_factors", "python_gems"}
    assert len(cut["anti_patterns"]) == 20 and len(cut["algorithms"]) == 24  # the C++ traps are left out


def test_a_run_keeps_the_reminders_it_started_with(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("print(1)\n")
    (project / "b.rs").write_text("fn main() {}\n")

    def capture(name, directory, model, **options):
        raise SystemExit("captured")
    monkeypatch.setattr(cli, "make_backend", capture)

    def start(run, *options):
        with pytest.raises(SystemExit, match="captured"):
            cli.main(["review", str(project), "--run", str(run), *options])
        record = json.loads((run / "run.json").read_text())
        assert record["also"] == ([] if "--also" not in options else options[options.index("--also") + 1].split(","))
        return record["toolkit"], record["gems"]

    assert start(tmp_path / "new") == (toolkit.DEFAULT_COUNT, ["python"])
    assert start(tmp_path / "new") == (toolkit.DEFAULT_COUNT, ["python"])  # resumed with nothing said
    assert start(tmp_path / "two", "--gems", "cpp,rust") == (3, ["cpp", "rust"])
    assert start(tmp_path / "auto", "--gems", "auto") == (3, ["rust", "python"])  # told from the file names
    with pytest.raises(SystemExit, match="started with --toolkit 3 --gems cpp,rust"):
        cli.main(["review", str(project), "--run", str(tmp_path / "two"), "--gems", "go"])
    assert start(tmp_path / "more", "--also", "physics,full") == (3, ["python"])
    with pytest.raises(SystemExit, match="--also physics,full"):
        cli.main(["review", str(project), "--run", str(tmp_path / "more"), "--also", "traps"])
    assert start(tmp_path / "none", "--toolkit", "0")[0] == 0
    with pytest.raises(SystemExit, match="started with --toolkit 0"):
        cli.main(["review", str(project), "--run", str(tmp_path / "none"), "--toolkit", "2"])
    with pytest.raises(SystemExit):
        cli.main(["review", str(project), "--run", str(tmp_path / "bad"), "--gems", "cobol"])
    old = tmp_path / "old"  # a run from before there were reminders: its cached reviews had none
    old.mkdir()
    digest = Snapshot.from_directory(str(project)).digest
    (old / "run.json").write_text(json.dumps({"project_digest": digest}))
    assert kept_toolkit(str(old), None, None, None) == (0, [], [])


def test_reminders_command_gives_a_named_agent_the_same_hand(capsys):
    assert cli.main(["reminders", "--agent", "worker-1"]) == 0
    first = capsys.readouterr().out
    assert cli.main(["reminders", "--agent", "worker-1"]) == 0
    assert capsys.readouterr().out == first
    assert first.count("\n- ") == 6 and "tools at hand" in first and "Python coding gems" in first
    assert cli.main(["reminders", "--agent", "worker-1", "--gems", "rust,go"]) == 0
    several = capsys.readouterr().out
    assert several.count("\n- ") == 7 and "Go coding gems" in several and "Python coding gems" not in several
    assert cli.main(["reminders", "--agent", "worker-1", "--also", "traps,performance,full"]) == 0
    more = capsys.readouterr().out
    assert more.count("\n- ") == 10 and "Anti-patterns and traps" in more and len(more) > 5 * len(first)
    assert cli.main(["reminders", "--agent", "worker-2"]) == 0
    assert capsys.readouterr().out != first


# ---------------------------------------------------------------- domains a user adds


class DomainWriter:
    """Answers the three kinds of request that writing a domain makes."""

    def __init__(self):
        self.kinds = []

    def call(self, request):
        self.kinds.append(request.kind)
        if request.kind == "library-categories":
            return Response({"categories": [
                {"id": "Dose Response", "name": "Dose and response", "scope": "thresholds, curves, potency"},
                {"id": "kinetics", "name": "Toxicokinetics", "scope": "absorption, clearance, half-life"},
                {"id": "kinetics", "name": "A repeated identifier", "scope": "left out"},
                {"id": "testing", "name": "Test methods", "scope": "assays, guidelines, controls"}]})
        if request.kind == "library":
            category = request.meta["category"]
            text = " ".join(["word"] * 30)
            return Response({"entries": [{"name": "%s entry %d" % (category, n), "description": text}
                                         for n in range(10)]})
        assert request.kind == "library-check"
        category = request.meta["category"]
        return Response({"corrections": [{"name": "%s entry 0" % category, "error": "a wrong number",
                                          "description": " ".join(["corrected"] * 30)}]})


def test_a_user_adds_a_domain_and_deals_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LENSES_LIBRARY", str(tmp_path / "library"))
    writer = DomainWriter()
    monkeypatch.setattr(cli, "make_backend", lambda name, directory, model, **options: (writer, "m"))
    monkeypatch.setattr(cli, "domain_embedder", lambda state: None)
    assert toolkit.domains() == {} and cli.main(["domains"]) == 0
    assert "No domains" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="cannot name a domain"):
        cli.main(["domain", "physics"])  # --also physics means the laws that ship with lenses
    with pytest.raises(SystemExit):
        cli.main(["reminders", "--also", "toxicology"])  # not added yet

    assert cli.main(["domain", "toxicology", "--categories", "3"]) == 0
    assert writer.kinds.count("library") == 3 and writer.kinds.count("library-check") == 3
    written = json.loads((tmp_path / "library" / "toxicology.json").read_text())
    assert written["title"] == "Toxicology" and written["topic"] == "toxicology"
    assert [c["id"] for c in written["categories"]] == ["dose-response", "kinetics", "testing"]
    assert all(len(c["entries"]) == 10 for c in written["categories"])
    assert written["categories"][0]["entries"][0]["description"].startswith("corrected")  # the check's correction
    assert written["categories"][0]["entries"][1]["description"].startswith("word")
    assert toolkit.domains()["toxicology"]["entries"] == 30
    capsys.readouterr()
    assert cli.main(["domains"]) == 0
    assert "toxicology" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--replace"):
        cli.main(["domain", "toxicology", "--categories", "3"])
    calls = len(writer.kinds)
    assert cli.main(["domain", "toxicology", "--categories", "3", "--replace"]) == 0
    assert len(writer.kinds) == calls  # every answer came from the domain's cache

    assert cli.main(["reminders", "--agent", "a", "--also", "toxicology"]) == 0
    hand = capsys.readouterr().out
    assert "\nToxicology\n" in hand and hand.count("\n- ") == 8  # 3 algorithms, 3 gems, 2 of the domain
    experts = synthetic_experts(2, 2)
    equipped, given = toolkit.equip(experts, 3, Rng(1), also=["toxicology"])
    assert sum(identity.startswith("toxicology:") for identity in given[experts[0].id]) == 2
    assert "Toxicology" in equipped[0].reminders

    (tmp_path / "library" / "damaged.json").write_text("{not json")
    assert set(toolkit.domains()) == {"toxicology"}  # a damaged file is left out, and said so
    assert "damaged.json cannot be read" in capsys.readouterr().err


def test_a_domain_that_cannot_be_filled_is_not_written(tmp_path, monkeypatch):
    monkeypatch.setenv("LENSES_LIBRARY", str(tmp_path / "library"))

    class Thin(DomainWriter):
        def call(self, request):
            if request.kind == "library":
                return Response({"entries": [{"name": "only one", "description": " ".join(["word"] * 30)}]})
            return super().call(request)
    monkeypatch.setattr(cli, "make_backend", lambda name, directory, model, **options: (Thin(), "m"))
    monkeypatch.setattr(cli, "domain_embedder", lambda state: None)
    with pytest.raises(SystemExit, match="still short of entries"):
        cli.main(["domain", "cosmology", "--categories", "3"])
    assert not (tmp_path / "library" / "cosmology.json").exists()


# ---------------------------------------------------------------- ML and coding regressions


def test_yield_model_joint_fit_avoids_confounding_and_axis_blowup():
    # Confounding: c0 only ran on rich s0, while c1 ran on both rich s0 and poor s1.
    # On an unseen scope s2, their true effects are equal; the joint fit controls for scope.
    model = YieldModel()
    model.update_round([(("c0", "s0"), 1.0)] * 10 + [(("c1", "s0"), 1.0)] * 10 + [(("c1", "s1"), 0.0)] * 10)
    assert model.score(("c0", "s2")) / model.score(("c1", "s2")) < 1.25
    # Four correlated panel axes with a true 4x yield ratio must not blow up multiplicatively.
    corr = YieldModel()
    corr.update_round([(("cA", "sA", "bA", "mA", "k0"), 1.0)] * 15
                      + [(("cB", "sB", "bB", "mB", "k0"), 0.25)] * 15)
    ratio = corr.score(("cA", "sA", "bA", "mA", "k0")) / corr.score(("cB", "sB", "bB", "mB", "k0"))
    assert 2.0 < ratio < 6.0
    # Empty round must not decay exposure, and aged late reward decays by keep**age.
    before = model.arms["c0"].exposure
    model.update_round([])
    assert model.arms["c0"].exposure == before
    fresh, aged = YieldModel(), YieldModel()
    fresh.update_round([(("x",), 0.0)])
    aged.update_round([(("x",), 0.0)])
    fresh.add_reward(("x",), 1.0, age=0)
    aged.add_reward(("x",), 1.0, age=2)
    assert aged.arms["x"].reward == pytest.approx(fresh.arms["x"].reward * aged.keep ** 2)


def test_mixed_panel_with_pinned_experts_neither_starves_nor_hijacks():
    rng = Rng(1)
    experts = [Expert("e%05d" % i, (("pinned", str(i)),), "v", "s") for i in range(1, 11)]
    for i in range(11, 201):
        experts.append(Expert(
            "e%05d" % i,
            (("concern", "c%d" % rng.below(20)), ("stance", "s%d" % rng.below(14)),
             ("background", "b%d" % rng.below(12)), ("method", "m%d" % rng.below(14))),
            "v", "s"))
    scopes = ["k%03d" % i for i in range(10)]
    model, used, covered = YieldModel(), set(), set()
    pinned_per_round = []
    for _ in range(5):
        points = select_round(experts, scopes, used, covered, model, 40, rng, "adaptive")
        pinned_per_round.append(sum(e.values[0][0] == "pinned" for e, _ in points))
        outcomes = []
        for expert, scope in points:
            used.add((expert.id, scope))
            vals = point_values(expert, scope)
            covered.update(value_pairs(vals))
            outcomes.append((vals, 0.3))
        model.update_round(outcomes)
    assert sum(pinned_per_round) >= 10  # pinned experts are never starved
    assert max(pinned_per_round) <= 10  # and never hijack a whole round


def test_null_quotes_and_fields_never_confirm_or_become_none(tmp_path):
    from lenses.run import Quotes, clean_text
    snapshot = Snapshot.from_files({"a.py": ["x = None", "return x"]})
    assert clean_text(None) == "" and clean_text(None, one_line=True) == ""
    quotes = Quotes(snapshot)
    assert not quotes.has(None) and quotes.has("x = None")
    fixed = normalize_finding({"title": "real", "claim": None, "evidence": None, "file": "a.py"}, "e", snapshot)
    assert fixed["claim"] == "" and fixed["evidence"] == ""

    class NullQuote:
        def __init__(self, inner):
            self.inner = inner

        def call(self, request):
            response = self.inner.call(request)
            if request.kind == "verify":
                response.data["quote"] = None
            return response

    result, _ = simulated_run(tmp_path, experts=40, wrap=NullQuote)
    assert result["items"] and all(i["verdict"] != "confirmed" for i in result["items"])


def test_build_items_resists_ballot_stuffing_and_orders_confirmed_by_agreement():
    from lenses.run import build_items
    book = FindingBook()
    # Cluster 0: expert e1 repeats severity 5 three times, expert e2 says severity 1 once.
    c0, _ = book.add(finding("bug alpha", severity=5, confidence=0.9, effort="large", expert="e1",
                             claim="alpha bug", evidence="", consequence="", suggested_action="",
                             acceptance_check="", kind="defect"), 1)
    for _ in range(2):
        book.add(finding("bug alpha", severity=5, confidence=0.9, effort="large", expert="e1",
                         claim="alpha bug", evidence="", consequence="", suggested_action="",
                         acceptance_check="", kind="defect"), 1)
    book.add(finding("bug alpha", severity=1, confidence=0.5, effort="small", expert="e2",
                     claim="alpha bug", evidence="", consequence="", suggested_action="",
                     acceptance_check="", kind="defect"), 1)
    # Cluster 1: one confirmed supporter vs Cluster 2: four confirmed supporters.
    c1, _ = book.add(finding("beta issue", start=50, end=51, severity=3, confidence=0.8, effort="small",
                             expert="e1", claim="beta", evidence="", consequence="", suggested_action="",
                             acceptance_check="", kind="defect"), 1)
    c2, _ = book.add(finding("gamma issue", start=90, end=91, severity=3, confidence=0.8, effort="small",
                             expert="e1", claim="gamma", evidence="", consequence="", suggested_action="",
                             acceptance_check="", kind="defect"), 1)
    for k in range(2, 5):
        book.add(finding("gamma issue", start=90, end=91, severity=3, confidence=0.8, effort="small",
                         expert="e%d" % k, claim="gamma", evidence="", consequence="", suggested_action="",
                         acceptance_check="", kind="defect"), 1)
    book.clusters[c1].verdict = book.clusters[c2].verdict = "confirmed"
    items, _ = build_items(book)
    by_cluster = {item["cluster"]: item for item in items}
    # Per-expert pooling gives pool3([5, 1]) == 3.98, not pool3([5, 5, 5, 1]) == 4.55.
    assert by_cluster[c0]["severity"] == pytest.approx(pool3([5, 1]), abs=0.02)
    # Confirmed belief strictly increases with independent agreement.
    assert 0.9 < by_cluster[c1]["belief"] < by_cluster[c2]["belief"] < 1.0


def test_plan_preserves_blockers_of_merged_duplicates_and_ignores_unhashable():
    items = items_for_plan(4)
    apply_plan(items, {
        "blocked_by": [{"item": "T2", "depends_on": "T4"}, {"item": ["T1"], "depends_on": "T2"}],
        "duplicates": [{"keep": "T1", "drop": "T2"}, {"keep": {"id": "T1"}, "drop": "T3"}],
    })
    settle_duplicates(items)
    by_id = {item["id"]: item for item in items}
    assert by_id["T2"]["duplicate_of"] == "T1" and by_id["T2"]["blocked_by"] == []
    assert by_id["T1"]["blocked_by"] == ["T4"]


def test_verifier_outage_does_not_trigger_premature_saturation(tmp_path):
    class OutageInRoundThree:
        def __init__(self, inner):
            self.inner, self.reviews = inner, 0

        def call(self, request):
            if request.kind == "review":
                self.reviews += 1
            if request.kind == "verify" and 40 < self.reviews <= 60:
                raise BackendError("verifier down")
            return self.inner.call(request)

    rng = Rng(7).fork("world")
    snapshot = synthetic_snapshot(rng, file_count=4)
    experts = synthetic_experts(10, 8)
    panel = SimulatedPanel(snapshot, experts, rng, defect_count=15, false_finding_rate=0.0, world="uniform")
    settings = Settings(experts=80, round_size=20, parallel=1, seed=7, stop_rate=0.05, min_rounds=3)
    result = review_project(snapshot, experts, OutageInRoundThree(panel), settings, str(tmp_path))
    # Round 3 had a verifier outage with unverified findings pending: must not stop after round 3.
    assert len(result["report"]["rounds"]) == 4


def test_embedder_keeps_tokenizer_after_release_and_recovers_from_bad_zip(tmp_path):
    import numpy as np
    from lenses.embedding import BgeEmbedder, ReducedSpace, spherical_kmeans
    embedder = BgeEmbedder(str(tmp_path), "tiny")
    embedder._model = TinyModel()
    embedder.embed(["a b", "c d"], "test")
    embedder.release()
    assert embedder._model is None
    # Length check still works via cached tokenizer without reloading the model.
    assert embedder.fits("one two three") and not embedder.fits("1 2 3 4 5 6 7 8 9")
    assert embedder._model is None
    # Corrupt .npz archive (BadZipFile) is removed and texts are re-embedded cleanly.
    embedder._store = None
    with open(embedder._store_path(), "wb") as handle:
        handle.write(b"not a zip archive")
    embedder._model = TinyModel()
    vectors = embedder.embed(["a b"], "test")
    assert vectors.shape == (1, 3) and embedder.embed([], "empty").shape == (0, 0)
    # ReducedSpace caps dimensions at centered rank N - 1.
    space = ReducedSpace(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32), 10)
    assert space.dimensions == 2
    # Antipodal cluster members must never yield a zero-norm centre.
    antipodal = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32)
    _, centres, _ = spherical_kmeans(antipodal, 2, Rng(1))
    assert np.allclose(np.linalg.norm(centres, axis=1), 1.0)


def test_promote_required_uses_redundant_required_cluster():
    from lenses.panel import promote_required
    # Clusters 0 and 1 both have required value 0; required value 1 is only inside cluster 1.
    design = [(0,), (0,), (1,), (2,)]
    groups, closeness = [[0], [1, 2], [3]], [[1.0], [0.9, 0.8], [1.0]]
    assert promote_required(design, groups, 0, [0, 1], closeness) == []
    assert [design[g[0]][0] for g in groups] == [0, 1, 2]


def test_calibrate_merge_thresholds_ignores_empty_low_bins():
    import importlib.util
    spec = importlib.util.spec_from_file_location("calibrate_merge", os.path.join(ROOT, "bench", "calibrate_merge.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Bins 0.00..0.40 have 0 pairs; only 0.60 has 10/10 same -> join must be 0.60, NOT 0.00.
    shares = [(0.0, 0, 0), (0.1, 0, 0), (0.4, 0, 0), (0.6, 10, 10)]
    assert mod.thresholds(shares) == (0.6, 0.6)


def test_cli_queue_toolkit_and_library_edge_cases(tmp_path):
    from lenses.calls import rate_limit_wait
    from lenses.library_builder import usable_categories
    # cli.inside handles directories starting with ".." and refuses --run == project root.
    project = tmp_path / "proj"
    project.mkdir()
    (project / "a.py").write_text("print(1)\n")
    assert cli.inside(str(project / "..hidden"), str(project)) == "..hidden"
    with pytest.raises(SystemExit, match="project directory itself"):
        cli.main(["review", str(project), "--run", str(project)])
    with pytest.raises(SystemExit) as caught:
        cli.main(["review", str(project), "--run", str(tmp_path / "r"), "--canaries", "-1"])
    assert caught.value.code == 2
    # Queue.status reads claims.json even without a lock file.
    ids = queue_run(tmp_path / "q")
    lock = tmp_path / "q" / "claims.json.lock"
    (tmp_path / "q" / "claims.json").write_text(json.dumps({ids[0]: {"state": "done", "agent": "a", "time": 1.0}}))
    if lock.exists():
        lock.unlink()
    assert Queue(str(tmp_path / "q")).status()["done"] == 1
    # toolkit.deal stays bounded on uneven categories and clamps 1-category domains.
    uneven = ([{"id": "a%d" % i, "name": "a%d" % i, "description": "d", "category": "a", "category_name": "A"}
               for i in range(10)]
              + [{"id": "b0", "name": "b0", "description": "d", "category": "b", "category_name": "B"}])
    hands = toolkit.deal(uneven, 50, 2, Rng(1))
    assert len(hands) == 50 and all(len({e["category"] for e in h}) == 2 for h in hands)
    lib = small_library(categories=6, each=2)
    lib["tiny"] = [{"id": "tiny/c0/e%d" % i, "name": "e%d" % i, "description": "d", "category": "c0",
                    "category_name": "C0"} for i in range(4)]
    _, given = toolkit.equip(synthetic_experts(2, 1), 3, Rng(1), library=lib, also=["tiny"])
    assert all(sum(x.startswith("tiny:") for x in ids_) == 1 for ids_ in given.values())
    assert not toolkit.usable_domain_name("-bad") and not toolkit.usable_domain_name("a--b")
    # usable_categories keeps ids and names in separate namespaces.
    cats = usable_categories({"categories": [
        {"id": "toxicity", "name": "General Toxicity", "scope": "a"},
        {"id": "acute", "name": "Toxicity", "scope": "b"},
    ]}, 2)
    assert len(cats) == 2
    # rate_limit_wait does not overflow for large attempt numbers.
    assert rate_limit_wait("429 rate limit", 5000) == 120.0


def test_yield_model_learns_pairwise_interactions_and_jackknife():
    # Pure XOR interaction: every main effect has identical marginal yield 0.5,
    # yet (c0, s0) and (c1, s1) yield 1.0 while (c0, s1) and (c1, s0) yield 0.0.
    model = YieldModel()
    model.update_round([
        (("c0", "s0"), 1.0), (("c1", "s1"), 1.0),
        (("c0", "s1"), 0.0), (("c1", "s0"), 0.0),
    ] * 10)
    assert model.score(("c0", "s0")) > model.score(("c0", "s1")) * 1.5
    assert model.score(("c1", "s1")) > model.score(("c1", "s0")) * 1.5
    # Jackknife stays bounded linearly in f1 while Chao1 grows quadratically.
    est = unseen_estimate([1] * 10 + [2])
    assert est["jackknife_total"] < est["estimated_total"]
    assert 0.0 < est["sample_coverage"] < 1.0


def test_finding_book_online_idf_suppresses_project_boilerplate():
    book = FindingBook()
    # Add 15 background findings sharing project-wide boilerplate words.
    for i in range(15):
        book.add(finding("loudness meter cache error unique_bg_%d" % i,
                         start=100 + 20 * i, end=101 + 20 * i, expert="bg%d" % i), 1)
    # Two distinct bugs on the same lines sharing those ubiquitous boilerplate words:
    # raw TF cosine is > 0.35 (would falsely auto-join), while online IDF drops it below 0.30.
    first, _ = book.add(finding("loudness meter cache error signed pcm underflow",
                                start=10, end=12, expert="e1"), 2)
    second, is_new = book.add(finding("loudness meter cache error concurrent temp race",
                                      start=10, end=12, expert="e2"), 2)
    assert is_new and second != first
    # A second report of the first bug sharing its rare diagnostic words still auto-joins.
    again, is_new = book.add(finding("signed pcm underflow in loudness meter",
                                     start=11, end=12, expert="e3"), 2)
    assert (again, is_new) == (first, False)


def test_human_factors_library_loads_and_deals_with_also_humans(capsys):
    library = toolkit.load_library()
    entries = library["human_factors"]
    assert len(entries) == 500
    assert len({entry["category"] for entry in entries}) == 50
    assert toolkit.counts(3, ["python"], ["humans"]) == {
        "algorithms": 3, "python_gems": 3, "human_factors": 2}
    assert cli.main(["reminders", "--agent", "worker-h", "--also", "humans"]) == 0
    out = capsys.readouterr().out
    assert "Human cognition, perception, accessibility and culture" in out and out.count("\n- ") == 8
