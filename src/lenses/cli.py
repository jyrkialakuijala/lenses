"""Command line.

    lenses -num 1001 -topic "..."     write a numbered panel of expert bios
    lenses review PROJECT --run DIR   review a project and write its to-do graph
    lenses next|renew|done|release|status   let agents take work from a review

`lenses review` exits with 0 after a completed review, 1 when the review
could not be done (for example no call succeeded), 130 when interrupted.
`lenses next` exits with 0 and prints an item, 2 when open items wait on
work that others hold, 3 when everything is done.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import traceback

from . import __version__
from .snapshot import STATE_DIRECTORY, Snapshot

DEFAULT_TAXONOMY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomies", "general.json")


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def whole(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


GEM_LANGUAGES = ("python", "cpp", "rust", "typescript", "go")


def gem_languages(text: str) -> list:
    names = [name.strip().lower() for name in text.split(",") if name.strip()]
    if names == ["auto"]:
        return names
    if not names or len(set(names)) != len(names) or any(name not in GEM_LANGUAGES for name in names):
        raise argparse.ArgumentTypeError("give one or more of %s, separated by commas, or auto" % ", ".join(
            GEM_LANGUAGES))
    return names


ALSO = ("traps", "performance", "physics", "learning", "humans", "full")
ALSO_HELP = ("more reminders, separated by commas: traps (anti-patterns), performance (rules of thumb), "
             "physics (laws), learning (machine learning methods), humans (cognition, perception, UI, "
             "mental health, accessibility and culture), each one fewer than --toolkit; and full, "
             "for the full description of each algorithm; and any domain added with `lenses domain` "
             "(default: none)")


def also_kinds(text: str) -> list:
    from .toolkit import domains

    names = [name.strip().lower() for name in text.split(",") if name.strip()]
    known = list(ALSO) + list(domains())
    if len(set(names)) != len(names) or any(name not in known for name in names):
        raise argparse.ArgumentTypeError("give some of %s, separated by commas" % ", ".join(known))
    return names


def not_negative(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError("must be a finite number, 0 or more")
    return value


BACKENDS = ("claude", "pi")


def make_backend(name: str, directory: str, model, **options):
    """The backend and the model to ask for; no model given means the
    backend's own default."""
    if name == "pi":
        from .backends.pi_cli import DEFAULT_MODEL, PiCli
        options.pop("call_budget", None)  # pi has no per-call usage limit
        backend = PiCli(directory, **options)
    else:
        from .backends.claude_cli import DEFAULT_MODEL, ClaudeCli
        backend = ClaudeCli(directory, **options)
    return backend, (model if model is not None else DEFAULT_MODEL)


def load_taxonomy(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            taxonomy = json.load(handle)
    except (OSError, ValueError) as error:
        raise SystemExit("%s: cannot read the taxonomy: %s" % (path, error))
    for axis in ("concerns", "stances"):
        values = taxonomy.get(axis) if isinstance(taxonomy, dict) else None
        if not isinstance(values, list) or not values:
            raise SystemExit("%s: \"%s\" must be a non-empty list" % (path, axis))
        for value in values:
            if not isinstance(value, dict) or any(
                    not isinstance(value.get(key), str) or not value[key].strip()
                    for key in ("id", "name", "text")):
                raise SystemExit("%s: every entry of %s needs a non-empty id, name and text" % (path, axis))
        ids = [value["id"] for value in values]
        if len(ids) != len(set(ids)) or any("." in i or "@" in i for i in ids):
            raise SystemExit("%s: %s ids must be unique and contain no '.' or '@'" % (path, axis))
    return taxonomy


def file_hash(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()[:16]


def protect_state_directory(directory: str) -> None:
    """Keep what this tool writes into a project out of its git status."""
    os.makedirs(directory, exist_ok=True)
    ignore = os.path.join(directory, ".gitignore")
    if not os.path.exists(ignore):
        with open(ignore, "w", encoding="utf-8") as handle:
            handle.write("*\n")


def inside(path: str, root: str):
    """`path` relative to `root` with forward slashes, or None if outside."""
    relative = os.path.relpath(os.path.abspath(path), root)
    if relative == ".." or relative.startswith(".." + os.sep) or os.path.isabs(relative):
        return None
    return relative.replace(os.sep, "/")


def command_review(arguments) -> int:
    from .experts import panel_experts, taxonomy_experts
    from .rng import Rng
    from .run import Settings, check_run_identity, kept_toolkit, review_project
    from .toolkit import equip, languages_of, library_hash

    project = os.path.abspath(arguments.project)
    exclude = list(arguments.exclude)
    run_inside = inside(arguments.run, project)
    if run_inside == ".":
        raise SystemExit("--run cannot be the project directory itself: choose a subdirectory or another path")
    if run_inside:  # the run's own outputs are not part of the project
        exclude += [run_inside, run_inside + "/*"]
    if arguments.panel:
        try:
            with open(arguments.panel, encoding="utf-8") as handle:
                panel = json.load(handle)
            experts = panel_experts(panel)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise SystemExit("%s: cannot read the panel: %s" % (arguments.panel, error))
        if not experts:
            raise SystemExit("%s: the panel has no experts" % arguments.panel)
        source = {"panel": os.path.abspath(arguments.panel), "panel_hash": file_hash(arguments.panel),
                  "topic": panel.get("topic", "")}
        written_to = panel.get("written_to")
        panel_text = inside(written_to, project) if isinstance(written_to, str) and written_to else None
        if panel_text and panel_text != ".":
            exclude.append(panel_text)  # the bios file is not part of the project
    else:
        experts = taxonomy_experts(load_taxonomy(arguments.taxonomy))
        source = {"taxonomy": os.path.abspath(arguments.taxonomy), "taxonomy_hash": file_hash(arguments.taxonomy)}
    snapshot = Snapshot.from_directory(project, arguments.scope_chars, exclude)
    if not snapshot.files:
        raise SystemExit("No readable text files in %s" % arguments.project)
    # Before anything in the run directory is changed: it may hold another
    # state of the project, and then nothing of it may be overwritten.
    check_run_identity(arguments.run, snapshot, write=False)
    gems = languages_of(snapshot.files) if arguments.gems == ["auto"] else arguments.gems
    reminders, gems, also = kept_toolkit(arguments.run, arguments.toolkit, gems, arguments.also)
    os.makedirs(arguments.run, exist_ok=True)
    check_run_identity(arguments.run, snapshot, reminders, gems, also)
    experts, given = equip(experts, reminders, Rng(arguments.seed), languages=gems, also=also)
    if run_inside:  # it holds a copy of the project and model output: keep it out of commits
        protect_state_directory(arguments.run)
    # Experts work in a copy that holds exactly the snapshot, so their file
    # tools cannot read excluded or ignored files and see no later edits.
    workplace = snapshot.materialise(os.path.join(arguments.run, "snapshot"))
    backend, model = make_backend(arguments.backend, workplace, arguments.model,
                                  call_budget=arguments.call_budget, effort=arguments.effort,
                                  timeout_seconds=arguments.call_seconds)
    settings = Settings(
        experts=arguments.experts, round_size=arguments.round_size, parallel=arguments.parallel,
        seed=arguments.seed, model=model, check_model=arguments.check_model,
        stop_rate=arguments.stop_rate, max_cost=arguments.max_usage, selection=arguments.selection,
        verify=not arguments.no_verify, canaries=arguments.canaries)
    provenance = dict(source, lenses_version=__version__, project=project, exclude=exclude,
                      scope_chars=arguments.scope_chars, backend=backend.describe(),
                      skipped_files=len(snapshot.skipped), unlisted_files=len(snapshot.unlisted),
                      toolkit=reminders, gems=gems, also=also, library_hash=library_hash() if reminders else "", reminders=given)
    result = review_project(snapshot, experts, backend, settings, arguments.run, provenance)
    report = result["report"]
    print("Wrote %s and %s" % (os.path.join(arguments.run, "todo.md"),
                               os.path.join(arguments.run, "todo.jsonl")))
    if result["interrupted"]:
        return 130
    if not any(not entry["failed"] for entry in result["experts"]):
        print("No expert call succeeded, so the list is empty. First failure: %s" % (
            report["failure_examples"][0] if report["failure_examples"] else "unknown"), file=sys.stderr)
        return 1
    return 0


def command_panel(argv) -> int:
    """lenses -num N -topic "..." : write a numbered panel of expert bios."""
    from .embedding import BgeEmbedder, default_dimensions
    from .panel import NAME_ORIGINS, PINNED, generate_panel, write_panel

    least = len(PINNED) + 1
    parser = argparse.ArgumentParser(
        prog="lenses", description="Write bios of N expert reviewers for the project in this directory.")
    parser.add_argument("-num", "--num", type=int, required=True,
                        help="number of experts, at least %d (%d are always present)" % (least, len(PINNED)))
    parser.add_argument("-topic", "--topic", required=True, help="what the project is about")
    parser.add_argument("-project", "--project", default=".", help="project directory (default: here)")
    parser.add_argument("-out", "--out", default="", help="file to write (default: experts.md in the project)")
    parser.add_argument("-backend", "--backend", default="claude", choices=BACKENDS,
                        help="command line that runs the model calls")
    parser.add_argument("-model", "--model", default=None,
                        help="default: claude-opus-5-5 with claude, pi's own default with pi")
    parser.add_argument("-parallel", "--parallel", type=positive, default=8)
    parser.add_argument("-call-seconds", "--call-seconds", type=positive, default=900,
                        help="most seconds one model call may take")
    parser.add_argument("-seed", "--seed", type=int, default=1,
                        help="seed of the local randomness (design, clustering, names); the model's "
                             "own answers do not depend on it")
    parser.add_argument("-dims", "--dims", type=int, default=0,
                        help="dimensions of the reduced embedding space, at least 2 (default: the "
                             "square root of the number of clustered experts, rounded up)")
    parser.add_argument("-embedding-model", "--embedding-model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("-names", "--names", default="",
                        help="comma-separated origins of the experts' names (default: nine origins)")
    parser.add_argument("-debug", "--debug", action="store_true", help="show the traceback of an error")
    arguments = parser.parse_args(argv)
    if arguments.num < least:
        parser.error("-num must be at least %d: %d experts are always on the panel" % (least, len(PINNED)))
    if arguments.dims and arguments.dims < 2:
        parser.error("-dims must be at least 2")
    project = os.path.abspath(arguments.project)
    out = os.path.abspath(arguments.out or os.path.join(project, "experts.md"))
    state = os.path.join(project, STATE_DIRECTORY)
    protect_state_directory(state)
    origins = tuple(o.strip() for o in arguments.names.split(",") if o.strip()) or NAME_ORIGINS
    earlier = inside(out, project)
    snapshot = Snapshot.from_directory(project, exclude=[earlier] if earlier else [])
    workplace = snapshot.materialise(os.path.join(state, "snapshot"))
    backend, model = make_backend(arguments.backend, workplace, arguments.model,
                                  timeout_seconds=arguments.call_seconds)
    try:
        embedder = BgeEmbedder(os.path.join(state, "cache"), arguments.embedding_model)
        result = generate_panel(arguments.topic, arguments.num, snapshot, backend, embedder, model,
                                os.path.join(state, "cache"), arguments.parallel, arguments.seed,
                                arguments.dims, origins)
    except (RuntimeError, ValueError) as error:
        if arguments.debug:
            traceback.print_exc()
        raise SystemExit("%s: %s (run with -debug for the traceback)" % (type(error).__name__, error))
    result["written_to"] = out
    result["provenance"] = {
        "lenses_version": __version__, "seed": arguments.seed, "model": model,
        "embedding_model": arguments.embedding_model, "name_origins": list(origins),
        "project_digest": snapshot.digest, "backend": backend.describe(),
        "default_dimensions": default_dimensions(arguments.num - len(PINNED))}
    panel_path = os.path.join(state, "panel.json")
    write_panel(result, out, panel_path)
    kinds = [expert["gender"] for expert in result["experts"]]
    print("Division: %d female, %d male, %d robot; %d of the people are young prodigies." % (
        kinds.count("female"), kinds.count("male"), kinds.count("robot"),
        sum(1 for expert in result["experts"] if expert.get("young_prodigy"))))
    print("Wrote %d experts to %s (usage %.2f API-equivalent USD). %d candidates were clustered in %d dimensions; "
          "%.0f%% of the bios land back in their own cluster. Cosine between each bio and the bio most "
          "like it: median %.2f, largest %.2f." % (
              len(result["experts"]), out, result["cost"], result["candidates"], result["dimensions"],
              100 * result["round_trip"], result["nearest"]["median"], result["nearest"]["largest"]))
    for warning in result.get("warnings", []):
        print("Warning: %s" % warning)
    print("To review with this panel: lenses review %s --run RUN_DIRECTORY --panel %s" % (project, panel_path))
    return 0


def command_next(arguments) -> int:
    from .todo import FINISHED, WAITING, Queue

    item = Queue(arguments.run, arguments.lease).next(arguments.agent, arguments.early)
    if item == WAITING:
        print(json.dumps({"state": "waiting", "reason": "open items wait on work that others hold"}))
        return 2
    if item == FINISHED:
        print(json.dumps({"state": "finished"}))
        return 3
    print(json.dumps(item, indent=2))
    return 0


def command_renew(arguments) -> int:
    from .todo import Queue

    Queue(arguments.run, arguments.lease).renew(arguments.item, arguments.agent)
    return 0


def command_done(arguments) -> int:
    from .todo import Queue

    Queue(arguments.run).finish(arguments.item, arguments.agent, arguments.note, arguments.force)
    return 0


def command_release(arguments) -> int:
    from .todo import Queue

    Queue(arguments.run).release(arguments.item, arguments.agent, arguments.force)
    return 0


def command_status(arguments) -> int:
    from .todo import Queue

    print(json.dumps(Queue(arguments.run).status()))
    return 0


def domain_embedder(state: str):
    """The embedder that finds entries saying the same in other words, or
    None where the embeddings extra is not installed."""
    import importlib.util

    if any(importlib.util.find_spec(module) is None for module in ("numpy", "sentence_transformers")):
        return None
    from .embedding import BgeEmbedder
    return BgeEmbedder(state)


def command_domain(arguments) -> int:
    """lenses domain "toxicology": add a domain to the user's library."""
    from .calls import Caller, write_atomically
    from .library_builder import DOMAIN_ENTRY, DOMAIN_FILL_SYSTEM, fill_kind, propose_categories, slug
    from .toolkit import domains, domains_directory, usable_domain_name

    name = arguments.name or slug(arguments.topic)
    if not usable_domain_name(name):
        raise SystemExit("lenses: %r cannot name a domain (lowercase letters, digits and hyphens; not a word "
                         "that --also already uses): give another with --name" % name)
    directory = domains_directory()
    path = os.path.join(directory, name + ".json")
    if name in domains() and not arguments.replace:
        raise SystemExit("lenses: the domain %s exists (%s); --replace writes it again" % (name, path))
    state = os.path.join(directory, ".state", name)
    os.makedirs(state, exist_ok=True)
    backend, model = make_backend(arguments.backend, state, arguments.model,
                                  timeout_seconds=arguments.call_seconds)
    caller = Caller(backend, os.path.join(state, "cache"), arguments.parallel)
    embedder = domain_embedder(state)
    if embedder is None:
        print("Without the embeddings extra, repeated entries are found by their names only.")
    try:
        categories = propose_categories(caller, model, arguments.topic, arguments.categories)
        print("%d categories: %s" % (len(categories), "; ".join(c["name"] for c in categories)), flush=True)
        title = arguments.topic[:1].upper() + arguments.topic[1:]
        out = fill_kind(caller, model, name, title, DOMAIN_ENTRY, categories, embedder, system=DOMAIN_FILL_SYSTEM)
    except KeyboardInterrupt:
        print("Interrupted. The answers so far are kept in %s; the same command carries on from them." % state,
              file=sys.stderr)
        return 130
    except RuntimeError as error:
        raise SystemExit("lenses: %s" % error)
    out["topic"] = arguments.topic
    write_atomically(path, json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("Wrote %d entries in %d categories to %s (usage %.2f API-equivalent USD)." % (
        sum(len(c["entries"]) for c in out["categories"]), len(out["categories"]), path, caller.usage_total))
    print("To deal them to the experts of a review: lenses review PROJECT --run RUN_DIRECTORY --also %s" % name)
    return 0


def command_domains(arguments) -> int:
    from .toolkit import domains, domains_directory

    found = domains()
    if not found:
        print("No domains in %s. Add one with: lenses domain \"toxicology\"" % domains_directory())
    for name, domain in found.items():
        print("%-24s %5d entries in %3d categories  %s" % (
            name, domain["entries"], domain["categories"], domain["path"]))
    return 0


def command_reminders(arguments) -> int:
    import time

    from .toolkit import FOR_CODING, hand_for, reminder_text

    if arguments.gems == ["auto"]:
        raise SystemExit("lenses reminders has no project to tell the languages from: name them with --gems")
    label = arguments.agent or "at %d" % time.time_ns()
    also = arguments.also or []
    print(reminder_text(hand_for(label, arguments.count, languages=arguments.gems, also=also), FOR_CODING,
                        full="full" in also))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        return command_panel(argv)
    parser = argparse.ArgumentParser(prog="lenses", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    review = commands.add_parser("review", help="review a project and write its to-do graph")
    review.add_argument("project", help="directory of the project to review")
    review.add_argument("--run", required=True,
                        help="directory for results, the response cache and the reviewed copy of the "
                             "project; one directory per project state")
    review.add_argument("--panel", default="",
                        help="panel.json written by `lenses -num`: review with its experts instead of "
                             "the taxonomy's")
    review.add_argument("--experts", type=positive, default=200, help="most expert reviews to run")
    review.add_argument("--round-size", type=positive, default=40)
    review.add_argument("--parallel", type=positive, default=8)
    review.add_argument("--call-seconds", type=positive, default=900,
                        help="most seconds one model call may take; raise it for a slow local model")
    review.add_argument("--seed", type=int, default=1)
    review.add_argument("--backend", default="claude", choices=BACKENDS,
                        help="command line that runs the model calls")
    review.add_argument("--model", default=None,
                        help="model for the experts (default: claude-opus-5-5 with claude, pi's own "
                             "default with pi)")
    review.add_argument("--check-model", default="", help="model for merging, verification and planning")
    review.add_argument("--effort", default="", help="effort (claude) or thinking level (pi)")
    review.add_argument("--stop-rate", type=not_negative, default=0.02,
                        help="stop when new confirmed problems per expert falls below this")
    review.add_argument("--max-usage", type=not_negative, default=0.0,
                        help="stop after this much usage, in API-equivalent USD; 0: no limit")
    review.add_argument("--call-budget", type=not_negative, default=10.0,
                        help="usage limit for one call, in API-equivalent USD; 0: no limit (claude only)")
    review.add_argument("--scope-chars", type=positive, default=40_000, help="characters one expert reads")
    review.add_argument("--taxonomy", default=DEFAULT_TAXONOMY)
    review.add_argument("--selection", default="adaptive", choices=("adaptive", "balanced", "random"),
                        help="how experts are chosen each round")
    review.add_argument("--exclude", action="append", default=[],
                        help="shell pattern of paths to leave out; may be repeated")
    review.add_argument("--canaries", type=whole, default=2,
                        help="false-by-construction claims added to each round's verification, to "
                             "measure the verifier")
    review.add_argument("--no-verify", action="store_true", help="skip verification of new problems")
    review.add_argument("--toolkit", type=whole, default=None,
                        help="algorithms from the library that every expert has fresh in mind, with as many "
                             "coding gems; 0 for no reminders (default: 3 in a new run, and what a run "
                             "started with)")
    review.add_argument("--gems", type=gem_languages, default=None,
                        help="languages of the coding gems, separated by commas: %s; or auto, for the "
                             "languages of the project's files. Several languages give one gem fewer each "
                             "(default: python)" % ", ".join(GEM_LANGUAGES))
    review.add_argument("--also", type=also_kinds, default=None, help=ALSO_HELP)
    review.set_defaults(run_command=command_review)

    def queue_command(name, text, item=False, agent=True, lease=False):
        command = commands.add_parser(name, help=text)
        command.add_argument("run")
        if item:
            command.add_argument("item")
        if agent:
            command.add_argument("--agent", required=True)
        if lease:  # stored with the claim: one agent's lease never shortens another's
            command.add_argument("--lease", type=not_negative, default=3600.0,
                                 help="seconds this claim lasts without renewal")
        return command

    take = queue_command("next", "claim the best open item; prints it as JSON", lease=True)
    take.add_argument("--early", action="store_true",
                      help="take items of a review that has not finished: no order or duplicate marks yet")
    take.set_defaults(run_command=command_next)
    renew = queue_command("renew", "extend your claim on an item", item=True, lease=True)
    renew.set_defaults(run_command=command_renew)
    done = queue_command("done", "mark an item you hold as done", item=True)
    done.add_argument("--note", default="")
    done.add_argument("--force", action="store_true", help="even if you do not hold the claim")
    done.set_defaults(run_command=command_done)
    release = queue_command("release", "give a claimed item back", item=True)
    release.add_argument("--force", action="store_true", help="even if you do not hold the claim")
    release.set_defaults(run_command=command_release)
    status = queue_command("status", "count open, claimed and done items", agent=False)
    status.set_defaults(run_command=command_status)

    domain = commands.add_parser(
        "domain", help="add a field of knowledge (toxicology, cosmology, ...) to your library of reminders")
    domain.add_argument("topic", help="the field, in a few words")
    domain.add_argument("--name", default="", help="the word for --also (default: made from the topic)")
    domain.add_argument("--categories", type=positive, default=50, help="categories, ten entries each")
    domain.add_argument("--replace", action="store_true", help="write a domain that exists again")
    domain.add_argument("--backend", default="claude", choices=BACKENDS)
    domain.add_argument("--model", default=None)
    domain.add_argument("--parallel", type=positive, default=8)
    domain.add_argument("--call-seconds", type=positive, default=900)
    domain.set_defaults(run_command=command_domain, run="")
    listing = commands.add_parser("domains", help="list the domains you added")
    listing.set_defaults(run_command=command_domains, run="")

    remind = commands.add_parser("reminders", help="print a few algorithms and coding gems for a coding agent")
    remind.add_argument("--agent", default="",
                        help="the same name gets the same reminders (default: different ones every time)")
    remind.add_argument("--count", type=positive, default=3, help="algorithms; see review --toolkit")
    remind.add_argument("--gems", type=gem_languages, default=["python"],
                        help="languages of the coding gems, separated by commas (default: python)")
    remind.add_argument("--also", type=also_kinds, default=None, help=ALSO_HELP)
    remind.set_defaults(run_command=command_reminders, run="")

    arguments = parser.parse_args(argv)
    from .todo import QueueError
    try:
        return arguments.run_command(arguments)
    except QueueError as error:
        print("lenses: %s" % error, file=sys.stderr)
        return 1
    except FileNotFoundError as error:
        if arguments.command in ("review", "domain", "domains", "reminders"):
            raise
        print("lenses: %s is not a finished or running review: %s" % (arguments.run, error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
