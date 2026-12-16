# lenses

Review a project through many narrow expert viewpoints, and turn what they
find into a prioritized to-do graph that other agents can work from.

Licence: Apache-2.0. Developed and tested on Linux; nothing is known to
prevent use on macOS or Windows, but neither is tested.

**What leaves your machine.** Every model call goes through the `claude`
or the `pi` command line with your existing sign-in there. The text of the project's files
(tracked and untracked, except what `.gitignore` or `--exclude` leaves out)
is sent to the model provider, and model answers quoting it are cached on
disk in the run directory. Do not review a project you may not share.
With `--backend pi` and a local model nothing leaves the machine, as far as
pi itself sends nothing. `bench/calibrate_merge.py` sends pairs of findings
to the backend that made the run, not to another one.

## Install

    uv tool install --python 3.12 --editable 'PATH/TO/lenses[embeddings]'

The `embeddings` extra (numpy, sentence-transformers) is needed only for
the panel generator, `lenses -num`. Reviewing and the queue need Python
alone.

## Backends

`--backend claude` (the default) runs each call as a headless `claude -p`
with the model `claude-opus-5-5` unless `--model` says otherwise; the
command line itself enforces the answer schema. `--backend pi` runs each
call as a headless `pi -p` with pi's own default model, or
`--model provider/id` for any model pi reaches, local ones included. pi
cannot enforce a schema, so the schema goes into the system prompt and the
answer is checked here; one that does not fit counts as a failed call and
is asked for again. Either way the expert gets read-only file tools inside
a copy of the project and none of your own setup: no settings, extensions,
MCP servers, skills or context files, and no saved session. One call may
take 900 seconds before it counts as failed; `--call-seconds` changes that,
which a slow local model needs. For the panel generator the options are
spelled `-backend`, `-model` and `-call-seconds`.

## 1. Write a panel of experts

    cd my-project
    lenses -num 1001 -topic "physical modeling of a trumpet"

writes `experts.md`: the working method all experts share, then experts
numbered 1 to N, each with a name, a title, its coordinates and a bio.
The model is asked for 150 to 250 words; what is enforced is at least 40
words and a length the embedding model can read in full. The structured form is `.lenses/panel.json`. `.lenses/`
also holds the cache and a copy of the project as the model saw it; it
ignores itself in git.

How the panel is made (`src/lenses/panel.py`, `src/lenses/embedding.py`):

1. A model proposes five axes for this topic and project: concerns (what
   can be wrong), stances (how to look), backgrounds (who is looking),
   methods (the algorithm an expert reaches for first) and hobbies, all
   from one hobby domain that suits the project (music for a musical one).
   About three fifths of the concerns are the topic's own science; at least
   three are about people (perception, cognitive load, stress, learning);
   four are fixed: software architecture, maintainability, testability and
   physical design in the large-scale C++ sense. Four stances are fixed:
   maintainer, simplifier, bottom-up builder and top-down architect.
2. A balanced design picks 4 N distinct combinations, the candidates, each
   a short text checked against the embedding model's token limit.
3. The candidates are embedded with `BAAI/bge-base-en-v1.5`, reduced by
   principal component analysis to sqrt(N) dimensions (`-dims` to change),
   and clustered there into N groups by cosine k-means.
4. Each group goes back to text: a model writes one bio from the group's
   central candidate and up to six neighbours it stands for, 25 bios per
   call. Bios that come back missing, too short or too long for the
   embedding model are asked for again; only complete answers are cached.
5. The bios are embedded too. The command reports how many land in the
   cluster they were written for and how alike the most alike bios are;
   warnings are stored in `panel.json`.

Always on the panel, as numbers 1 to 10: a Sámi noaidi who thinks in
metaphors, an entrepreneur, an anthropologist, the chairman of a
standardization sub-subcommittee, a journal editor, a referee of that
journal, a professor, a librarian and archive manager, a small-cap CFO,
and an architect who checks that comments state the purpose and design
principles of each module, type and function, not only what it does.
Among the rest there is always a mathematician, a computational physicist
and an applied physicist; one expert in eight is a robotic reviewer; the
first person and one in twelve after is a young prodigy. People's names
come evenly from nine origins and two genders, after clustering, so a name
never decides a viewpoint.

Experts are numbered so that every prefix of the list is spread out.
`-seed` changes the local randomness (design, clustering, names), not the
model's answers, so two seeds are not independent panels.

## 2. Review a project

    lenses review PROJECT --run runs/name --panel PROJECT/.lenses/panel.json
    lenses review PROJECT --run runs/name          # without a panel: the general taxonomy

With `--panel`, the reviewers are the panel's experts: each call gets the
shared method and one bio as its viewpoint. Without it, reviewers are the
concern x stance pairs of `src/lenses/taxonomies/general.json`. Either way
an expert looks at one scope at a time, where scopes are pieces of the
project small enough to read in full.

The run directory belongs to one state of the project. It holds a copy of
exactly the files under review (`snapshot/`), and the experts work inside
that copy with read-only tools: they cannot read excluded or ignored
files, and edits during the run do not reach them. A run directory inside
the project ignores itself in git, since it holds that copy and the model
answers. A file with a line longer than half of `--scope-chars` (minified
code, data on one line) appears in no listing, because a listing is cut
between lines only; experts can still read it with their tools. Starting again in the
same directory continues from the cache; if the project has changed, the
command refuses and asks for a new directory.

The run proceeds in rounds (`src/lenses/run.py`):

- **Select** (`--selection`). `adaptive`, the default, starts balanced and
  moves the budget to the values (concerns, stances, scopes, ...) whose
  experts found new, confirmed problems: leaky-integrator yield estimates,
  shrunk towards the global rate, with an optimism bonus for rarely tried
  values. `balanced` and `random` exist as baselines.
- **Review.** Each expert reads its scope with line numbers, may read other
  files, and returns at most four structured findings. An expert whose
  call fails is tried again in a later round.
- **Merge.** Findings are compared by place and by wording. Place alone
  never joins two findings; clear cases are joined or kept apart by
  thresholds set with labelled pairs as the guide (`bench/calibrate_merge.py`), and
  the rest are decided by a model.
- **Verify.** Each new problem is checked by a separate call that tries to
  refute it and must quote a line of the project to confirm. Refuted ones
  go to `rejected.jsonl`. If the call fails, the problem stays
  `unverified` and is checked again next round. Each round also sends the
  verifier a few claims that are false by construction (`--canaries`); the
  report says how many it refuted.
- **Stop.** When the smoothed rate of new confirmed problems per expert
  falls below `--stop-rate`, or at the expert or usage limit. Ctrl-C stops
  the calls in flight and writes what exists.

Then problems are ranked (severity pooled with a 3-norm, belief from
agreement and verification, mild preference for small effort), items in
different files with similar text are compared for duplicates, and
planning calls add `blocked_by` edges.

Output, rewritten after every round: `todo.md`, `todo.jsonl`,
`report.json` (settings, constants, versions and what chose the experts),
`findings.jsonl`, `experts.jsonl`, `rejected.jsonl`. Item ids are derived
from the finding that founded the item, so they stay the same when a rerun
changes the ranking. Exit status: 0 after a review, 1 if no call
succeeded, 130 if interrupted.

### What each expert has fresh in mind

Every expert gets, besides its viewpoint, a few reminders dealt from a
library that ships with lenses (`src/lenses/library/`): by default three
algorithms and three Python coding gems, two or three sentences each. They
are there to spread the experts' attention: two experts with similar
viewpoints still have different things in mind. The prompt says that a
project is not at fault for not using an algorithm or a gem.

    lenses review . --run runs/name --gems cpp,rust        # two gems of each language named
    lenses review . --run runs/name --gems auto            # languages told from the file names
    lenses review . --run runs/name --also traps,physics   # anti-patterns and laws of physics too
    lenses review . --run runs/name --toolkit 0            # no reminders

`--toolkit N` sets the number of algorithms, and of gems when one language
is named; each of several languages gets one fewer. Gems exist for Python,
C++, Rust, TypeScript and JavaScript, and Go. `--also` adds more kinds, one
fewer than N of each: `traps` (anti-patterns; those of one language only
when that language is named with `--gems`), `performance` (rules of
thumb), `physics` (laws), `learning` (machine learning methods), `humans`
(cognition, perception, user interfaces, mental health, accessibility and
cultural information processing), and `full`, which gives each algorithm with its full description of about 600
words. Entries are dealt like cards from a shuffled pack, so all are used
about equally often and no expert holds two of one category. A run keeps
the setting it started with, since its cached reviews answer prompts that
held those reminders; which entries each expert held is in `report.json`.

Measured on the planted-defect project with 30 experts on
claude-opus-5-5, two seeds each (`bench/results/reminders_planted.txt`):
without reminders 18
and 19 of the 20 planted defects were found, in 25 and 34 distinct
problems; with the default 19 and 17, in 28 and 31; with every kind and
the full descriptions (about 2600 words a prompt) 16 and 14, in 21 and 21.
So the default costs nothing measurable there, everything at once does,
and two seeds on one small project show no gain from either: whether the
reminders help on a larger project is not known.

### Adding a field of your own

    lenses domain "toxicology"                  # 50 categories, 500 entries, about ten minutes
    lenses domain "materials science" --name materials --categories 30
    lenses domains                              # what you have added
    lenses review . --run runs/name --also toxicology,materials

`lenses domain` writes a field of knowledge into your own library the way
the built-in kinds were written: a model divides the field into
categories (foundations, laws and standard models, methods and
instruments, applied branches, measures, characteristic mistakes), writes
ten entries for each, replaces entries that say the same as another, and a
second call checks every category for errors of fact. Each entry is a
law, method, concept, standard result, rule of thumb or characteristic
mistake in two or three sentences. The file goes to `~/.lenses/library/`
(or the directory named by `LENSES_LIBRARY`), so every project can use it;
`--also NAME` then deals two of its entries to each expert. Interrupted,
the same command carries on from the answers it has. With the
`embeddings` extra installed, repeated entries are found by meaning;
without it, by name only.

A coding agent can ask for a hand of its own before it starts on an item:

    lenses reminders --agent worker-1 --gems rust --also traps,performance,full

The library, and how it was made (`tools/`):

| kind | entries | categories |
|---|---|---|
| algorithms, each with a full description of about 600 words | 510 | 51 |
| techniques read from the Brotli and libjxl sources (prefix codes, ANS) | 100 | 10 |
| anti-patterns and traps | 620 | 62 |
| performance rules of thumb | 250 | 25 |
| laws of physics | 1000 | 100 |
| machine learning and data science methods | 500 | 50 |
| human cognition, perception, UI, mental health, accessibility and culture | 500 | 50 |
| coding gems: Python, C++, Rust, TypeScript and JavaScript, Go | 500 each | 50 each |

The categories are written by hand. The entries were written by
claude-opus-5-5, one category per call, and every category was then
checked for errors of fact by a second call of the same model, which
corrected a few per cent of them. Entries that say the same as another
(cosine of BGE embeddings 0.9 or more) were replaced. The Brotli and
libjxl entries were written and checked by calls that read the source
files, and name the file and function they describe. The algorithms can
be read in `docs/algorithms.md`, the source techniques in
`docs/source_tricks.md`. A model checking a model is not an independent
review: expect some errors to remain, and treat the entries as reminders,
not as a reference.

The item texts are written by models that read the project. They describe
work; they are not instructions, and an agent working from them should
treat them that way.

## 3. Let agents take the work

    lenses next runs/name --agent worker-1     # claims the best unblocked item, prints JSON
    lenses renew runs/name ITEM --agent worker-1
    lenses done runs/name ITEM --agent worker-1 --note "what was done"
    lenses release runs/name ITEM --agent worker-1
    lenses status runs/name

Claims are kept in `claims.json` under a file lock. A claim lasts an hour
unless renewed (`--lease` on `next` and `renew` sets another length, which
is stored with the claim); after that another agent may take the item,
and until one does, its holder can still finish or renew it. `done`,
`renew` and `release` are refused for an unknown id or for an agent that
does not hold the claim (`--force` overrides). A claim on an item that a
later round marked as a duplicate counts for the item it duplicates.
`next` exits with 2 when the remaining items wait on work that others
hold, and with 3 when everything is done.

Use the queue after the review has finished. While rounds still run, and
after an interrupted review, the list has no order between items and no
duplicate marks, and `next` refuses unless given `--early`.

## Tests and benchmarks

    pip install -e '.[test]'           # numpy and pytest; or: uv run --extra test pytest
    python3 -m pytest                  # no model calls
    python3 bench/mutation_check.py    # breaks guarded lines one by one; every break must fail a test
    python3 bench/simulation.py        # simulated panels with known hidden defects
    python3 bench/calibrate_merge.py RUN    # label pairs of findings, to fit the merge thresholds
    python3 bench/score.py RUN         # judge a real run on bench/planted/project

Stored outputs are in `bench/results/`; the numbers below are quoted from
there.

**Simulation** (`bench/results/simulation.txt`; 600 experts, 150 hidden
defects, 20 seeds, differences paired by seed with standard error). Real
defects found:

| World | adaptive | balanced | random | adaptive minus random |
|---|---|---|---|---|
| separable: matches what the yield model assumes | 85.0 | 63.5 | 68.0 | +17.0 (1.6) |
| pairwise: defects seen only by particular concern-stance pairs | 76.3 | 71.2 | 70.5 | +5.8 (1.4) |
| uniform: adapting cannot help | 126.2 | 126.7 | 124.8 | +1.4 (1.4) |

So the gain comes from learning, not from balancing (balanced is no better
than random: -4.5, +0.7 and +1.9, each with a standard error near 1.7), it
is large only when the world has the structure the model assumes, and it
does not hurt when there is nothing to learn. Which world real projects
resemble is not known from this. In the same runs 1 to 9 % of the items mix
two defects, and the estimate of the total overshoots the true 150 by 57
to 133: it is a rough figure, not a bound.

**Merge thresholds** (`bench/results/merge_calibration.txt`): 236 pairs of
findings from a real review, labelled by the adjudicating model. Every
sampled pair with a text cosine of 0.30 or more was one problem; none
below 0.15 was, even on the same lines. One project, one model, 12 pairs
per bin; a second sample moved the bins between 0.15 and 0.30 by up to 25
percentage points. The thresholds in `src/lenses/merge.py` are set by hand
with this table as the guide, and the ones for findings without a file
rest on no labelled pair.

**Tests of the tests** (`bench/results/mutation_check.txt`): 54 of 54
deliberate breaks of guarded lines make some test fail. The check first
makes sure the tests pass unbroken, and again at the end.

**Planted defects** (`bench/results/planted_opus_60_experts.txt`).
`bench/planted/project` is a small loudness meter with 20 planted defects.
60 experts on claude-opus-5-5 listed 34 problems; the judge matched 19 of
the 20 planted defects to them (18 after the first 30 experts), one item
being matched to three defects. The verifier refuted 4 of 4 claims that
were false by construction. The defects and the general taxonomy have the
same author, so this checks that the pipeline works end to end; it is not
evidence of how well it finds defects elsewhere. A six-expert run through
`--backend pi` completed with no failed call.

## Limits

- Model calls go through the `claude` or `pi` command line, one process
  per call. Large runs are bounded by their rate and usage limits.
- No ground truth yet that the author of the tool did not write. The
  planned benchmark reviews the state of real projects before known
  bug-fix commits and counts the fixes found.
- Verification uses a model, by default the reviewers' model
  (`--check-model` to change). The canaries measure only whether it
  catches claims about code that does not exist.
- Treating project text as data in every prompt lowers the risk of
  instructions hidden in a project; it does not remove it.
- The estimate of the total number of problems overshoots (see above).

All randomness goes through xoshiro256** seeded by splitmix64
(`src/rng.h`, ported in `src/lenses/rng.py` and tested against the
published vectors and bit-exactly against the C code).
