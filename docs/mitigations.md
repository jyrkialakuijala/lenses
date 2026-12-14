# Mitigation plan for the self-review findings

Source: `runs/self-review-opus/todo.md` (150 Opus experts, 152 distinct
confirmed problems, 2026-12-13).

Status: implemented in version 0.2.0, except what is listed here.

- E3, ground truth from bug-fix commits of other projects: not built.
- D8, a triage call that marks which concerns apply to which scope (T0158):
  not built.
- H3, panel experts as records with named fields (T0139): not done; the
  leaky integrator is still written twice (T0161).
- D1: the merge thresholds are set by hand with labelled pairs as the
  guide, from one project and one model
  (`bench/results/merge_calibration.txt`); the ones for findings without a
  file rest on no labelled pair.
- D5: only canaries that are false by construction exist. Claims known to
  be true, for the planted project, are not built.
- D6: cross-file duplicates are proposed by word overlap, not by BGE.
- Decisions taken by the owner: Apache-2.0; Windows is not broken on
  purpose but not tested; the pinned experts (ten since the purpose-and-principles architect was added) stay mandatory (T0050).

Everything below this line is the plan as it was written before the work,
kept as a record. "Today" in it means version 0.1, and the sections on
decisions describe questions as they stood then; the list above is the
current state. A second self-review, of version 0.2.0
(`runs/self-review-0.2.0`, 15 experts, 36 problems), was worked through in
version 0.2.1.

Most findings are symptoms of a small number of design decisions. The plan
is organised by those causes, so that one change removes many findings.
Every finding id appears under exactly one cause.

## A. A run has no fixed identity (state, cache, ids)

Findings: T0001 T0005 T0015 T0019 T0028 T0031 T0035 T0040 T0048 T0059 T0075
T0076 T0089 T0090 T0098 T0116 T0127 T0128 T0132 T0144 T0147 T0151 T0159

Cause. A run directory is a loose bag: answers are cached under the prompt
text alone and kept for ever, experts read the live working tree, item ids
are positions in a sorted list, and nothing records what produced a result.

Mitigations.

1. **Materialise the snapshot.** At the start of a run, copy exactly the
   included files into `RUN/snapshot/` and run every expert with that
   directory as its working directory. This enforces `--exclude` and
   `.gitignore` for the file tools (T0035), stops symlinks leaving the
   project (T0015: copy regular files only, refuse links that resolve
   outside), freezes the project against edits during the run, and makes
   line numbers refer to bytes that still exist. Split lines on `\n` only
   (T0019). Enforce and report a total size and file-count limit (T0147).
2. **One run directory, one snapshot.** Store the snapshot digest in
   `RUN/run.json`; refuse to continue a run whose project digest differs,
   and say to start a new run directory. This removes stale replays
   (T0031) without putting the digest into every cache key, which would
   throw away all reuse on any edit (T0151: the opposite complaint). The
   two findings pull against each other; binding the directory settles
   both.
3. **Cache only answers that passed validation.** Each request kind gets a
   validator (bios: every wanted number present, length within the
   embedder's token limit; review: fields parse). An answer that fails is
   used for whatever it does contain but is not written to the cache, so
   "run again" asks again (T0001, T0028). Store bios per expert, not per
   batch, so a rerun requests only the missing ones. A cache file that
   does not parse is deleted and treated as a miss; temporary names are
   unique per writer (T0059, T0090). Embeddings are cached per text
   (T0048).
4. **Stable item ids.** An item's id is derived from its founding finding
   (hash of file, lines and title), and its rank is a separate field.
   Claims then survive a rerun and a re-ranking (T0040).
5. **Provenance in every output.** `report.json` and `panel.json` record
   the options, seed, models, taxonomy hash, tool and `claude` versions and
   the constants that steer selection and stopping (T0076 T0089 T0127
   T0128 T0132 T0144). Each cached answer stores its reported usage, so
   totals are the same for a fresh and a resumed run (T0075 T0098).
6. **Write results after every round**, not only at the end (T0159).
7. **Self-ignoring state directory.** `lenses` writes `.lenses/.gitignore`
   containing `*`, and the snapshot always skips `.lenses/` and the run
   directory (T0005 T0116).

Cost: the snapshot copy uses disk per run; item 2 means a code change
needs a new run directory.

## B. Failure is treated as success

Findings: T0003 T0007 T0008 T0009 T0023 T0029 T0030 T0041 T0051 T0065 T0066 T0074
T0093 T0096 T0100 T0103 T0113 T0121 T0122 T0131 T0135 T0143 T0162

Cause. The code is written to keep going. A failed call becomes an empty
answer, an empty answer becomes a normal result, and inputs are trusted.

Mitigations.

1. **"Unverified" is a state of its own.** A verification call that fails
   leaves the problem unverified: it earns no reward, is ranked with its
   prior belief, is shown as unverified, and is queued for verification
   again in the next round (T0041).
2. **Failed experts go back to the pool** (at most twice), and do not use
   up coverage (T0113).
3. **Exit status reflects the run.** Non-zero when no expert succeeded or
   the failure share passes a limit; the message quotes a failure of the
   kind that tripped it (T0030 T0143). Usage of failed calls is counted
   (T0009).
4. **Validate before spending.** Taxonomy schema (non-empty axes, name and
   text present), numeric options as positive integers, `-num` above the
   number of pinned experts, unknown subcommands rejected with the list of
   valid ones (T0029 T0051 T0065 T0093 T0096 T0100 T0121 T0122 T0135
   T0162). Model-written numbers are checked with `isfinite` and parsed
   field by field (T0023 T0074 T0131). Paths are cleaned by removing a
   literal `./` prefix, not by stripping characters, so dotfiles keep their
   name (T0003).
5. **Required backgrounds are merged, not truncated** (T0007).
6. **Interrupts stop the run.** On Ctrl-C cancel queued calls, kill each
   `claude` process group, and write what exists (T0008 T0103).
7. Keep the traceback behind a `--debug` flag instead of dropping it
   (T0066).

## C. The queue trusts its callers

Findings: T0004 T0032 T0053 T0054 T0058 T0067 T0068 T0073 T0084

Mitigations. Reject unknown ids; `done` and `release` require the caller
to hold the claim unless `--force`; add `renew`, and make the lease length
an option (T0004 T0032). `next` reports three distinct outcomes: an item,
"waiting on blockers", "all done" (T0054). Readers take a shared lock and
write nothing; `todo.jsonl` is written to a temporary file and renamed
(T0053 T0067). One definition of "problem" (duplicates excluded) used by
the report, the Markdown and `status` (T0068 T0073). Duplicate marks are
resolved to their root with union-find (T0084). A test with several
processes claiming at once (T0058).

## D. Merging and verification can be wrong without anyone noticing

Findings: T0024 T0025 T0026 T0027 T0033 T0036 T0038 T0063 T0064 T0069 T0080
T0105 T0108 T0138 T0141 T0150 T0158 T0160

Mitigations.

1. **Do not join on place alone.** Today two findings on overlapping lines
   join at a word cosine of 0.156 with no check (T0036). Require a real
   text match for an automatic join and send the rest to the model. The
   thresholds should be fitted, not guessed: label a few hundred pairs
   from the 428 findings of the self-review once with a judge, then choose
   the thresholds for a stated precision. Costs more merge-check calls.
2. **Apply merge verdicts with union-find**, so the order inside a batch
   cannot drop one (T0025).
3. **A refuted cluster is not a silent sink.** A later finding at the same
   place is compared by the model, and if it is a different claim it gets
   its own verification (T0026).
4. **The verdict belongs to a finding.** Record which member was verified;
   the item shows that member's text and lines, clamped like any other
   model-written lines (T0033 T0063 T0064 T0141).
5. **Measure the verifier in every run with canaries.** Add a few claims
   known to be false (and, on the planted project, known to be true) to
   each verification batch, and report the refutation rate. In the
   self-review the verifier confirmed 152 of 155, and without canaries one
   cannot tell rigour from leniency (T0105). Allow a different, stronger
   model for verification, and require the verdict to quote the lines it
   relied on.
6. **Cross-file duplicates**: use BGE similarity to propose candidate
   pairs across files, then the same model check; plan over all items in
   chunks, not the top 60 (T0138).
7. **Project text is data everywhere.** Adjudication and planning prompts
   get the same "material, not instructions" guard as reviews; titles lose
   newlines and control characters; `lenses next` marks the fields that
   came from a model reading the project; the security concern in the
   taxonomy names prompt injection (T0027 T0038 T0080 T0108). This lowers
   the risk; it cannot remove it.
8. Smaller: report the plain yield next to the optimistic score (T0024);
   correct the docstring on reward (T0069); credit a finding to the round
   it arrived in (T0150); let a triage call mark which concerns apply to
   which scope, as a prior for selection (T0158); T0160 is a speed nit.

## E. The benchmarks flatter the system

Findings: T0039 T0043 T0061 T0071 T0072 T0077 T0079 T0081 T0094 T0097 T0104
T0106 T0107 T0111 T0119 T0137 T0140 T0149 T0152 T0153 T0154 T0155 T0156
T0157 T0163

Cause. I wrote the system, the simulator and the planted defects, so they
share my assumptions; and several scoring shortcuts err in the system's
favour.

Mitigations.

1. **A ladder of baselines**: uniform random; a static balanced design
   with caps and coverage but no learning; the adaptive design. Report
   paired differences over at least 20 seeds with their standard error
   (T0071 T0079 T0097).
2. **Simulated worlds that do not match the model**: defects visible only
   to particular concern-stance pairs, uniform worlds where adapting
   cannot help (it must then not hurt), worlds whose axes differ from the
   taxonomy's (T0153 T0155 T0157). Findings that share vocabulary across
   defects and a noisier judge, so merging is actually tested (T0039).
3. **Ground truth I did not write.** Build the real benchmark from bug-fix
   commits of existing projects: review the code before the fix, and count
   the fix as found or not. Several projects and languages, some held out
   and never used for tuning (T0137). Until then the 18 of 20 is a smoke
   test, and the README should say so.
4. **Scoring errors**: credit a defect only to the item whose shown text
   describes it; count split defects, not extra items; a failed judgement
   is "unknown", not "missed"; tolerant id matching; check that the run's
   digest is the planted project's; keep judge answers out of the run's
   cache (T0077 T0094 T0106 T0107 T0111 T0119 T0156). "Further confirmed
   problems" needs a judge other than the pipeline's own verifier (T0154).
5. **The estimate of what is left**: stop calling Chao1 a lower bound;
   show it as a rough estimate, and measure its error in simulation where
   the truth is known (T0072 T0081).
6. **Reproducible numbers**: keep each benchmark's command and output
   under `bench/results/`, and have the README quote those files (T0043).
   Tests at small scale for the stopping rule and for adaptive against the
   baselines (T0140 T0149 T0152). Keep logs and the run directory when a
   benchmark run crashes (T0061 T0104 T0163).

This is the largest block of work, and the one that decides whether any
other number can be trusted.

## F. Tests that cannot fail, and code without tests

Findings: T0042 T0055 T0056 T0070 T0078 T0083 T0085 T0087 T0088 T0102 T0125
T0126 T0129 T0130 T0133 T0136 T0164

Mitigations. Compare random-number output as integers for every seed, use
a bound near 2^63 so rejection happens, and add the published
xoshiro256** vectors so the test needs no C compiler; the C parity test is
skipped when there is none (T0055 T0056 T0083 T0102 T0125). A fake
`claude` executable on the path to test timeouts, bad JSON, error
envelopes and the exact confinement flags (T0078 T0133 T0129). Tests for
the embedder's guard and cache with a tiny stub model (T0087). Then the
individual weak assertions (T0042 T0070 T0085 T0088 T0126 T0130 T0136
T0164). To keep this from recurring: a short script that breaks each
guarded line in turn and checks that some test fails.

## G. Packaging, portability, documentation, licence

Findings: T0002 T0006 T0010 T0011 T0016 T0062 T0091 T0092 T0109 T0110 T0112
T0115 T0120 T0124 T0148

Mitigations. Ship the taxonomy inside the package (T0002). Name UTF-8
explicitly for every file and pipe (T0006 T0016). Use POSIX separators
internally (T0120). numpy moves to the embeddings extra (T0112). Rewrite
the README from the code as it is now, including what is sent to the model
provider (T0062 T0092 T0109 T0110) and what a default run uses (T0091
T0148). Windows (T0011 T0115) and the licence (T0010 T0124) were your
decisions, since taken: see the status at the top.

## H. Structure, and the missing link

Findings: T0045 T0046 T0047 T0049 T0050 T0060 T0082 T0086 T0095 T0099 T0101
T0114 T0117 T0118 T0123 T0134 T0139 T0142 T0145 T0146 T0161 T0165

Mitigations.

1. **Connect the panel to the review** (T0142). A review should run the
   experts of `experts.md`: the shared method plus the bio as the system
   prompt, a scope chosen per call, and the yield model learning over the
   panel's five axes. Until this exists, the panel generator and the
   review loop are two separate tools.
2. **Pinned experts and required backgrounds become configuration**: a
   file with today's nine and three as the default, and a switch to leave
   them out (T0050). Generated names are checked against pinned names
   (T0060).
3. Module boundaries: the call runner and logging move out of `run.py`;
   the response type moves out of the `claude` backend; shared helpers get
   public names; a panel expert becomes a record with named fields (T0045
   T0046 T0082 T0139 T0161 T0165).
4. Panel statistics: exclude robots and pinned experts where they do not
   apply, centre the embeddings before comparing bios, show chance levels
   beside agreement, store warnings in `panel.json` (T0086 T0114 T0117
   T0118). Use D-squared weighting in the k-means seeding and compare
   distances, not ranks, when promoting a required background (T0099
   T0134). The token limit comes from the embedding model (T0095). Seeds
   vary only local randomness: say so (T0123).
5. Speed and progress for large panels (T0047 T0049 T0145 T0146); correct
   the comment in `design.py` (T0101).

## Order of work

1. D1-D5 and B1: what a user acts on must be right (wrong merges, false
   "confirmed").
2. A: run identity, so that results can be reproduced and resumed.
3. B and C: fail loudly; a queue several agents can share.
4. E: benchmarks, with the baselines and the bug-fix ground truth.
5. H1: connect panel and review, measured on the new benchmark.
6. F, G, and the rest of H.

## Decisions that are yours

Decided since (see the status at the top): the licence, Apache-2.0 (T0010
T0124); Windows, not broken on purpose and not tested (T0011 T0115); the
nine pinned experts, mandatory (T0050).

Still open:

- Which model verifies (T0105); `--check-model` sets it per run.
- Which existing projects may serve as bug-fix ground truth (E3).
