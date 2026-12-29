# Contributing to PyDyn

Use [GitHub issues](https://github.com/bigd4/pydyn/issues) to coordinate work and
pull requests to review changes. The [refactoring roadmap](docs/roadmap.md)
describes the planned work. The [manuals](docs/README.md) describe today's
interfaces. For an ordinary fix, start with the user workflow and the
[testing matrix](docs/developer_manual.md#testing-matrix).

## Pick up a roadmap task

1. Search open and closed issues and PRs for the task ID. Use one tracking issue
   per active task. Include the ID in its title, for example `[P01] Validate neighbor coverage`. Use the defect, feature or performance
   form that best fits the work.
2. Use the tracking issue as the task specification. Cite affected sections
   of the [architecture specification](docs/architecture.md), for example
   S04 and S05 for P01. Record the public workflow, scope, dependencies,
   acceptance criteria and rollback. Check the actual base and prerequisite
   commits. Mention source commits and authors when reusing code, including
   partial ports.
3. Name the implementer and [independent reviewers](#independent-review).
   Keep implementation and review separate. Use a separate worktree and branch
   for each PR. Fetch the current target branch before creating the worktree.
   Keep existing checkouts and uncommitted changes intact.
4. Open a draft PR and link the issue. Use more than one PR if the pieces have
   independent acceptance criteria. Link all of them and close the issue only
   when its full scope is complete.

## Coordinate across sessions

Use the five roadmap stages to reassess progress. Schedule work by the
prerequisites of each task. For example, start P05 and P06 alongside the
initial fixes, then verify the shared Verlet program with real NEP and
HotPP before freezing its interfaces. Once their respective prerequisites
hold, independent sampling, memory planning and distributed work can
proceed in parallel. Qualify NEP and HotPP separately on multiple GPUs.
Keep a working reference at each stage. If an experiment fails, record
which paths remain usable and which dependent work is blocked.

For P07a, target the small P07a1–P07a5 PRs at a temporary State integration
branch. Link each review and tested commit from the tracking issue. Keep
any temporary forwarding on that branch, backed by the same storage.
The aggregate PR to `main` must remove the forwarding, migrate callers and
both manuals, and verify the combined single-GPU path including restart.
Use a separate checkout and independent review for the aggregate as well.
The project owner performs all merges, including into the integration branch.

Keep the latest handoff on the issue and the evidence on the PR. A project
board can mirror this information. A new contributor should be able to resume
from the issue and the repository without access to a particular chat.

| Stage | What to record before moving on |
| --- | --- |
| Proposed | Scope, dependencies, user-visible outcome and how to verify it |
| Ready | Confirmed prerequisites, implementer, review assignments and available test resources |
| In progress | Branch, base commit, draft PR and any overlapping work |
| Independent review | Exact candidate, developer verification, workflows checked in each round, findings and gaps |
| GPU validation | Applicable scientific checks, resource allocation and results, or why this stage is inapplicable |
| Awaiting merge | Reviewed revision, resolved findings, remaining limitations and rollback |
| Done | Merged PR, resulting commit and any follow-up issues |

For a blocker, record the last successful step, missing resource or decision,
and who can resolve it. When changing sessions, update the issue with the
current stage, head commit, outstanding checks and next action. Recheck the
live PR and branch before resuming. At each phase boundary, revisit open
tasks and close or split those whose assumptions have changed.

## Design and defect checks

Start with an observable result and an independent way to check it. Work
from the actual target revision. Link its guidance when handing off work
across checkouts, especially when testing or review policy has changed.

- **Justify added complexity and cost.** For each new abstraction, copy,
  synchronization or runtime check, identify the supported workflow that
  needs it and the concrete consequence of leaving it out. Explain the
  reason once in the issue or PR for changes that serve the same purpose.
  For example, an observer that stores a borrowed NEP force array would
  lose the previous frame when NEP overwrites the buffer. Copy to retain a
  frame. An integrator that finishes reading it before reuse can borrow it.
  Reviewers should check that the work is confined to where it is needed.
- **Reproducible defect.** Where feasible, reproduce the failure on the old
  revision through a supported interface before editing. Save the smallest
  useful regression, fix the cause and verify the same case and a nearby
  control. If reproduction is blocked, record what the evidence establishes
  and what remains open. For a behavior-preserving refactor, capture the
  existing behavior first.
- **Consequential design choice.** When alternatives change a scientific
  guarantee, a public interface or a costly implementation, identify a normal
  workflow that could disprove each proposal. For example, would a diagnostic
  read after preparation change the next step? If independent proposals help,
  collect them before sharing conclusions. Compare their predictions against
  the same contract and evidence. Record the decision and any change to
  acceptance on the issue. Design discussion cannot replace independent PR
  review. When repeated fixes fail, test their shared assumption first.
- **Competing optimizations.** If a small prototype can resolve a real
  performance question, give independent implementers the same baseline,
  workload, correctness checks and resource budget. Isolate their worktrees.
  Keep a working baseline as an option. Reject scientific regressions first,
  then have an independent evaluator [compare matched runs](#schedule-gpu-validation)
  on the same GPU allocation. Record the trade-off or an inconclusive result
  and keep prototypes out of the production path until qualified.

## Verify the change

- During development, batch related edits and run focused checks. Exercise
  supported operations, including foreseeable configuration mistakes. State
  how the user triggers a problem, what you observed and which consequences
  are inferred. Exclude cases that require corrupting internals or violating
  the public contract without a supported way to reach the condition.
- For every PR, including roadmap work, choose [tests by risk](#choose-tests-by-risk).
  Identify affected callers and workflows, including existing behavior with
  an optional feature disabled. Explain the choice in the PR.
- Plan [roadmap acceptance](TESTING.md#roadmap-acceptance) separately from
  pytest. Record references and limits before measuring candidates. Run
  costly model, long-run and multi-GPU checks for affected combinations only,
  including downstream users of a changed shared contract. Record a P18
  decision per combination. A passing suite alone grants no production default.
- Report the revision, commands, outcomes, skips and environment blockers.
  Identify any earlier revision whose results still apply. A blocked or
  incomplete run remains open. See [TESTING.md](TESTING.md) for test setup.

### Choose tests by risk

For a PR that will land independently, use the highest applicable level.
A one-line unit conversion shared by several drivers can require a full run.
See the [testing matrix](docs/developer_manual.md#testing-matrix) for examples.

| Impact | Verification |
| --- | --- |
| Only documentation, comments or templates change | Check content, links, structure and diff. Skip code tests. |
| Local change with known callers and unchanged surrounding contracts | Exercise the public entry point and the closest regression. |
| Shared behavior changes within one identifiable subsystem | Test the affected subsystem and its callers, covering existing and new workflows. |
| Shared behavior changes across subsystems or the affected callers are uncertain | Run `python -m pytest tests/ -q` once on the candidate before formal review. |

**Joint integration.** When related code PRs are planned for one combined
delivery, identify the group in each PR. Check each PR's affected workflows
and callers before review. Run the full suite once for the group on the
final combined tree before merging it into `main`. Record input commits,
tree ID and results in the linked PRs. If a PR will land separately,
reassess it using the table. For an exploratory combination in
[round three](#independent-review), focused interaction checks suffice.

**Fixes and reuse.** After a fix, reassess risk and recheck the finding and
affected workflows. Repeat a full run only if the change or new evidence
reveals broader regression risk. Reuse passing checks across review rounds
when the relevant code, tests and environment still match. Cite the tested revision and
explain why the evidence applies. Separate PR results cannot substitute
for verification of the combined tree.

## Independent review

Use three rounds for code changes that affect public API behavior, scientific
correctness or shared runtime contracts. This includes fixes and opt-in paths.
The [test level](#choose-tests-by-risk) does not change the number of
required rounds. Identify the affected contract and review assignments
in the PR.

Assign each round to a different person or agent who did not implement the
change. Give them the same base, head, scope, requirements and dependencies.
Each reviewer selects a supported workflow, records the expected result and
checks it on the named revision. Start agents in fresh contexts. Let reviewers
choose their own cases and save an initial verdict before sharing earlier
findings or conclusions. Then compare the evidence and recheck known issues.

1. **Implementation and contracts.** Check the diff against the issue and
   trace the change through affected callers.
   Reproduce the critical behavior, including existing paths with the option
   disabled where applicable.
2. **User workflows.** Start from the public interface. Vary a normal way to
   use it and compare the consequences against an independent control. For
   example, pass a model directly or through an evaluator and check that
   logging the initial force cannot change the next step.
3. **Integration and call order.** Exercise an affected caller on the PR head.
   For example, when a new mapping makes two routes eligible without a
   default, implicit reads must report ambiguity both before and after an
   explicit read. When related PRs interact, also check their combined tree
   in isolation. Record the input commits and tree. Distinguish failures on
   one head from failures in combination.

The coordinator maps each current requirement to the workflows and evidence
in the PR. Check for shared assumptions and fill gaps with focused checks.
Resolve disagreements against the contract. Missing required evidence stays
pending. A clean round cannot waive the next one. Reuse applicable results,
including any full run. After fixes, recheck the affected work
under the [stopping rule](#review-scope-and-stopping-rule) and record which
earlier evidence applies to the new head.

## Review scope and stopping rule

For each PR, identify the base and head commits, the user workflows, the
acceptance criteria due now and any agreed changes to existing guarantees.
Use the issue, manuals and applicable [roadmap checks](TESTING.md#roadmap-acceptance).
Follow the impact into shared callers. Apply the same scope and stopping
rule to delegated reviews. A broader audit is a separate assignment.

**Assess practical impact and repair cost.** Consider these questions
before recommending a fix.

- Can a supported built-in model or workflow trigger it in normal use?
- Can a user encounter it through the documented API, including with a
  custom model or a foreseeable configuration mistake?
- Does it require multiple independent failures, incomplete recovery or
  an unusual combination of otherwise supported operations?
- Do the consequences justify the added complexity, runtime overhead and
  long-term maintenance cost of the proposed fix?

Fault injection is useful when it models a credible failure on a supported
path. Rarity alone cannot excuse a broken guarantee, a silent error in
scientific results or loss of committed state. Choose the simplest fix that
preserves the required behavior. Where the current contract allows it,
consider documenting a limitation or scheduling a follow-up.

| Disposition | When to use it |
| --- | --- |
| Block merge | A current requirement fails or the change regresses a supported workflow. This includes wrong scientific results, silent history loss and failures in affected callers. An existing defect also blocks if it defeats the task's acceptance criteria. |
| Verification pending | Required evidence is missing or inconclusive. Name the check and what would resolve it. Keep the decision open even if no defect was found. |
| Document a limitation | The current contract permits the restriction and the unsupported case is rejected clearly and safely. A new rejection of a promised workflow needs an agreed change of scope. |
| Follow up separately | Link later capabilities to their roadmap task. Record unrelated existing defects separately. A hypothetical failure without a reachable workflow or an explicit guarantee does not block this PR. |

For each blocker, cite the requirement, user action or configuration,
observed failure or decisive code path, and consequence. Mark inferred
effects explicitly. For example, P02 must restore a registered pressure
controller's progress from the driver NPZ on a fresh, matching configuration.
Automatic reconstruction of the controller is due in R06.

After fixes, check the new head against the reviewed revision, recheck
the original findings and cover affected callers. Reuse valid evidence.
Expand only when a relevant change, new evidence or an explicit request
warrants it. Explain what changed. Complete the feasible checks in scope
and report blockers and pending checks together. Once all required rounds
and checks are complete and no blocker remains, hand off to the owner and stop.
A review can finish with zero findings. Follow-ups alone do not reopen it.

## Schedule GPU validation

Coordinate one GPU schedule across active tasks, including full-suite runs.
Reserve all participating devices together for a multi-GPU job. Keep other
jobs off the allocation and separate profiling from throughput runs. Use
scheduler exclusivity with shared/default CUDA compute mode so tests and
child processes can use the same allocated GPU. Treat an allocation failure
as blocked coverage and record the missing checks.

For performance claims, record the imported source and binary revisions,
hardware, precision, model fingerprint, initial state, ensemble, time step,
output cadence and actual execution path. Interleave matched runs. Report
complete-step wall time, dispersion, peak memory and scientific agreement.
Report kernel timings and independent-system throughput separately.

Publish a reproducible description and sanitized results. Keep credentials,
personal paths, private models, internal reports, scheduler details identifying
users and raw machine logs outside the repository and public issues.

## Hand off for merge

Update the affected English and Chinese manuals and examples when behavior
changes. Explain breaking changes, replacements, supported checkpoint
versions and rollback. Only the project owner merges. Leave automatic merging
off and never push directly to `main`.

## Maintain agent instructions

Keep [the repository entry point](AGENTS.md) focused on shared decisions and
links to the relevant local instructions. Put implementation detail in the
developer manuals and repeatable checks in the API, tests or tools. Preserve
unique scientific constraints when consolidating text. Update links in the
same change. When integrating work based on older instructions, move each new
rule to the owning section before resolving the old root-file diff.

Codex [loads project instructions](https://developers.openai.com/codex/guides/agents-md/)
from the root down to the starting directory. A root session needs explicit
links to module instructions. After changing guidance, check those links and
the size of every project path. This example counts bytes on disk plus blank
lines between files against the default 32 KiB budget. Run it from the root
with this repository's normal `AGENTS.md` names and no local overrides.

```bash
python - <<'PY'
from pathlib import Path
from subprocess import check_output

files = check_output(["git", "ls-files", "-co", "--exclude-standard", "-z",
                      "--", "AGENTS.md", "*/AGENTS.md"])
paths = [Path(name.decode()) for name in files.split(b"\0") if name]
sizes = {path.parent: path.stat().st_size for path in paths if path.is_file()}
if Path(".") not in sizes:
    raise SystemExit("Missing root AGENTS.md")
oversize = False
for directory in sorted(sizes):
    total = sizes[directory] + sum(sizes[p] + 2 for p in directory.parents if p in sizes)
    print(total, directory)
    oversize |= total > 32 * 1024
raise SystemExit(oversize)
PY
```

For substantial reorganizations, try the old and new guidance on the same
historical workflows in separate fresh contexts. Keep the source revision,
questions and model fixed. Decide the checks in advance and compare answers
without revealing the variant. Check for lost scientific constraints,
misapplied future requirements and unnecessary GPU work before comparing cost.
