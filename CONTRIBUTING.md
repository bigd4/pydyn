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
3. Name an implementer and a different reviewer. An agent implementing the change
   cannot serve as its independent reviewer. Use a separate worktree and branch
   for each PR. Fetch the current target branch before creating the worktree.
   Keep existing checkouts and uncommitted changes intact.
4. Open a draft PR and link the issue. Use more than one PR if the pieces have
   independent acceptance criteria. Link all of them and close the issue only
   when its full scope is complete.

## Coordinate across sessions

Keep the latest handoff on the issue and the evidence on the PR. A project
board can mirror this information. A new contributor should be able to resume
from the issue and the repository without access to a particular chat.

| Stage | What to record before moving on |
| --- | --- |
| Proposed | Scope, dependencies, user-visible outcome and how to verify it |
| Ready | Confirmed prerequisites, implementer, independent reviewer and available test resources |
| In progress | Branch, base commit, draft PR and any overlapping work |
| Independent review | Exact candidate, developer verification, findings and requested changes |
| GPU validation | Applicable scientific checks, resource allocation and results, or why this stage is inapplicable |
| Awaiting merge | Reviewed revision, resolved findings, remaining limitations and rollback |
| Done | Merged PR, resulting commit and any follow-up issues |

For a blocker, record the last successful step, missing resource or decision,
and who can resolve it. When changing sessions, update the issue with the
current stage, head commit, outstanding checks and next action. Recheck the
live PR and branch before resuming. At each phase boundary, revisit open
tasks and close or split those whose assumptions have changed.

## Verify the change

- During development, batch related edits and run focused checks. Exercise
  supported operations, including foreseeable configuration mistakes. State
  how the user triggers a problem, what you observed and which consequences
  are inferred.
- For a roadmap **code** PR, run `python -m pytest tests/ -q` once on the
  candidate before requesting formal review. For review fixes, rerun the
  affected checks. Repeat the full suite if the fix introduces broader
  regression risk. For documentation and GitHub templates alone, check
  content, links, template structure and the diff.
- Report the revision, commands, outcomes, skips and environment blockers.
  Identify any earlier revision whose results still apply. A blocked or
  incomplete run remains open. See [TESTING.md](TESTING.md) for test setup.
- The reviewer independently checks the diff against the issue and reproduces
  the critical behavior on the named revision. Verify affected workflows even
  with a new option disabled. Recheck the actual revision after changes.

## Schedule GPU validation

Reserve a GPU or an entire multi-GPU allocation for one measurement at a time.
Coordinate the time window with the other active tasks. Run profiling and
throughput measurements separately. Use scheduler exclusivity with a CUDA
compute mode that lets tests and child processes share their allocated GPU.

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
