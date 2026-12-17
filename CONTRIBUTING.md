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
  are inferred. Exclude cases that require corrupting internals or violating
  the public contract without a supported way to reach the condition.
- For a roadmap **code** PR, run `python -m pytest tests/ -q` once on the
  candidate before requesting formal review. This applies to each State
  code PR and to the aggregate PR. For review fixes, rerun the
  affected checks. Repeat the full suite if the fix introduces broader
  regression risk. For documentation and GitHub templates alone, check
  content, links, template structure and the diff.
- Plan [roadmap acceptance](TESTING.md#roadmap-acceptance) separately from
  pytest. Record references and limits before measuring candidates. Run
  costly model, long-run and multi-GPU checks for affected combinations only,
  including downstream users of a changed shared contract. Record a P18
  decision per combination. A passing suite alone grants no production default.
- Report the revision, commands, outcomes, skips and environment blockers.
  Identify any earlier revision whose results still apply. A blocked or
  incomplete run remains open. See [TESTING.md](TESTING.md) for test setup.
- The reviewer independently checks the diff against the issue and reproduces
  the critical behavior on the named revision. Verify affected workflows even
  with a new option disabled.

## Review scope and stopping rule

For each PR, identify the base and head commits, the user workflows, the
acceptance criteria due now and any agreed changes to existing guarantees.
Use the issue, manuals and applicable [roadmap checks](TESTING.md#roadmap-acceptance).
Follow the impact into shared callers. Give delegated reviewers the same
scope and any previous findings. A broader audit is a separate assignment.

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
and report blockers and pending checks together. If all required checks are
satisfied and no blocker remains, say so, hand off to the owner and stop.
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
