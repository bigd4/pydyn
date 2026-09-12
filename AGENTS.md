# Repository Instructions

## Repository hygiene

- Commit reproducible automated tests under `tests/` when they protect public
  behavior, scientific definitions, or regression-prone implementation details.
- Do not commit generated benchmark output, timing dumps, local validation
  results, logs, private-model test artifacts, model weights, checkpoints, or
  other machine-specific evidence.
- Do not commit internal development reports, handoffs, review notes, or planning
  artifacts. Keep `docs/superpowers/` local and untracked.
- Put durable user-facing behavior in the user manuals and stable implementation
  contracts in the developer manuals. Add a separate design document only when
  the project owner explicitly approves it as maintained documentation.

## Capturing collaboration decisions

- When discussion establishes an agreed, durable repository-wide constraint,
  workflow convention, or design invariant, update the relevant `AGENTS.md`
  immediately in the same branch or merge request so later contributors do not
  lose that context.
- Record only confirmed and reusable rules. Do not copy transient discussion,
  task-specific details, experimental results, or unapproved proposals into
  `AGENTS.md`; place detailed stable designs in the maintained manuals or an
  explicitly approved design document.
- Revise or remove the corresponding instruction when a decision is superseded.

## Merge request boundary

- Agents may create branches, commits, pushes, and merge requests for requested
  work.
- Agents must stop after creating or updating a merge request. Do not merge it,
  enable automatic merging, or push directly to `main`; the project owner performs
  the merge.
