# Working on PyDyn

PyDyn runs molecular simulations on GPUs. Optimize for one large system
evolving for a long physical time with a real NEP, HotPP or comparable
potential. Keep physical algorithms composable in Python. Small systems and
empirical potentials are useful controls. Offline NumPy readers do not
provide a CPU simulation backend.

## Start with the task

- Check the checkout, intended base and local edits. When resuming, verify
  the live issue, PR and tested revisions. Old handoffs may describe another
  branch. Protect existing work. For roadmap PRs use a separate branch and
  worktree per PR as described in [Contributing](CONTRIBUTING.md#pick-up-a-roadmap-task).
- Identify the supported operation, what should change, what must stay the
  same and how to tell. For a substantial change, state these briefly before
  editing. Resolve facts from the repository. Ask the owner about unresolved
  choices that change scientific meaning or the public contract.
- The [user manual](docs/user_manual.md) and [developer manual](docs/developer_manual.md)
  describe current behavior. The [architecture](docs/architecture.md)
  ([中文](docs/architecture_zh.md)) defines cross-module contracts. The
  [roadmap](docs/roadmap.md) orders work by dependency. Apply requirements at
  their assigned stage. Cite the affected section IDs in the issue and PR.
- Use [design and defect checks](CONTRIBUTING.md#design-and-defect-checks)
  for competing designs, reproducible bugs and performance experiments.
  Keep routine changes focused. Prefer a fix at the first incorrect decision.

## Find the relevant rules

Read the rows that apply **before editing or reviewing**, including affected
callers. Open linked local instructions explicitly when starting at the root.
For changes spanning modules, combine the relevant rows. Paths below are
relative to this directory.

| Work | Read first | Check |
| --- | --- | --- |
| State, units, field effects, MD / MC / FIRE boundaries | [Shared contracts](pydyn/AGENTS.md) · [S01–S03](docs/architecture.md#s01-responsibilities-and-dependencies) | Owners, aliases, clocks, event order |
| Force routing, composition, NEP, HotPP, spin fields, bias adapters | [Forces](pydyn/forces/AGENTS.md) · [S04](docs/architecture.md#s04-force-requests-and-reuse) | Requests, invalidation, result lifetime |
| Search, shared neighbors, images, sampling pairs | [Neighbors](pydyn/neighbors/AGENTS.md) · [S05](docs/architecture.md#s05-neighbors-and-model-inputs) | Physical cutoffs, current geometry, capacity |
| Integrators, callbacks, preparation, CUDA, compiler | [Dynamics](pydyn/dynamics/AGENTS.md) · [S06](docs/architecture.md#s06-preparation-and-gpu-execution) | Operator order, fallback, stream and graph ownership |
| Classical MTK, pressure targets, initial temperature, spin estimators | [Ensembles](pydyn/dynamics/ensembles/AGENTS.md) · [NPT](docs/developer_manual.md#directional-npt-development-notes) | Coupling, units, reference state |
| Ring polymers, COM pressure, PILE-L, centroid restraints | [PIMD](pydyn/dynamics/pimd/AGENTS.md) · [fixed](docs/developer_manual.md#fixed-cell-ring-polymer-dynamics) and [variable cell](docs/developer_manual.md#variable-cell-ring-polymer-dynamics) | Bead layout, centroid, pressure, random streams |
| Sampling, pyGAS, Torch handoff | [Bias](pydyn/bias/AGENTS.md) · [S07](docs/architecture.md#s07-plugins-and-scientific-history) | History, physical packet, output, upstream ownership |
| Startup, failures, output and restart | [Driver boundaries](pydyn/AGENTS.md#progress-and-restart) · [S08](docs/architecture.md#s08-failure-and-restart) | P02 driver NPZ, pending loads, fresh-process continuation |
| Multi-GPU, performance or storage | [S09–S11](docs/architecture.md#s09-distributed-execution-target) · [scientific acceptance](TESTING.md#scientific-acceptance) · [negative results](docs/developer_manual.md#negative-optimization-results-and-cleanup-policy) | Actual execution path, complete-step cost, peak memory |

For sampling workflows use the bundled skills for [PyDyn execution](agents/skills/pydyn-sampling/SKILL.md),
[pyGAS models, export and analysis](agents/skills/pygas-workflow/SKILL.md)
or [GPUMD deployment](agents/skills/gpumd-gpu-sampling-wsl/SKILL.md).

## Preserve scientific behavior

- Keep one ordered physical program and one commit policy across execution
  paths. Separate model definitions, trajectory bindings and individual
  results. Diagnostics, warmup and rejected trials must leave scientific
  history intact. Separate observation, control and output.
- For each new abstraction, copy, synchronization or runtime check, name
  the [supported workflow and consequence of omitting it](CONTRIBUTING.md#design-and-defect-checks).
  Apply the same test to other work added to the step loop.
  Validate inputs where they enter or change. Reuse a check only while its
  assumptions hold. Unknown providers and overrides retain checked execution.
- Keep cached result validity, storage lifetime and neighbor safety separate.
  Protect borrowed data. A step number cannot certify geometry. Restore
  scientific state without serializing execution plans or device pointers.

## Verify and hand off

- Before writing, choosing, running or delegating a review test, identify a
  supported user operation or foreseeable configuration error that reaches
  the behavior. Exclude deliberate internal corruption, contract violations
  and artificial extremes without a supported path.
- [Choose tests by risk](CONTRIBUTING.md#choose-tests-by-risk) on the target
  revision. Check affected callers, including with new features disabled.
  For documentation only, check content, structure, links and diff. Skip
  code tests. Use [the test environment](TESTING.md#test-environment) for
  isolated real Torch checks and [coordinate GPUs](CONTRIBUTING.md#schedule-gpu-validation).
  [Scientific qualification](TESTING.md#roadmap-acceptance) is separate.
- Changes to public API behavior, scientific correctness or shared runtime
  contracts require [three independent reviews](CONTRIBUTING.md#independent-review)
  at every test level. Use different reviewers independent of implementation,
  fresh contexts and independent initial verdicts. Pass on the same
  [scope and stopping rule](CONTRIBUTING.md#review-scope-and-stopping-rule).
  State the trigger, evidence and consequences for each finding. Weigh
  the cost of a fix against its impact. Distinguish observations from
  inferences, blockers from pending verification and later work.
- Use GitHub `bigd4/pydyn` for new work. GitLab keeps historical discussions.
  For requested work agents may branch, commit, push and open PRs. Record
  tested revisions, evidence, gaps and next action in the linked issue and
  PR. **Only the owner merges. Never push to main or enable auto-merge.**

## Maintain the repository

- Support Python 3.10+ in code, packaging and installation instructions.
  Keep skills portable. Keep personal setup, machine paths, models, raw
  logs, generated outputs, validation evidence, internal plans, handoffs and
  reviews untracked. This includes `benchmarks/`, `neighbor.out` and
  `docs/superpowers/`. Put reusable checks in `tests/` or `tools/`.
- Update the English and Chinese user manuals for public behavior, developer
  manuals for implementation contracts and architecture texts for changed
  cross-module contracts. A new maintained design document needs owner
  approval. Keep notebooks executable with portable inputs, explicit units,
  cleared outputs and a model-free teaching path. Keep pyGAS assets external.
- Enforce repeatable constraints through APIs, tests or tools in the same
  change. Document the rationale with its owner. Keep local guidance short,
  link existing references and replace superseded rules. Change this root
  file only for repository-wide decisions or navigation. [Check the instruction
  paths](CONTRIBUTING.md#maintain-agent-instructions) after changes.
