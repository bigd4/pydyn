## Change and scope

<!-- Link the issue, roadmap ID and relevant architecture sections if applicable.
Describe a user operation and the result before and after this change.
For each added abstraction, copy, synchronization or runtime check, explain
which supported workflow needs it and what would happen without it.
Group related changes or link the reasoning in the issue.
Include exclusions and prerequisites.
Credit source authors and commits for reused work. -->

## Verification

<!-- Follow "Choose tests by risk" in CONTRIBUTING.md for every PR.
Name the affected workflows and callers. Explain the level selected
(docs/comments/templates only, local, subsystem, or broad/uncertain).
Give the tested revision, commands, results, skips and unresolved failures.
For reused checks, cite the revision and explain why the results still apply.
For joint integration, link the full run on the final combined tree or mark
it pending. Identify the input commits and tree ID. -->

## Scientific and performance evidence

<!-- Delete this section if inapplicable. Identify the reference, model,
precision, predeclared limits, device count and actual execution path.
For roadmap work, cite the applicable checks in TESTING.md, affected
combinations and outstanding qualification. Separate observations
from inferences and full-step measurements from kernel or batch throughput.
Include new-process restart checks when state or output can change. -->

## Compatibility and rollback

<!-- Describe migration, checkpoint support, documentation and how to revert.
Keep private inputs, credentials and machine-specific logs out of the PR. -->

## Review handoff

<!-- Follow "Independent review" and "Review scope and stopping rule" in
CONTRIBUTING.md. Name the base, head, current requirements and review scope.
At any test level, keep all three rows for code affecting public API behavior,
scientific correctness or shared runtime contracts. For other PRs keep
applicable rows. Gather independent verdicts before sharing findings.
Include any combined tree and its source commits. -->

| Review | Reviewer | Workflow and expected result | Evidence and verdict |
| --- | --- | --- | --- |
| Implementation and contracts | | | |
| User workflows | | | |
| Integration and call order | | | |

<!-- The coordinator matches evidence to requirements and records gaps.
Separate blockers and pending checks from accepted limitations and later work.
For fixes, cite the reviewed head, changes, rechecks and reused evidence.
State the final verdict and revision. The project owner performs the merge. -->
