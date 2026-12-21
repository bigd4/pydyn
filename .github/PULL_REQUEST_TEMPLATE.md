## Change and scope

<!-- Link the issue, roadmap ID and relevant architecture sections if applicable.
Describe a user operation and the result before and after this change.
Include exclusions and prerequisites.
Credit source authors and commits for reused work. -->

## Verification

<!-- Give the tested commit, commands, results, skips and unresolved failures.
For roadmap code, include the full-suite run before requesting formal review.
For other changes, follow the testing matrix. For docs, check content and diff. -->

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
Keep all three rows for changes affecting public API behavior, scientific
correctness or shared runtime contracts. For other PRs keep applicable rows.
Gather independent verdicts before sharing findings. Include any combined
tree and its source commits. -->

| Review | Reviewer | Workflow and expected result | Evidence and verdict |
| --- | --- | --- | --- |
| Implementation and contracts | | | |
| User workflows | | | |
| Integration and call order | | | |

<!-- The coordinator matches evidence to requirements and records gaps.
Separate blockers and pending checks from accepted limitations and later work.
For fixes, cite the reviewed head, changes, rechecks and reused evidence.
State the final verdict and revision. The project owner performs the merge. -->
