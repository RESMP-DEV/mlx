<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/mlx

## What matters

- MLX is an array framework for machine learning on Apple silicon; this checkout is the RESMP-DEV research fork, not an upstream contribution venue.
- Composable function transformations (autodiff, vectorization, graph optimization), lazy computation, and unified memory are core properties a change must preserve.
- The Python API closely follows NumPy and the C++/C/Swift APIs mirror it, so an API change needs the mirrored surface considered.
- Code comments stay concise, usually 1-2 lines, avoid redundant inline commentary, and use ASD-STE100 Simplified Technical English.
- New features and bug fixes require automated tests validating intended behavior and preventing regressions.

## Blocking

- A change that adds a new feature or bug fix without a corresponding automated test.
- A change that may impact performance without benchmark results for both the main branch and the pull request, including scripts and reproduction steps.
- A change that prepares an upstream patch, upstream pull request body, or contribution draft against `ml-explore/mlx`.

## Accepted

- The no-upstream policy is deliberate: work is pushed to `origin` (`RESMP-DEV/mlx`), upstream and vendor remotes stay fetch-only, and upstream review comments are never answered.
- AI-assisted work is allowed; the author remains fully accountable for every submitted line.
- CI on this fork's pull requests needs maintainer approval before it runs; local verification is the reviewer's evidence.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `python3 python/tests/run.py` passes on the change.
- `pre-commit run --all` passes on the change.
