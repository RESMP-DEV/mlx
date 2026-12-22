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

- A change that adds or edits a model reference (a Hub id or a local path) without a pinned commit SHA (`ORG/NAME@<40 hex>`) or, for a local path, an artifact attested with `model-hash attest`; an unpinned name resolves to whatever the branch holds today.

```openrabbit
rules:
  - id: model-ref-needs-commit-sha
    paths: ["**/*.py", "**/*.sh", "**/*.yaml", "**/*.yml", "**/*.toml", "**/*.json"]
    forbid: '(?i)^\s*(export\s+)?(model|model_id|model_path|model_name|model_dir|model_repo|base_model|repo_id|hf_repo)\s*[:=]\s*["'']?[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*["'']?\s*(#.*)?$'
    severity: medium
    message: a model reference without a pinned commit SHA (ORG/NAME@<40-hex>) resolves to whatever the branch holds today
```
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
