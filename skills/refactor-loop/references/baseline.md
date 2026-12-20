# Baseline reference

The baseline is the evidence that behavior did not change. Build it before the first edit.

## Finding the checks

1. Read the repository's own instructions (`AGENTS.md`, `README`, `CONTRIBUTING`) for the real test command and runner. Do not assume `pytest` when the project uses `unittest`, nor `npm test` when it uses something else.
2. Prefer the narrowest check that actually covers the scope: the specific test module or suite over the whole repository.
3. Also note cheap whole-repo checks that catch structural breakage: byte-compilation, type checking, lint with the project's own config, a build.
4. Map scope to coverage explicitly: for each file in scope, which check exercises it. Files with no coverage are the risky part of the refactor and must be named in the report.

## Running it

- Run before any edit. Record working directory, exact command, exit code, and counts (passed / failed / skipped). Skips matter: a skipped test covers nothing.
- A failing baseline is still a baseline. Record which checks fail *before* your change and keep them failing the same way; never silently "fix" them as part of the refactor.
- If a check cannot run (missing weights, external service, long runtime, missing dependency), do not install anything to force it. Record it as unverified and say why.

## When the scope has no check

Options, in order of preference:

1. **Characterization tests.** Write tests that assert what the code does *today*, not what it should do. Run them against the unmodified code first - they must pass before you refactor. Keep them in the project's existing test location and style. A characterization test that only passes after the refactor is proof of a behavior change, not of correctness.
2. **Read-only observation.** Where tests are impractical, record current outputs for representative inputs (a CLI run, a pure-function probe in a scratch directory) and diff them after each step. Say clearly that this is weaker than a test.
3. **Stop.** If neither is possible, do not refactor blind. Report that the scope is unverifiable and what would be needed.

Never count "I read the code carefully" as a baseline.
