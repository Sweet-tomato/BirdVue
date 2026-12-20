---
name: refactor-loop
description: Use when restructuring existing code without changing its observable behavior - extracting functions, splitting modules, removing duplication, renaming, simplifying conditionals, or untangling dependencies. Load before editing any file; it defines the baseline-first loop and points to the per-situation references.
---

# Behavior-preserving refactoring loop

Refactoring means changing structure while keeping observable behavior identical. If the task asks for a behavior change, say so and treat it as a separate change, not part of the refactoring.

## Core loop

1. **Fix the scope.** Name the exact files, modules or call paths in scope, and what counts as "observable behavior" here: public API shape, return values, raised errors, written files, emitted logs that something depends on, DB or network calls.
2. **Pin the baseline.** Find the checks that already cover the scope and run them *before* touching anything. Record working directory, exact command, exit code and the pass/fail counts. A refactor with no green baseline is not verifiable - see `references/baseline.md`.
3. **Pick one step.** One named refactoring at a time, each small enough to review and revert on its own. See `references/catalog.md` for the mechanics and the risk of each kind.
4. **Apply it minimally.** Follow the surrounding conventions. Do not reformat untouched code, do not rename things outside scope, do not "fix" bugs you notice - record them instead.
5. **Re-run the same checks.** The same commands as the baseline, compared against the baseline numbers. Any new failure means revert or fix before continuing, never "explain away".
6. **Repeat or stop.** Keep the tree green between steps. Stop when the stated goal is met or when the next step would change behavior.
7. **Report.** Structure changed, behavior deliberately unchanged, commands with exit codes, and everything you could not verify.

## Hard boundaries

- No behavior change. Bug fixes, performance changes with semantic effect, new features and API breaks are out of scope; report them as findings.
- No baseline, no edit. If the scope has no usable check, either add characterization tests first (`references/baseline.md`) or stop and tell the user what is unverifiable.
- No production. No deploy, restart, migration, traffic, secret or credential operation; no editing production configuration.
- No git side effects unless the user asked in this session: no commit, branch, push, reset, checkout, stash, clean.
- Never report an unrun check as passed. Use "未验证" / "not verified" and say what blocks it.

## Which reference to read

| Situation | Read |
|---|---|
| Deciding what to run as the baseline, or the scope has no tests | `references/baseline.md` |
| Choosing and performing a specific refactoring safely | `references/catalog.md` |
| Writing the final report, or judging whether the goal is met | `references/reporting.md` |

Read only the reference the current step needs.
