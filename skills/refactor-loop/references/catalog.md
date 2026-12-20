# Refactoring catalog

One named step at a time. For each, the invariant you must preserve is listed first.

| Refactoring | Must stay identical | Watch out for |
|---|---|---|
| Extract function / method | Inputs, outputs, raised errors, side-effect order | Captured mutable state, early `return`/`break`/`continue` crossing the new boundary, exception types |
| Inline function | Same as above | Multiple call sites with different context; losing a seam a test relies on |
| Rename symbol | Every reference, including dynamic ones | Strings, config keys, serialized data, reflection, docs, log text others parse |
| Move code between modules | Import graph resolves; no cycle | Import side effects, module-level initialization order, now-stale relative imports |
| Split a large module | Public surface of the original module | Consumers importing from the old path; `__all__` / re-exports |
| Remove duplication | Behavior of *each* original copy | Copies that silently diverged - diff them before merging; merging a divergence is a behavior change |
| Simplify conditionals | Truth table, including the edge rows | Falsy-vs-absent, `None`/`null`/`NaN`, short-circuit evaluation that avoided a call |
| Replace magic value with a named constant | The value itself | Same literal meaning different things in different places |
| Introduce a parameter object / change signature | Call-site semantics | Positional callers, default values, keyword-only arguments |
| Dead code removal | Nothing - but prove it is dead | Dynamic dispatch, entry points, tests, external callers; search before deleting, and state the search scope |

## Rules that apply to every step

- One step, one commit-sized change. If you cannot describe it in one sentence, split it.
- Keep the public surface stable by default. If the goal requires changing it, update every caller in the same step and list them.
- Mechanical first, clever later: prefer the boring transformation that is obviously equivalent.
- When two steps interact (rename + move), do them separately and re-run checks in between.
- Found a bug mid-refactor? Record it with `path:line`, leave the behavior as-is, and report it. Fixing it is a separate task with its own test.

## Stop conditions

Stop and ask instead of pushing through when: the step cannot be done without changing behavior; the scope has diverged copies you cannot reconcile; the change would touch generated code, vendored dependencies or production configuration; or the checks go red and the cause is not obvious.
