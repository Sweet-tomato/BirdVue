# Reporting reference

Conclusion first, then evidence. Follow the user's language; Chinese request means a Chinese report.

## Structure

1. **结果 / Outcome** - one line: what structure changed, and that behavior is unchanged (or that it is only partly verified).
2. **改了什么 / Changes** - per step: the named refactoring, the files with `path:line`, and the one-sentence reason. Keep the order you applied them in.
3. **行为不变的证据 / Evidence** - the baseline and the post-change run of the *same* commands: working directory, exact command, exit code, counts. Put them side by side so the comparison is checkable.
4. **未验证 / Not verified** - every check that could not run, every file in scope with no coverage, and which part of the claim each gap weakens. Write "无" only if there is genuinely nothing.
5. **发现但未处理 / Findings** - bugs, dead code, divergent copies and design smells you deliberately left alone, with locations.

## Honesty rules

- The summary must not be stronger than the evidence. If only one module's tests ran, say the claim covers that module.
- Never present an unrun or skipped check as a pass. Skipped tests cover nothing and must be counted as gaps.
- Do not claim "no behavior change" for files no check touched; claim "no intended behavior change, unverified for X".
- Report your own git footprint: state that you did not commit, branch or push, and leave the working tree for the user to review.
- No secrets, tokens, passwords or full connection strings in the report. Refer to them by name only.
