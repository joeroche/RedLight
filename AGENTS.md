# AGENTS.md - streetcraft

Pure-Python MuJoCo + Gymnasium urban continuous-control RL benchmark.

## Engineering Rules
1. **Think Before Coding.** State assumptions explicitly. Surface blockers, tradeoffs, and flaws immediately. Never guess silently.
2. **Simplicity First.** Write the minimum code that solves the problem. Avoid speculative abstractions and drive-by rewrites.
3. **Surgical Changes.** Touch only what the task requires. Flag unrelated issues with a concrete recommendation instead of silently refactoring them.
4. **Goal-Driven Execution.** Define observable, testable criteria. Iterate until real runs verify them.
5. **Physical Exploits.** Fix behavioral exploits through sim and traffic constraints.
6. **Fast Smoke Runs.** Use parallel environments. Start fresh when sim or reward semantics change. Retain only the latest resumable replay buffer.

## Constraint Comments
For every hardcoded limit, clamp, threshold, timeout, or magic number added or edited in code, attach a brief, falsifiable one-line inline comment. Use the language's comment syntax and one of these labels:
- `# HARD LIMIT: <reason>` - ground truth, MuJoCo physics, or an explicit user requirement.
- `# ASSUMPTION: <reason>` - a heuristic or tunable value.
- `# TEMP: <reason>` - a temporary workaround; state the removal condition.
State what fixes the value or what evidence would justify changing it. Do not label tunable values as physics limits.

## Proactive Hygiene
- Identify stale docs/configs, over-restricted rules, artificial caps, and bad engineering or RL practices, including in this file.
- Update stale or over-restricted entries in this file immediately. Preserve valid repo commands and paths.
- For code issues outside the active task, report the issue and a concrete recommendation. Do not silently work around it.
- Keep one code editor per checkout. Use the other CLI account for bounded independent reviews when useful.
- Preserve existing uncommitted work. Record the baseline before editing overlapping files.
- Keep `runs/`, `checkpoints/`, and `.viz/` gitignored. Store exploratory visuals in `.viz/`.
- Keep this file short and practical. Do not add markdown campaign plans or progress logs.

## Communication and Evidence
- Use ASD-STE100 style: short active sentences, consistent concrete terms, dense bullets, zero filler.
- Report every observed issue, edge case, failed seed, and open risk. Separate verified facts from assumptions and untested risks.
- For non-trivial changes, provide a self-contained visual diagram or rollout viewer in gitignored `.viz/`, plus a concise ASD-STE100 summary.
- Require real test runs, raw MP4 rollouts, and frame/contact-sheet inspection before claiming visual or behavioral success. Code diffs alone are not evidence.
- Pair physics, layout, and policy changes with relevant behavioral tests. Report exact seeds, commands, metrics, failures, and artifact paths. A running job is not a passed gate.
- Test command: `.venv/bin/python -m unittest discover -s tests -v`
- Render command: `.venv/bin/streetcraft-render`
