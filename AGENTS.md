# AGENTS.md — streetcraft

Pure-Python MuJoCo + Gymnasium urban continuous-control RL benchmark.

## Communication Format
Whenever explaining architecture, scene geometry, physics, or experiment results, provide both:
1. **Visual explanation**: a clean inline diagram or a single self-contained HTML file saved in `.viz/` (gitignored) ready to open in a browser. Skip HTML for tiny routine edits; never build multi-page dashboards.
2. **ASD-STE100 summary**: short active sentences, consistent concrete nouns, one fact per sentence, zero fluff, suitable for pasting directly to another agent.

## Repo Hygiene
- Keep the repo free of markdown campaign plans, progress logs, or bureaucratic docs.
- Keep `AGENTS.md` short and practical.
- Put exploratory visuals only in `.viz/`.

## Verification
- Never assume visual or physical behavior from code alone.
- Raw MP4 rollouts (along with any extra diagnostic metrics/info) are preferred above all as proof; pair them with unit tests for every physics, layout, or policy change.
- Test command: `.venv/bin/python -m unittest discover -s tests -v`
- Render command: `.venv/bin/streetcraft-render`
