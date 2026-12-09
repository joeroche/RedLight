# Contributing to RedLight

## Local Setup

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[rl,viz,test]'
```

Core-only physics tests also run without `[rl]` or `[viz]` installed:

```sh
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
```

## Public Evaluation Hygiene

- Keep seeds `9000–9023` untouched as sealed confirmatory holdouts (`v2_contract.assert_seed_allowed` enforces this at runtime).
- Use seeds `6000–7999` for validation, development sweeps, witness checks, and rendered videos.
- Run `pytest` and the quick witness check (`python -m streetcraft.verify_v2_witnesses --quick --no-render`) before opening a PR.
