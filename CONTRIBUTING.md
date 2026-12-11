# Contributing

This repository is built in staged pull requests. Prefer the same pattern for new work.

## Branching

1. Branch from `main` with a `cursor/` prefix.
2. Keep one concern per pull request.
3. Open a PR into `main` with a short summary and a test plan.
4. Merge with a merge commit so the stage history stays readable.

## Local checks

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,plot]"
pytest
```

For the review app:

```bash
cd web
npm install
npm run build
```

## Experiment changes

Pin a specification under `docs/specs/` before changing fractions, recovery budgets, or the quality floor. Do not retune the grid from a latency number after the fact.
