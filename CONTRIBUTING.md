# Contributing

This repository is built in staged pull requests. Prefer the same pattern for new work.

## Branching

1. Branch from `main` with a `cursor/` prefix.
2. Keep one concern per pull request.
3. Open a PR into `main` with a clear description: what was built, why, key results or behavior changes, how to verify, and notable limits or follow-ons. Keep it readable; do not leave substantial slices as a one-paragraph summary.
4. Merge with a merge commit so the stage history stays readable.

## CI

Pull requests run `.github/workflows/ci.yml` as separate checks:

- **python 3.11 / 3.12** — install extras, import smoke (including `python -m nef.gpu --probe`), then `pytest`
- **web** — `npm ci`, `oxlint`, and the production Vite build (includes TypeScript)

Full Fashion-MNIST training and frontier timing stay local or manual. Wait for the CI checks before merging.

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
