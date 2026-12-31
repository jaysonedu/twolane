# Contributing

Thanks for looking at twolane. This is a portfolio project; small, focused changes are easiest to review.

## Setup

Python 3.12 is required. From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The package install lands with the training code. Until then, documentation-only changes do not need a virtualenv.

## Workflow

1. Branch from `main`.
2. Keep commits small and use conventional prefixes (`feat:`, `docs:`, `test:`, `ci:`).
3. Run `pytest` before opening a pull request once tests exist.
4. Describe what changed and how you checked it.

## Data

Default development uses `data/sample/`. Do not commit downloaded MovieLens files; the optional download script writes under `data/raw/`, which is gitignored.

## Style

- Prefer clear module boundaries: data, model, retrieval, ranking, serving.
- Keep tests fast and CPU-only.
- Do not add secrets, tokens, or machine-specific paths.
