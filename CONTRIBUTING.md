# Contributing to Spielfeld

Spielfeld is an open-source Bundesliga matchday dataset and what-if lineup modeling playground. Contributions of new data sources, creative feature ideas, and lineup optimization experiments are welcome!

## Quickstart

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 1. Curate the open-source Bundesliga dataset (resumable cache in data/raw/)
python -m pipeline.ingest.curate_dataset --seasons 2023 2024 2025 2026

# 2. Build 140+ pre-match features, run walk-forward ablation & train model
python -m pipeline.model.lineup_whatif --train

# 3. Run Best-XI What-If lineup optimization
python -m pipeline.model.lineup_whatif --home bayern --away dortmund --optimize home

# 4. Run tests (including strict no-leakage checks)
pytest pipeline/tests -q
```

## Feature Engineering Guidelines

- **Zero leakage:** Every feature in `pipeline/features/rich_features.py` MUST be computed inside `BundesligaState.extract_match_features(...)` strictly *before* `update_after_match(...)` is called.
- **Test it:** Add a regression check in `pipeline/tests/test_rich_features.py` verifying that mutating future match outcomes never alters earlier feature rows.
