# Reproducibility

This portfolio publishes code, configuration, aggregate metrics and figures. It does **not**
publish raw student data, split indices, row-level predictions, case-level records or trained
model binaries.

## Environment

Python 3.12 is the supported interpreter.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
source .venv/bin/activate
```

## Data

Phase 1 downloads the official UCI CSV into `data/raw/` (git-ignored) and verifies the pinned
SHA-256 in `src/data_loader.py`.

```bash
python scripts/run_phase1_eda.py
```

That command also creates a **local** stratified split under `outputs/splits/`. Recreating a local
split does not replace the published held-out summary tables.

## Development workflows

After the dataset and local split exist:

```bash
python scripts/run_phase2_preprocessing.py
python scripts/run_phase3_baselines.py
python scripts/run_phase4_advanced.py
python scripts/run_phase5_explainability.py
python scripts/run_phase6_clustering.py
```

These workflows retrain development models. They are optional for reading the published results.
Do not treat a fresh development run as a substitute for the frozen held-out numbers in
`outputs/final_evaluation/`.

## Held-out evaluation and Phase 8

The held-out evaluation was performed once under a frozen protocol. This public copy keeps the
aggregate result tables and figures. It does not include:

- `outputs/final_evaluation/test_predictions.csv`
- `outputs/final_evaluation/case_*.csv`
- `outputs/final_evaluation/test_cluster_assignments.csv`
- `outputs/metrics/phase6/cluster_assignments_dev.csv`
- `outputs/metrics/phase5/case_*.csv`
- `outputs/figures/phase5/fig06_development_case_explanations.png`
- `outputs/predictions/*.csv`
- `outputs/models/final/`

`scripts/run_phase7_final_evaluation.py` therefore cannot be re-executed from the public tree
alone. Phase 8 additionally requires the excluded held-out prediction table, the Phase 5
sensitive tables that were already published as aggregates, and an unchanged working tree
relative to the committed artefacts. Quote held-out and fairness numbers from the saved
aggregate artefacts.

## Tests

```bash
pytest -q
```

On a fresh clone, tests that need the downloaded dataset or the local split are skipped. Tests
that need intentionally excluded research artefacts are also skipped, with an explicit reason.
Skipped tests are not treated as successful validation of those artefacts.

## Notebooks

Notebooks import `src/` and are narrative companions. Their outputs were cleared for publication.
Some cells read local artefacts that are not shipped (split file, OOF predictions, case summaries,
cluster assignments, development case figures). Notebook 04 cannot complete its case-explanation
cells from the public tree alone. Execute those cells only after a local Phase 5 run has produced
the excluded files, and do not publish the resulting case-level tables or figures.

## Small-sample publication rule

Held-out international (n = 23) and special-needs (n = 8) rows keep sample size and flags only.
Detailed performance metrics, disparity estimates and Phase 8 figures that displayed those groups
are not published. Training-partition debtor rates are also omitted for any subgroup with n < 30.
A local Phase 1 or Phase 8 rerun would recreate the unredacted research tables and figures; those
outputs should not be republished without the same suppression.

## What this repository can and cannot reproduce

| Goal | Public clone |
|------|----------------|
| Read verified aggregate results | Yes |
| Re-download UCI data and rerun development phases 1–6 | Yes, after setup |
| Recreate a local split | Yes, after Phase 1; this does not replace frozen published tables |
| Recompute held-out scores from published files | No; row-level predictions and model binaries are excluded |
| Re-run Phase 8 from published files | No; it requires the excluded prediction table |
