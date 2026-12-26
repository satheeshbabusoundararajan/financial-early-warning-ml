"""Shared skip conditions for public-portfolio tests.

Missing files cause an explicit skip. They are never treated as a successful check of the
excluded artefact.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs" / "final_evaluation"
PRED = FINAL / "test_predictions.csv"
CASES = FINAL / "case_summaries.csv"
CASE_CONTRIB = FINAL / "case_contributions.csv"
TEST_CLUSTERS = FINAL / "test_cluster_assignments.csv"
DEV_CLUSTERS = ROOT / "outputs" / "metrics" / "phase6" / "cluster_assignments_dev.csv"
PHASE4_OOF = ROOT / "outputs" / "predictions" / "phase4_oof_predictions.csv"
MODELS = ROOT / "outputs" / "models" / "final"


def skip_unless(path: Path, reason: str):
    return pytest.mark.skipif(not path.exists(), reason=reason)


needs_test_predictions = skip_unless(
    PRED,
    "row-level held-out predictions are excluded from the public portfolio",
)
needs_case_artefacts = skip_unless(
    CASES,
    "case-level held-out explanations are excluded from the public portfolio",
)
needs_dev_cluster_assignments = skip_unless(
    DEV_CLUSTERS,
    "row-level development cluster assignments are excluded from the public portfolio",
)
needs_test_cluster_assignments = skip_unless(
    TEST_CLUSTERS,
    "row-level held-out cluster assignments are excluded from the public portfolio",
)
needs_phase4_oof = skip_unless(
    PHASE4_OOF,
    "row-level out-of-fold predictions are excluded from the public portfolio",
)
needs_final_models = skip_unless(
    MODELS / "B_LR.joblib",
    "trained model binaries are excluded from the public portfolio",
)
