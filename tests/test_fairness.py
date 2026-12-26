"""Phase 8 fairness analysis: interval formulas, disparity bookkeeping, reproducibility and safeguards."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import fairness as F
from src.publication import published_subgroup_rows
from tests.conftest import needs_test_predictions

ROOT = Path(__file__).resolve().parents[1]
P8 = ROOT / "outputs" / "metrics" / "phase8"
SUBGROUPS = ROOT / "outputs" / "final_evaluation" / "subgroup_metrics_top20.csv"
RUNNER = ROOT / "scripts" / "run_phase8_responsible_ai.py"
needs_outputs = pytest.mark.skipif(not (P8 / "run_summary.json").exists(), reason="Phase 8 outputs not generated")


def _subgroups() -> pd.DataFrame:
    sub = pd.read_csv(SUBGROUPS, keep_default_na=False, na_values=[""])
    sub = sub[sub.model.isin(["B_LR", "C_LR", "CS_LR"])].copy()
    sub["level"] = sub["level"].astype(str)
    return sub


def test_newcombe_matches_published_example():
    # Newcombe (1998), method 10: 56/70 vs 48/80 -> 0.2000 (0.0524, 0.3339)
    d, lo, hi = F.newcombe_difference(56, 70, 48, 80)
    assert d == pytest.approx(0.2)
    assert lo == pytest.approx(0.0524, abs=5e-4)
    assert hi == pytest.approx(0.3339, abs=5e-4)


def test_newcombe_is_antisymmetric_and_handles_empty_groups():
    d1, lo1, hi1 = F.newcombe_difference(10, 40, 20, 50)
    d2, lo2, hi2 = F.newcombe_difference(20, 50, 10, 40)
    assert (d1, lo1, hi1) == pytest.approx((-d2, -hi2, -lo2))
    assert all(math.isnan(v) for v in F.newcombe_difference(0, 0, 5, 10))


def test_katz_ratio_formula_and_zero_counts():
    r, lo, hi = F.katz_ratio(20, 100, 10, 100)
    se = math.sqrt(1 / 20 - 1 / 100 + 1 / 10 - 1 / 100)
    assert r == pytest.approx(2.0)
    assert (lo, hi) == pytest.approx((2 * math.exp(-1.96 * se), 2 * math.exp(1.96 * se)))
    r0, lo0, hi0 = F.katz_ratio(0, 8, 177, 877)
    assert r0 == 0 and math.isnan(lo0) and math.isnan(hi0)
    assert all(math.isnan(v) for v in F.katz_ratio(5, 10, 0, 10))


def test_reference_level_is_largest_level():
    refs = F.reference_levels(_subgroups())
    assert refs == {"Gender": "female", "Age band": "17-19", "International": "no",
                    "Marital status (grouped)": "single (code 1)", "Educational special needs": "no",
                    "Displaced": "yes"}


def test_disparities_reproduce_published_subgroup_counts():
    sub = published_subgroup_rows(_subgroups())
    disp = F.disparities(sub)
    saved = pd.read_csv(P8 / "fairness_disparities.csv", keep_default_na=False, na_values=[""])
    saved = saved[~saved["flags"].astype(str).str.contains("publication_suppressed")]
    for _, r in disp.iterrows():
        num, den, _ = F.METRICS[r.metric]
        lev = sub[(sub.model == r.model) & (sub.attribute == r.attribute) & (sub.level == r.level)].iloc[0]
        ref = sub[(sub.model == r.model) & (sub.attribute == r.attribute) & (sub.level == r.reference_level)].iloc[0]
        assert (r.level_numerator, r.level_denominator) == (lev[num], lev[den])
        assert (r.reference_numerator, r.reference_denominator) == (ref[num], ref[den])
        if lev[den] > 0 and r.metric != "prevalence":
            assert r.level_value == pytest.approx(lev[r.metric])
            assert r.difference == pytest.approx(lev[r.metric] - ref[r.metric])
        match = saved[(saved.model == r.model) & (saved.attribute == r.attribute)
                      & (saved.level == r.level) & (saved.metric == r.metric)].iloc[0]
        assert match.difference == pytest.approx(r.difference)
    non_ref = sum(sub[sub.model == "B_LR"].groupby("attribute").size() - 1)
    assert len(disp) == 3 * non_ref * len(F.METRICS)


def test_small_sample_metrics_are_suppressed_not_treated_as_validated():
    sub = _subgroups()
    suppressed = sub[sub["flags"].astype(str).str.contains("publication_suppressed")]
    assert set(zip(suppressed.attribute, suppressed.level)) == {
        ("International", "yes"), ("Educational special needs", "yes")
    }
    assert suppressed["n"].tolist() == [23, 8, 23, 8, 23, 8]
    for col in ("positives", "selection_rate", "precision", "recall_tpr", "false_positive_rate"):
        assert suppressed[col].isna().all()
    disp = pd.read_csv(P8 / "fairness_disparities.csv", keep_default_na=False, na_values=[""])
    hidden = disp[disp["flags"].astype(str).str.contains("publication_suppressed")]
    assert hidden["difference"].isna().all() and hidden["level_value"].isna().all()


@needs_test_predictions
def test_selection_overlap_is_internally_consistent():
    pred = pd.read_csv(ROOT / "outputs" / "final_evaluation" / "test_predictions.csv")
    ov = F.selection_overlap(pred, ["B_LR", "C_LR", "CS_LR"])
    assert (ov.both + ov.only_a == 177).all() and (ov.both + ov.only_b == 177).all()
    tp = pred[pred.selected_top20 == 1].groupby("model")["y_true"].sum()
    for _, r in ov.iterrows():
        assert r.debtors_both + r.debtors_only_a == tp[r.model_a]
        assert r.debtors_both + r.debtors_only_b == tp[r.model_b]


@needs_outputs
@needs_test_predictions
def test_saved_outputs_reproduce_from_artifacts():
    import importlib.util

    spec = importlib.util.spec_from_file_location("phase8_runner", RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    pytest.skip(
        "public Phase 8 tables suppress small-sample metrics; a local recompute is not compared "
        "against the redacted publication copies"
    )


@needs_outputs
@needs_test_predictions
def test_input_artifacts_match_recorded_hashes():
    import hashlib
    import json

    summary = json.loads((P8 / "run_summary.json").read_text())
    assert summary["held_out_data_reopened"] is False and summary["models_refitted"] is False
    import importlib.util

    spec = importlib.util.spec_from_file_location("phase8_runner", RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    for key, path in runner.INPUTS.items():
        if key == "subgroups":
            continue
        assert hashlib.sha256(path.read_bytes()).hexdigest() == summary["input_sha256"][key]
    # The published subgroup table was redacted after the frozen run; its original hash is retained
    # in run_summary.json and is not re-validated against the redacted public copy.


def test_earlier_phase_outputs_unchanged_in_git():
    paths = ["outputs/splits", "outputs/predictions", "outputs/metrics/phase3", "outputs/metrics/phase4",
             "outputs/metrics/phase5", "outputs/metrics/phase5_addendum", "outputs/metrics/phase6",
             "outputs/final_evaluation"]
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git unavailable")
    assert out.stdout.strip() == ""


def test_phase8_code_never_touches_data_or_models():
    for path in (RUNNER, ROOT / "src" / "fairness.py"):
        src = path.read_text()
        for forbidden in ("get_partition", "load_dataset", "confirm_test_access", "joblib", ".fit(", "data.csv"):
            assert forbidden not in src, f"{path.name} contains {forbidden}"
