"""Phase 5 tests: fold-model reproduction, feature mapping, coefficients, decompositions, permutation importance."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import explainability as X
from src import features as F
from src.data_dictionary import load_data_dictionary
from src.data_loader import RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset
from src.splits import SPLIT_FILE, get_partition, load_split, train_fold_ids
from tests.conftest import needs_phase4_oof

DICTIONARY = load_data_dictionary()
CONFIGS = F.primary_configs(DICTIONARY)
PRED = "outputs/predictions/phase4_oof_predictions.csv"
B_LR = ("tuning|B|logistic_regression|tuned", {"model__C": 0.1, "model__class_weight": "balanced"})
needs_data = pytest.mark.skipif(not ((RAW_DIR / RAW_FILENAME).exists() and SPLIT_FILE.exists()),
                                reason="dataset or frozen split missing")


@pytest.fixture(scope="module")
def b_lr_folds():
    split = load_split()
    dev, folds = get_partition(load_dataset(), split, "train"), train_fold_ids(split)
    template = X.tuned_template("logistic_regression", CONFIGS["B"], DICTIONARY, B_LR[1])
    return dev, X.fit_fold_models(template, dev, folds)


# --- Synthetic checks ------------------------------------------------------------------------------

def test_joint_permutation_keeps_row_tuples_and_scores_signal():
    rng = np.random.default_rng(0)
    n = 300
    signal = rng.normal(size=n)
    y = (signal + rng.normal(scale=0.5, size=n) > 1).astype(int)
    frame = pd.DataFrame({"signal": signal, "copy": signal * 2, "noise": rng.normal(size=n)})
    model = LogisticRegression().fit(frame[["signal", "noise"]], y)
    score = lambda Z: model.predict_proba(Z[["signal", "noise"]])[:, 1]  # noqa: E731
    drops = X.permutation_drops(score, frame, y, {"signal+copy": ["signal", "copy"], "noise": ["noise"]},
                                n_repeats=5, seed=1, fold=0)
    summary = drops.groupby("group")["ap_drop"].mean()
    assert summary["signal+copy"] > 0.2 and abs(summary["noise"]) < 0.05

    # The joint permutation moves whole rows of the group: (signal, copy) pairs stay intact.
    def consistent_score(Z):
        assert np.allclose(Z["copy"], 2 * Z["signal"])
        return score(Z)
    X.permutation_drops(consistent_score, frame, y, {"signal+copy": ["signal", "copy"]}, n_repeats=3, seed=1, fold=0)


def test_permutation_is_deterministic_for_a_seed():
    frame = pd.DataFrame({"a": np.arange(50.0), "b": np.r_[np.zeros(40), np.ones(10)]})
    y = frame["b"].astype(int).to_numpy()
    score = lambda Z: Z["a"].to_numpy()  # noqa: E731
    one = X.permutation_drops(score, frame, y, {"a": ["a"]}, 3, seed=42, fold=2)
    two = X.permutation_drops(score, frame, y, {"a": ["a"]}, 3, seed=42, fold=2)
    pd.testing.assert_frame_equal(one, two)


def test_raw_groups_keep_semester_records_together():
    groups_b = X.raw_permutation_groups(CONFIGS["B"])
    assert groups_b["1st semester record (6 fields)"] == [F.cu("1st", f) for f in F.CU_FIELDS]
    individually = [g for g, cols in groups_b.items() if len(cols) == 1]
    assert not set(individually) & set(F.ACADEMIC_COLUMNS)
    assert sum(len(c) for c in groups_b.values()) == len(CONFIGS["B"].raw_features)
    groups_c = X.raw_permutation_groups(CONFIGS["C"])
    assert list(groups_c) == list(CONFIGS["C"].raw_features)


def test_importance_summary_ranks_and_flags_negatives():
    drops = pd.DataFrame({
        "fold": [0, 0, 1, 1, 0, 0, 1, 1], "group": ["a"] * 4 + ["b"] * 4, "repeat": [0, 1] * 4,
        "ap_drop": [0.10, 0.12, 0.08, 0.09, -0.01, 0.00, -0.02, 0.01],
    })
    s = X.summarise_importance(drops).set_index("group")
    assert s.loc["a", "rank"] == 1 and s.loc["b", "rank"] == 2
    assert s.loc["b", "folds_negative"] == 2
    assert s.loc["b", "share_negative_repeats"] == pytest.approx(0.5)
    assert s.loc["a", "ap_drop_mean"] == pytest.approx(np.mean([0.11, 0.085]))


# --- Real fold models ------------------------------------------------------------------------------

@needs_data
@needs_phase4_oof
def test_fold_models_reproduce_phase4_oof(b_lr_folds):
    _, fitted = b_lr_folds
    oof = pd.read_csv(PRED)
    assert X.reproduction_check(fitted, oof[oof.experiment_id == B_LR[0]]) < 1e-9


@needs_data
def test_model_input_map_covers_every_column(b_lr_folds):
    _, fitted = b_lr_folds
    pipe = fitted[0]["pipe"]
    mapping = X.model_input_map(pipe)
    assert len(mapping) == pipe.named_steps["model"].n_features_in_
    assert set(mapping["source"]) == set(CONFIGS["B"].output_columns)
    course = mapping[mapping.source == "Course"]
    assert (course["kind"] == "nominal").all() and len(course) > 10
    assert set(mapping.loc[mapping.kind == "binary", "source"]) >= set(F.INDICATORS)


@needs_data
def test_contrasts_are_relative_to_modal_level(b_lr_folds):
    _, fitted = b_lr_folds
    coefs, intercepts = X.lr_coefficients(fitted)
    assert len(intercepts) == 5
    nominal = coefs[coefs.kind == "nominal"]
    refs = nominal[nominal.is_reference]
    assert refs.groupby("fold")["source"].nunique().eq(nominal.groupby("fold")["source"].nunique()).all()
    assert np.allclose(refs["contrast"], 0)
    # Every level's contrast = its coefficient minus the reference coefficient of the same variable/fold.
    merged = nominal.merge(refs[["fold", "source", "coef"]], on=["fold", "source"], suffixes=("", "_ref"))
    assert np.allclose(merged["contrast"], merged["coef"] - merged["coef_ref"])
    summary = X.summarise_coefficients(coefs)
    numeric = summary[summary.kind == "numeric"]
    assert (numeric["unit"] == "per 1 training SD").all()
    assert np.allclose(summary["odds_multiplier"], np.exp(summary["effect_mean"]))


@needs_data
def test_row_decomposition_reconstructs_score(b_lr_folds):
    _, fitted = b_lr_folds
    fm = fitted[2]
    rows = fm["val"].iloc[[0, 5, 17]]
    for i in range(len(rows)):
        row = rows.iloc[[i]]
        expl = X.explain_row(fm["pipe"], row)
        logit = expl["contribution"].sum()
        assert 1 / (1 + np.exp(-logit)) == pytest.approx(fm["pipe"].predict_proba(row)[0, 1], abs=1e-12)
        assert expl["source"].iloc[0] == "(intercept)"
        assert set(expl["source"].iloc[1:]) == set(CONFIGS["B"].output_columns)


@needs_data
def test_permutation_uses_validation_rows_only(b_lr_folds):
    dev, fitted = b_lr_folds
    small = {0: fitted[0]}
    drops = X.fold_permutation_importance(small, CONFIGS["B"], n_repeats=1, seed=42, level="raw")
    assert set(drops["fold"]) == {0}
    val = fitted[0]["val"]
    from sklearn.metrics import average_precision_score
    from src.classification import positive_class_scores
    assert drops["baseline_ap"].iloc[0] == pytest.approx(
        average_precision_score(val[TARGET], positive_class_scores(fitted[0]["pipe"], val)))
    assert not set(fitted[0]["train"][ROW_ID]) & set(val[ROW_ID])
