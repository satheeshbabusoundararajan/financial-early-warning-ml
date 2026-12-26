"""Phase 4 tests: imbalance strategies, weighted boosting, SMOTENC layout, tuning folds, thresholds."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score

from src import classification as C
from src import evaluation as E
from src import features as F
from src import imbalance as I
from src.data_dictionary import load_data_dictionary
from src.data_loader import RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset
from src.preprocessing import build_smotenc_stages, column_groups
from src.splits import SPLIT_FILE, get_partition, load_split, train_fold_ids

DICTIONARY = load_data_dictionary()
CONFIGS = F.primary_configs(DICTIONARY)
needs_data = pytest.mark.skipif(not ((RAW_DIR / RAW_FILENAME).exists() and SPLIT_FILE.exists()),
                                reason="dataset or frozen split missing")


@pytest.fixture(scope="module")
def dev_and_folds():
    df, split = load_dataset(), load_split()
    return get_partition(df, split, "train"), train_fold_ids(split)


def _imbalanced_toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + rng.normal(scale=1.5, size=n) > 2.0).astype(int)
    return X, y


# --- Weighted Gradient Boosting --------------------------------------------------------------------

def test_weighted_gb_without_weights_equals_plain_model():
    X, y = _imbalanced_toy()
    plain = GradientBoostingClassifier(random_state=42).fit(X, y).predict_proba(X)
    wrapped = I.ClassWeightedGradientBoosting().fit(X, y).predict_proba(X)
    assert np.allclose(plain, wrapped)


def test_weighted_gb_uses_weights_from_fit_labels():
    X, y = _imbalanced_toy()
    assert y.mean() < 0.3
    unweighted = I.ClassWeightedGradientBoosting().fit(X, y).predict_proba(X)[:, 1].mean()
    weighted = I.ClassWeightedGradientBoosting(class_weight="balanced").fit(X, y).predict_proba(X)[:, 1].mean()
    assert weighted > unweighted  # balanced weights push scores towards the minority class


def test_strategy_pipelines_configure_imbalance_handling():
    lr = I.build_strategy_pipeline("logistic_regression", CONFIGS["C"], DICTIONARY, "class_weight")
    assert lr.named_steps["model"].class_weight == "balanced"
    gb = I.build_strategy_pipeline("gradient_boosting", CONFIGS["C"], DICTIONARY, "class_weight")
    assert gb.named_steps["model"].class_weight == "balanced"
    ros = I.build_strategy_pipeline("random_forest", CONFIGS["B"], DICTIONARY, "ros_0.5")
    assert ros.named_steps["oversample"].sampling_strategy == 0.5
    assert ros.named_steps["model"].class_weight is None  # weighting and oversampling never combined
    with pytest.raises(ValueError):
        I.build_strategy_pipeline("logistic_regression", CONFIGS["C"], DICTIONARY, "smote")


def test_smotenc_stages_scale_before_sampling():
    pre, categorical, post = build_smotenc_stages(CONFIGS["C"], DICTIONARY, scale_before_sampling=True)
    groups = column_groups(CONFIGS["C"], DICTIONARY)
    assert categorical == groups["nominal"] + groups["binary"]
    numeric = {n: t for n, t, _ in pre.named_steps["columns"].transformers}["numeric"]
    assert "scale" in dict(numeric.steps)
    assert dict((n, t) for n, t, _ in post.transformers)["numeric"] == "passthrough"


# --- Real-data folds -------------------------------------------------------------------------------

@needs_data
def test_baseline_strategy_reproduces_phase3_pipeline(dev_and_folds):
    dev, folds = dev_and_folds
    a, _ = C.cross_validate_oof("gradient_boosting", CONFIGS["C"], DICTIONARY, dev, folds)
    b, _ = C.cross_validate_pipeline(I.build_strategy_pipeline("gradient_boosting", CONFIGS["C"], DICTIONARY, "none"),
                                     CONFIGS["C"], "gradient_boosting", dev, folds)
    assert np.allclose(a["score"], b["score"], atol=1e-12)


@needs_data
def test_oversampling_touches_training_rows_only(dev_and_folds):
    dev, folds = dev_and_folds
    oof, records = C.cross_validate_pipeline(
        I.build_strategy_pipeline("logistic_regression", CONFIGS["C"], DICTIONARY, "ros_1.0"),
        CONFIGS["C"], "logistic_regression", dev, folds, "test|ros")
    E.check_oof_coverage(oof.assign(configuration=oof["experiment_id"]), dev[ROW_ID])
    for r in records:
        negatives = r["train_rows"] - r["train_positives"]
        assert r["rows_added_by_sampler"] == negatives - r["train_positives"]
        assert r["scaler_n_samples_seen"] == r["train_rows"]  # scaling learned before duplication
    assert len(oof) == len(dev)
    assert (oof["y_true"].to_numpy() == dev.set_index(ROW_ID).loc[oof[ROW_ID], TARGET].to_numpy()).all()


@needs_data
def test_smotenc_pipeline_learns_preprocessing_from_original_rows(dev_and_folds):
    dev, folds = dev_and_folds
    _, records = C.cross_validate_pipeline(
        I.build_strategy_pipeline("logistic_regression", CONFIGS["C"], DICTIONARY, "smotenc_0.5"),
        CONFIGS["C"], "logistic_regression", dev, folds)
    for r in records:
        assert r["scaler_n_samples_seen"] == r["train_rows"]
        assert r["imputer_medians_match_fold"] and r["onehot_categories_match_fold"]
        assert r["rows_added_by_sampler"] > 0


@needs_data
def test_smotenc_audit_produces_valid_categories(dev_and_folds):
    dev, folds = dev_and_folds
    train = dev[dev[ROW_ID].map(folds) != 0]
    audit = I.smotenc_integrity_audit(CONFIGS["C"], DICTIONARY, train, 0.5)
    assert audit["categorical_values_valid"] and audit["synthetic_rows"] > 0
    assert audit["checks"]["any_fractional_count_or_rank"]["real_debtor_rate"] == 0.0


@needs_data
def test_grid_search_uses_persisted_folds(dev_and_folds):
    dev, folds = dev_and_folds
    splits = I.persisted_splits(dev, folds)
    assert sum(len(v) for _, v in splits) == len(dev)
    assert all(set(t).isdisjoint(v) for t, v in splits)
    template = I.build_strategy_pipeline("logistic_regression", CONFIGS["C"], DICTIONARY, "none")
    res = I.grid_search(template, {"model__C": [1.0]}, dev, folds)
    oof, _ = C.cross_validate_pipeline(template, CONFIGS["C"], "logistic_regression", dev, folds)
    manual = [average_precision_score(g["y_true"], g["score"]) for _, g in oof.groupby("fold")]
    assert np.allclose(res.loc[0, [f"ap_fold_{k}" for k in range(5)]].to_numpy(dtype=float), manual)


# --- Threshold sweeps and operating points -----------------------------------------------------------

def test_threshold_sweep_counts():
    sweep = E.threshold_sweep([1, 0, 1, 0, 0], [0.9, 0.8, 0.8, 0.3, 0.1])
    assert list(sweep["threshold"]) == [0.9, 0.8, 0.3, 0.1]
    assert list(sweep["n_flagged"]) == [1, 3, 4, 5]
    assert list(sweep["tp"]) == [1, 2, 2, 2]
    assert sweep.loc[1, "precision"] == pytest.approx(2 / 3) and sweep.loc[1, "recall"] == 1.0
    assert sweep.loc[1, "f1"] == pytest.approx(0.8)


def test_select_threshold_rules():
    sweep = E.threshold_sweep([1, 0, 1, 0, 0, 1, 0, 0], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    assert E.select_threshold(sweep, "max_f1") == pytest.approx(0.7)  # F1 0.667 at 0.7 and at 0.4: higher wins
    assert E.select_threshold(sweep, "min_precision", min_precision=0.6) == pytest.approx(0.7)
    assert E.select_threshold(sweep, "min_precision", min_precision=1.01) is None


def test_inclusive_threshold_flags_equal_scores():
    assert E.threshold_metrics([1, 0], [0.5, 0.2], 0.5, inclusive=True)["n_flagged"] == 1
    assert E.threshold_metrics([1, 0], [0.5, 0.2], 0.5)["n_flagged"] == 0


def test_cross_validated_threshold_excludes_evaluated_fold():
    # Fold 0 alone would pick 0.95; the other folds pick 0.6, which must be what fold 0 receives.
    oof = pd.DataFrame({
        "fold": [0, 0, 0, 1, 1, 1, 2, 2, 2],
        "y_true": [1, 0, 0, 1, 1, 0, 1, 1, 0],
        "score": [0.95, 0.9, 0.85, 0.7, 0.6, 0.1, 0.7, 0.6, 0.1],
    })
    cv = E.cross_validated_threshold(oof, "max_f1")
    assert cv.loc[cv["fold"] == 0, "threshold"].iloc[0] == pytest.approx(0.6)
    assert cv.loc[cv["fold"] == 0, "n_flagged"].iloc[0] == 3
