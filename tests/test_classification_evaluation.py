"""Phase 3 tests: fold-isolated pipelines, score extraction, metrics, top-K and OOF coverage."""

import numpy as np
import pandas as pd
import pytest

from src import classification as C
from src import evaluation as E
from src import features as F
from src.data_dictionary import load_data_dictionary
from src.data_loader import RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset
from src.preprocessing import build_preprocessor
from src.splits import SPLIT_FILE, get_partition, load_split, train_fold_ids

DICTIONARY = load_data_dictionary()
CONFIGS = F.primary_configs(DICTIONARY)
needs_data = pytest.mark.skipif(not ((RAW_DIR / RAW_FILENAME).exists() and SPLIT_FILE.exists()),
                                reason="dataset or frozen split missing")


@pytest.fixture(scope="module")
def dev_and_folds():
    df = load_dataset()
    split = load_split()
    return df, split, get_partition(df, split, "train"), train_fold_ids(split)


@pytest.fixture(scope="module")
def lr_run_c(dev_and_folds):
    _, _, dev, folds = dev_and_folds
    return C.cross_validate_oof("logistic_regression", CONFIGS["C"], DICTIONARY, dev, folds)


# --- Metrics on hand-computed examples -----------------------------------------------------------

def test_threshold_metrics_known_example():
    y = [1, 1, 0, 0, 0, 1, 0, 0]
    s = [0.9, 0.6, 0.7, 0.2, 0.1, 0.3, 0.55, 0.4]
    m = E.threshold_metrics(y, s)  # flagged: rows 0,1,2,6 -> TP=2, FP=2, FN=1, TN=3
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 2, 1, 3)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(3 / 5)
    assert m["false_negative_rate"] == pytest.approx(1 / 3)
    assert m["f1"] == pytest.approx(4 / 7)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 3 / 5) / 2)
    assert m["accuracy"] == pytest.approx(5 / 8)
    assert (m["n_flagged"], m["prop_flagged"]) == (4, 0.5)


def test_average_precision_is_stepwise_not_trapezoidal():
    # ranking: P, N, P, N -> AP = (1/1 + 2/3) / 2
    assert E.threshold_metrics([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])["average_precision"] == pytest.approx(5 / 6)


def test_constant_score_gives_prevalence_ap_and_undefined_precision():
    y = np.array([1] * 3 + [0] * 7)
    m = E.threshold_metrics(y, np.full(10, 0.3))
    assert m["average_precision"] == pytest.approx(0.3)
    assert m["roc_auc"] == pytest.approx(0.5)
    assert np.isnan(m["precision"]) and m["f1"] == 0.0 and m["n_flagged"] == 0


def test_threshold_is_strictly_greater_than_half():
    assert E.threshold_metrics([1, 0], [0.5, 0.2])["n_flagged"] == 0


# --- Top-K ---------------------------------------------------------------------------------------

def test_top_k_size_rounds_down():
    assert E.top_k_size(3539, 0.10) == 353 and E.top_k_size(3539, 0.20) == 707 and E.top_k_size(5, 0.1) == 1


def test_top_k_metrics_without_ties():
    y = [1, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    s = np.linspace(1, 0.1, 10)  # strictly decreasing
    t = E.top_k_metrics(y, s, 0.2)  # top 2 rows: one positive
    assert t["k"] == 2 and t["precision_at_k"] == pytest.approx(0.5)
    assert t["recall_at_k"] == pytest.approx(1 / 3) and t["lift"] == pytest.approx(0.5 / 0.3)


def test_top_k_ties_are_averaged_and_order_independent():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.full(200, 0.4)
    t = E.top_k_metrics(y, s, 0.1)
    assert t["precision_at_k"] == pytest.approx(y.mean()) and t["n_tied_at_cutoff"] == 200
    perm = rng.permutation(200)
    assert E.top_k_metrics(y[perm], s[perm], 0.1) == t


def test_top_k_selection_breaks_ties_by_row_id():
    chosen = E.top_k_selection([5, 3, 9, 1], [0.2, 0.9, 0.2, 0.2], 0.5)
    assert list(chosen) == [3, 1]


# --- Scores, coverage, configuration selection ---------------------------------------------------

class _ReversedClasses:
    classes_ = np.array([1, 0])

    def predict_proba(self, X):
        return np.array([[0.8, 0.2], [0.1, 0.9]])


def test_positive_class_score_uses_label_not_column_position():
    assert list(C.positive_class_scores(_ReversedClasses(), None)) == [0.8, 0.1]


def test_positive_class_missing_raises():
    class OnlyZero:
        classes_ = np.array([0])
    with pytest.raises(ValueError):
        C.positive_class_scores(OnlyZero(), None)


def test_oof_coverage_detects_duplicates_and_gaps():
    good = pd.DataFrame({"configuration": "B", "model": "m", "row_id": [0, 1, 2], "score": [0.1, 0.2, 0.3]})
    assert E.check_oof_coverage(good, [0, 1, 2])["B/m"]["complete"]
    with pytest.raises(ValueError):
        E.check_oof_coverage(good.assign(row_id=[0, 1, 1]), [0, 1, 2])
    with pytest.raises(ValueError):
        E.check_oof_coverage(good.iloc[:2], [0, 1, 2])


def test_pipeline_uses_selected_configuration_and_scaling():
    for name, spec in C.MODEL_SPECS.items():
        pipe = C.build_pipeline(name, CONFIGS["B"], DICTIONARY)
        assert pipe.named_steps["preprocess"].named_steps["academic"].features == CONFIGS["B"].raw_features
        has_scaler = "scale" in dict(pipe.named_steps["preprocess"].named_steps["columns"].transformers[2][1].steps)
        assert has_scaler == spec.scale
    assert C.MODEL_SPECS["logistic_regression"].scale and not C.MODEL_SPECS["random_forest"].scale


def test_baseline_models_have_no_imbalance_handling():
    for spec in C.MODEL_SPECS.values():
        assert spec.estimator.get_params().get("class_weight") is None


# --- Real-data cross-validation ------------------------------------------------------------------

@needs_data
def test_each_fold_fits_its_own_preprocessing(lr_run_c):
    _, records = lr_run_c
    assert len(records) == 5
    for r in records:
        assert r["preprocess_fit_rows"] in (2831, 2832) and r["scaler_n_samples_seen"] == r["train_rows"]
        assert r["imputer_medians_match_fold"] and r["onehot_categories_match_fold"]


@needs_data
def test_oof_complete_unique_and_from_held_out_fold(lr_run_c, dev_and_folds):
    _, _, dev, folds = dev_and_folds
    oof, records = lr_run_c
    E.check_oof_coverage(oof, dev[ROW_ID])
    assert (oof["fold"].to_numpy() == oof[ROW_ID].map(folds).to_numpy()).all()
    assert (oof["y_true"].to_numpy() == dev.set_index(ROW_ID).loc[oof[ROW_ID], TARGET].to_numpy()).all()
    assert (oof["y_pred_default"] == (oof["score"] > 0.5).astype(int)).all()


@needs_data
def test_train_and_validation_rows_partition_development_set(lr_run_c, dev_and_folds):
    _, split, dev, _ = dev_and_folds
    _, records = lr_run_c
    for r in records:
        assert r["train_rows"] + r["val_rows"] == len(dev)
        assert r["val_rows"] == split["class_distribution"]["folds"][str(r["fold"])]["n"]


@needs_data
def test_cv_is_deterministic(dev_and_folds):
    _, _, dev, folds = dev_and_folds
    first, _ = C.cross_validate_oof("decision_tree", CONFIGS["C"], DICTIONARY, dev, folds)
    second, _ = C.cross_validate_oof("decision_tree", CONFIGS["C"], DICTIONARY, dev, folds)
    pd.testing.assert_frame_equal(first, second)


@needs_data
def test_unseen_category_without_infrequent_group_is_all_zeros(dev_and_folds):
    _, _, dev, _ = dev_and_folds
    subset = dev[dev["Course"].isin(dev["Course"].value_counts().index[:5])]
    pre = build_preprocessor(CONFIGS["C"], DICTIONARY).fit(subset)
    probe = subset.head(1).copy()
    probe["Course"] = 99999
    out = pre.transform(probe)
    assert out[[c for c in out.columns if c.startswith("Course_")]].to_numpy().sum() == 0


@needs_data
def test_test_partition_remains_sealed(dev_and_folds):
    df, split, _, _ = dev_and_folds
    with pytest.raises(PermissionError):
        get_partition(df, split, "test")
