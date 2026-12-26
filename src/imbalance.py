"""Phase 4: imbalance strategies, class-weighted Gradient Boosting, bounded tuning, SMOTENC audit.

Every strategy is part of the pipeline cloned per training fold, so class weights are computed
from that fold's training labels and samplers only ever see training rows. Validation rows keep
their original class distribution.

Strategies (predeclared, see ``configs/experiment.yaml``):
    none          Phase 3 baseline estimator
    class_weight  "balanced" weights n / (2 * n_class) from the fold's training labels
    ros_0.5       random oversampling of debtors to 1 debtor per 2 non-debtors
    ros_1.0       random oversampling to a 1:1 ratio
    smotenc_0.5 / smotenc_1.0   synthetic oversampling (configuration C only; see audit)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.classification import MODEL_SPECS, SEED
from src.data_loader import ROW_ID, TARGET
from src.features import FeatureConfig, feature_measurement_types
from src.preprocessing import build_preprocessor, build_smotenc_stages

STRATEGIES = ("none", "class_weight", "ros_0.5", "ros_1.0", "smotenc_0.5", "smotenc_1.0")


class ClassWeightedGradientBoosting(ClassifierMixin, BaseEstimator):
    """GradientBoostingClassifier with an optional ``class_weight``.

    scikit-learn's Gradient Boosting has no ``class_weight`` parameter; it accepts per-row
    ``sample_weight`` in ``fit``. This wrapper derives those weights from the labels passed to
    ``fit`` (the training fold), so weighting can be cloned, cross-validated and grid-searched like
    any other hyperparameter. With ``class_weight=None`` it is identical to the plain model.
    """

    def __init__(self, class_weight=None, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=1, subsample=1.0, random_state=SEED):
        self.class_weight = class_weight
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = GradientBoostingClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, subsample=self.subsample, random_state=self.random_state)
        weights = compute_sample_weight(self.class_weight, y) if self.class_weight is not None else None
        self.model_.fit(X, y, sample_weight=weights)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = self.model_.n_features_in_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def make_estimator(model_name: str, class_weight=None, **params):
    """Phase 3 estimator with optional class weighting and parameter overrides."""
    if model_name == "gradient_boosting":
        base = MODEL_SPECS["gradient_boosting"].estimator.get_params()
        keep = {k: base[k] for k in ("n_estimators", "learning_rate", "max_depth", "min_samples_leaf",
                                     "subsample", "random_state")}
        return ClassWeightedGradientBoosting(class_weight=class_weight, **{**keep, **params})
    estimator = clone(MODEL_SPECS[model_name].estimator)
    if class_weight is not None:
        estimator.set_params(class_weight=class_weight)
    return estimator.set_params(**params)


def build_strategy_pipeline(model_name: str, config: FeatureConfig, dictionary: pd.DataFrame,
                            strategy: str = "none", **params):
    """Preprocessing + (optional sampler) + model for one predeclared imbalance strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}")
    scale = MODEL_SPECS[model_name].scale
    weight = "balanced" if strategy == "class_weight" else None
    model = make_estimator(model_name, class_weight=weight, **params)
    if strategy in ("none", "class_weight"):
        return Pipeline([("preprocess", build_preprocessor(config, dictionary, scale=scale)), ("model", model)])
    ratio = float(strategy.split("_")[1])
    # imbalanced-learn pipelines cannot contain nested Pipelines, so the preprocessing steps
    # ("academic", "columns") are inlined ahead of the sampler.
    if strategy.startswith("ros"):
        # Oversampling after preprocessing: imputation, rare-level pooling and scaling are learned
        # from the original fold rows, and duplicated rows are exact copies either way.
        return ImbPipeline([
            *build_preprocessor(config, dictionary, scale=scale).steps,
            ("oversample", RandomOverSampler(sampling_strategy=ratio, random_state=SEED)),
            ("model", model),
        ])
    pre, categorical, post = build_smotenc_stages(config, dictionary, scale_before_sampling=True)
    return ImbPipeline([
        *pre.steps,
        ("smotenc", SMOTENC(categorical_features=list(range(len(categorical))), sampling_strategy=ratio,
                            k_neighbors=5, random_state=SEED)),
        ("post", post.set_output(transform="pandas")),
        ("model", model),
    ])


# --- Bounded hyperparameter search ---------------------------------------------------------------

def persisted_splits(dev: pd.DataFrame, folds: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Positional (train, validation) index pairs for the persisted folds, in fold order."""
    fold_of_row = dev[ROW_ID].map(folds).to_numpy()
    return [(np.where(fold_of_row != k)[0], np.where(fold_of_row == k)[0]) for k in sorted(np.unique(fold_of_row))]


def grid_search(template, param_grid: dict, dev: pd.DataFrame, folds: pd.Series) -> pd.DataFrame:
    """Grid search on the persisted folds, scored by Average Precision; one row per candidate.

    ``refit=False``: nothing is refitted on all development rows; the selected setting is
    re-run through ``cross_validate_pipeline`` to produce OOF predictions.
    """
    search = GridSearchCV(template, param_grid, scoring="average_precision", cv=persisted_splits(dev, folds),
                          refit=False, n_jobs=1, error_score="raise")
    search.fit(dev, dev[TARGET])
    res = search.cv_results_
    split_cols = [f"split{k}_test_score" for k in range(len(search.cv))]
    out = pd.DataFrame({"params": [json.dumps(p, default=str) for p in res["params"]]})
    for k, col in enumerate(split_cols):
        out[f"ap_fold_{k}"] = res[col]
    folds_ap = out[[f"ap_fold_{k}" for k in range(len(split_cols))]]
    out["ap_mean"] = folds_ap.mean(axis=1)
    out["ap_std"] = folds_ap.std(axis=1, ddof=1)
    out["mean_fit_seconds"] = res["mean_fit_time"]
    out["rank"] = out["ap_mean"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank").reset_index(drop=True)


# --- SMOTENC synthetic-data integrity --------------------------------------------------------------

def _integrity_checks(frame: pd.DataFrame, integer_cols: list[str]) -> dict:
    checks = {}
    if integer_cols:
        frac = (frame[integer_cols] - frame[integer_cols].round()).abs() > 1e-6
        checks["any_fractional_count_or_rank"] = float(frac.any(axis=1).mean())
    if "academic_record_missing" not in frame:
        return checks
    # Academic consistency is judged on records flagged as present; for missing records every
    # academic value is an imputed median by design.
    present = frame[frame["academic_record_missing"] == 0]
    checks["share_flagged_record_present"] = float(len(present) / len(frame))
    for s in ("1st", "2nd"):
        enrolled, approved = f"Curricular units {s} sem (enrolled)", f"Curricular units {s} sem (approved)"
        without = f"Curricular units {s} sem (without evaluations)"
        checks[f"approved_gt_enrolled_{s}"] = float((present[approved] > present[enrolled] + 1e-6).mean())
        rate = f"completion_rate_{s}_sem"
        ratio_defined = (present[enrolled] > 0) & (present[without] <= present[enrolled] + 1e-6)
        mismatch = (present[rate] - present[approved] / present[enrolled].where(present[enrolled] > 0)).abs() > 0.01
        checks[f"completion_rate_mismatch_{s}"] = float((mismatch & ratio_defined).mean())
        checks[f"grade_flag_0_but_units_approved_{s}"] = float(
            ((present[f"grade_defined_{s}_sem"] == 0) & (present[approved] >= 1)).mean())
        checks[f"grade_flag_1_but_no_units_approved_{s}"] = float(
            ((present[f"grade_defined_{s}_sem"] == 1) & (present[approved] < 1)).mean())
    return checks


def smotenc_integrity_audit(config: FeatureConfig, dictionary: pd.DataFrame, train: pd.DataFrame,
                            ratio: float = 1.0) -> dict:
    """Generate SMOTENC rows from one training fold and compare plausibility with real debtors.

    Checks are made on the original numeric scale (scaling inverted). Real debtor rows pass through
    the same imputation, so differences reflect interpolation rather than preprocessing.
    """
    pre, categorical, _ = build_smotenc_stages(config, dictionary, scale_before_sampling=True)
    Z = pre.fit_transform(train)
    y = train[TARGET].to_numpy()
    sampler = SMOTENC(categorical_features=list(range(len(categorical))), sampling_strategy=ratio,
                      k_neighbors=5, random_state=SEED)
    Zr, _ = sampler.fit_resample(Z, y)
    numeric = pre.named_steps["columns"].named_transformers_["numeric"]
    numeric_cols = list(pre.named_steps["columns"].transformers_[2][2])

    def unscale(frame):
        frame = frame.copy()
        frame[numeric_cols] = numeric.named_steps["scale"].inverse_transform(frame[numeric_cols])
        return frame

    real_debtors = unscale(Z[y == 1])
    synthetic = unscale(Zr.iloc[len(Z):])
    types = feature_measurement_types(config, dictionary)
    integer_cols = [c for c in numeric_cols if types.get(c) in {"count", "ordinal"}]
    real, synth = _integrity_checks(real_debtors, integer_cols), _integrity_checks(synthetic, integer_cols)
    categorical_valid = all(set(synthetic[c].unique()) <= set(Z[c].unique()) for c in categorical)
    return {
        "configuration": config.name, "ratio": ratio, "fit_rows": int(len(train)),
        "real_debtors": int((y == 1).sum()), "synthetic_rows": int(len(synthetic)),
        "categorical_values_valid": bool(categorical_valid),
        "checks": {k: {"real_debtor_rate": real[k], "synthetic_rate": synth[k]} for k in synth},
    }
