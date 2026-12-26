"""Baseline classifiers and leakage-safe cross-validation on the persisted folds.

Each model is wrapped together with its preprocessing in one ``Pipeline``. For every fold a fresh
``clone`` of that pipeline is fitted on the fold's training rows only, then scores the held-out
fold. The result is one out-of-fold (OOF) score per development student, produced by a pipeline
that never saw that student.

Model outputs are *risk scores* (``predict_proba`` of class 1), not calibrated probabilities.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import ROW_ID, TARGET
from src.features import FeatureConfig
from src.preprocessing import build_preprocessor

SEED = 42
POSITIVE_LABEL = 1


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    scale: bool  # standardise numeric inputs (needed for the penalised linear model only)
    estimator: object

    @property
    def hyperparameters(self) -> dict:
        return {k: v for k, v in self.estimator.get_params().items() if not callable(v)}


# Untuned starting points. No class weights, resampling or threshold changes (those are Phase 4).
MODEL_SPECS: dict[str, ModelSpec] = {
    "dummy_prior": ModelSpec(
        "dummy_prior", "Dummy (class prior)", scale=False,
        estimator=DummyClassifier(strategy="prior"),
    ),
    "logistic_regression": ModelSpec(
        "logistic_regression", "Logistic Regression", scale=True,
        estimator=LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=5000, random_state=SEED),
    ),
    "decision_tree": ModelSpec(
        # An unpruned tree memorises the training fold and yields almost only 0/1 scores; a
        # moderate depth and leaf size keep scores graded and the tree readable.
        "decision_tree", "Decision Tree", scale=False,
        estimator=DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, criterion="gini", random_state=SEED),
    ),
    "random_forest": ModelSpec(
        "random_forest", "Random Forest", scale=False,
        estimator=RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1,
                                         n_jobs=-1, random_state=SEED),
    ),
    "gradient_boosting": ModelSpec(
        "gradient_boosting", "Gradient Boosting", scale=False,
        estimator=GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                             subsample=1.0, random_state=SEED),
    ),
}


def build_pipeline(model_name: str, config: FeatureConfig, dictionary: pd.DataFrame) -> Pipeline:
    spec = MODEL_SPECS[model_name]
    return Pipeline([
        ("preprocess", build_preprocessor(config, dictionary, scale=spec.scale)),
        ("model", clone(spec.estimator)),
    ])


def positive_class_scores(fitted, X: pd.DataFrame) -> np.ndarray:
    """Score for ``Debtor = 1``, located by label in ``classes_`` rather than assumed column order."""
    classes = list(fitted.classes_)
    if POSITIVE_LABEL not in classes:
        raise ValueError(f"Positive label {POSITIVE_LABEL} not among fitted classes {classes}")
    return fitted.predict_proba(X)[:, classes.index(POSITIVE_LABEL)]


SAMPLER_STEPS = ("oversample", "smotenc")


def fold_preprocessing_audit(pipe, X_train: pd.DataFrame) -> dict:
    """Evidence that the fitted preprocessing learned from this fold's training rows only.

    Recomputes the numeric medians and nominal category lists directly from ``X_train`` and checks
    that the fitted imputer and encoder hold exactly those values. Works for the standard pipeline
    and for imbalanced-learn pipelines with a sampler step.
    """
    # Standard pipelines nest preprocessing under "preprocess"; imbalanced-learn pipelines cannot
    # nest pipelines, so there the "academic" and "columns" steps sit at the top level.
    pre = pipe.named_steps["preprocess"] if "preprocess" in pipe.named_steps else pipe
    columns = pre.named_steps["columns"]
    built = pre.named_steps["academic"].transform(X_train)
    numeric = columns.named_transformers_["numeric"]
    numeric_cols = columns.transformers_[2][2]
    expected_medians = built[numeric_cols].median().to_numpy()
    medians_match = bool(np.allclose(numeric.named_steps["impute"].statistics_, expected_medians, equal_nan=True))
    encoder = columns.named_transformers_["nominal"]
    nominal_cols = columns.transformers_[0][2]
    categories_match = all(
        set(cats) == set(built[col].unique()) for col, cats in zip(nominal_cols, encoder.categories_)
    )
    scaler = numeric.named_steps.get("scale")
    record = {
        "preprocess_fit_rows": int(len(X_train)),
        "scaler_n_samples_seen": int(np.max(scaler.n_samples_seen_)) if scaler is not None else None,
        "imputer_medians_match_fold": medians_match,
        "onehot_categories_match_fold": categories_match,
        "n_features_built": int(built.shape[1]),
        "n_features_transformed": int(pipe.named_steps["model"].n_features_in_),
    }
    sampler = next((pipe.named_steps[s] for s in SAMPLER_STEPS if s in pipe.named_steps), None)
    if sampler is not None:
        record["rows_added_by_sampler"] = int(sum(sampler.sampling_strategy_.values()))
    return record


def cross_validate_oof(model_name: str, config: FeatureConfig, dictionary: pd.DataFrame,
                       dev: pd.DataFrame, folds: pd.Series) -> tuple[pd.DataFrame, list[dict]]:
    """Phase 3 baseline: fresh ``build_pipeline(model_name, config)`` per persisted fold."""
    return cross_validate_pipeline(build_pipeline(model_name, config, dictionary), config, model_name, dev, folds)


def cross_validate_pipeline(template, config: FeatureConfig, model_name: str, dev: pd.DataFrame,
                            folds: pd.Series, experiment_id: str | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Fit a fresh clone of ``template`` per fold; return OOF predictions and per-fold fit records.

    ``dev`` is the development (training) partition; ``folds`` maps row_id -> fold number.
    Samplers inside an imbalanced-learn pipeline act only during ``fit``, i.e. on training rows.
    """
    fold_of_row = dev[ROW_ID].map(folds)
    if fold_of_row.isna().any():
        raise ValueError("Every development row needs a persisted fold assignment")
    oof_parts, records = [], []
    for fold in sorted(fold_of_row.unique()):
        is_val = (fold_of_row == fold).to_numpy()
        train, val = dev.loc[~is_val], dev.loc[is_val]
        pipe = clone(template)
        start = time.perf_counter()
        pipe.fit(train, train[TARGET])
        fit_seconds = time.perf_counter() - start
        scores = positive_class_scores(pipe, val)
        labels = pipe.predict(val)
        if len(scores) != len(val):
            raise AssertionError("Validation rows must not be resampled")
        if not np.array_equal(labels, (scores > 0.5).astype(int)):
            raise AssertionError("Default predict() should equal score > 0.5 for a binary probabilistic model")
        part = pd.DataFrame({
            ROW_ID: val[ROW_ID].to_numpy(), "configuration": config.name, "model": model_name,
            "fold": int(fold), "y_true": val[TARGET].to_numpy(), "score": scores, "y_pred_default": labels,
        })
        tag = {} if experiment_id is None else {"experiment_id": experiment_id}
        if experiment_id is not None:
            part.insert(0, "experiment_id", experiment_id)
        oof_parts.append(part)
        records.append({
            **tag, "configuration": config.name, "model": model_name, "fold": int(fold), "seed": SEED,
            "train_rows": int(len(train)), "val_rows": int(len(val)),
            "train_positives": int(train[TARGET].sum()), "val_positives": int(val[TARGET].sum()),
            "n_raw_features": len(config.raw_features), "fit_seconds": round(fit_seconds, 3),
            **fold_preprocessing_audit(pipe, train),
        })
    return pd.concat(oof_parts, ignore_index=True), records
