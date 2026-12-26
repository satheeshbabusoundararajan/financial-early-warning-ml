"""Leakage-safe preprocessing pipelines.

Every learned step (median imputation, rare-level grouping, one-hot vocabulary, scaling) sits
inside a scikit-learn ``Pipeline``. When the pipeline is cross-validated together with a model,
each fold refits these steps on its own training rows only, so nothing about the validation fold
(or the sealed test partition) leaks into the transformation.

Three layouts:

* ``build_preprocessor``          builder -> impute -> one-hot / scale (for LR, trees, ...);
* ``build_smotenc_stages``        builder -> impute + ordinal codes (SMOTENC input) | one-hot / scale,
                                  so SMOTENC can later run *between* the stages on mixed-type data;
* ``build_clustering_preprocessor`` impute -> standardise for the compact clustering features.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features import FeatureConfig, feature_measurement_types

DEFAULT_MIN_FREQUENCY = 0.01  # nominal levels below 1% of the fitting rows are pooled as "infrequent"
NUMERIC_TYPES = {"ordinal", "count", "continuous"}


def column_groups(config: FeatureConfig, dictionary: pd.DataFrame) -> dict[str, list[str]]:
    types = feature_measurement_types(config, dictionary)
    return {
        "nominal": [c for c, t in types.items() if t == "nominal"],
        "binary": [c for c, t in types.items() if t == "binary"],
        "numeric": [c for c, t in types.items() if t in NUMERIC_TYPES],
    }


def _one_hot(min_frequency) -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=False)


def build_preprocessor(config: FeatureConfig, dictionary: pd.DataFrame, scale: bool = True,
                       min_frequency=DEFAULT_MIN_FREQUENCY) -> Pipeline:
    """Builder -> ColumnTransformer. ``scale=False`` suits tree ensembles (split rules are scale-invariant)."""
    groups = column_groups(config, dictionary)
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    columns = ColumnTransformer(
        [
            ("nominal", _one_hot(min_frequency), groups["nominal"]),
            ("binary", SimpleImputer(strategy="most_frequent"), groups["binary"]),
            ("numeric", Pipeline(numeric_steps), groups["numeric"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("academic", config.builder()), ("columns", columns)]).set_output(transform="pandas")


def build_smotenc_stages(config: FeatureConfig, dictionary: pd.DataFrame,
                         min_frequency=DEFAULT_MIN_FREQUENCY,
                         scale_before_sampling: bool = False) -> tuple[Pipeline, list[str], ColumnTransformer]:
    """Return (pre_sampler, categorical_columns, post_sampler) for a SMOTENC pipeline.

    pre_sampler output: nominal columns as integer codes (rare levels pooled, unseen -> -1), binary
    columns as 0/1, numeric columns imputed. SMOTENC treats ``categorical_columns``
    (nominal + binary) as categories, so synthetic students receive real category values instead of
    fractional dummies. post_sampler then one-hot encodes the codes.

    SMOTENC's neighbour search uses Euclidean distance on the numeric columns, so
    ``scale_before_sampling=True`` standardises them in the pre stage (fitted on the original
    training fold) and post_sampler passes them through; otherwise post_sampler scales them.
    Rare-level pooling is always learned from the original fold rows, before synthetic rows exist.

    Intended use (Phase 4):
        imblearn.pipeline.Pipeline([("pre", pre), ("smotenc", SMOTENC(categorical_features=cats)),
                                    ("post", post), ("model", ...)])
    """
    groups = column_groups(config, dictionary)
    pre_columns = ColumnTransformer(
        [
            ("nominal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                       min_frequency=min_frequency, dtype=float), groups["nominal"]),
            ("binary", SimpleImputer(strategy="most_frequent"), groups["binary"]),
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]
                                 + ([("scale", StandardScaler())] if scale_before_sampling else [])),
             groups["numeric"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    pre = Pipeline([("academic", config.builder()), ("columns", pre_columns)]).set_output(transform="pandas")
    categorical = groups["nominal"] + groups["binary"]
    post = ColumnTransformer(
        [
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), groups["nominal"]),
            ("binary", "passthrough", groups["binary"]),
            ("numeric", "passthrough" if scale_before_sampling else StandardScaler(), groups["numeric"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return pre, categorical, post


def build_clustering_preprocessor() -> Pipeline:
    """Median imputation then z-scores, so every feature contributes on a comparable scale to
    Euclidean distance. Binary columns are standardised too; their weight then depends on their
    prevalence, which Phase 6 must keep in mind."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]).set_output(transform="pandas")


def rare_level_summary(train: pd.DataFrame, nominal: list[str], thresholds=(None, 10, 0.01, 0.02)) -> pd.DataFrame:
    """One-hot width per nominal variable under different ``min_frequency`` settings (training data)."""
    rows = []
    for col in nominal:
        counts = train[col].value_counts()
        row = {"feature": col, "levels_in_train": len(counts), "levels_under_1pct": int((counts / len(train) < 0.01).sum()),
               "singleton_levels": int((counts == 1).sum())}
        for t in thresholds:
            encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=t, sparse_output=False)
            row[f"onehot_width_min_freq_{t}"] = encoder.fit(train[[col]]).transform(train[[col]].head(1)).shape[1]
        rows.append(row)
    return pd.DataFrame(rows)
