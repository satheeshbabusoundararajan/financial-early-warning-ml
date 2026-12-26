"""Phase 5: explanations of the fitted fold models (coefficients, permutation importance, local decompositions).

All explanations are computed from the five fold models of a Phase 4 experiment, refitted on each
persisted fold's training rows with the exact selected hyperparameters (they reproduce the Phase 4
OOF scores). Importance is measured on validation folds only. Everything describes how the
*fitted models* use their inputs: association within this dataset, not causal effects.

Vocabulary:
    raw input        a column of the original dataset (before ``AcademicFeatureBuilder``);
    builder column   an output column of the builder (raw feature, missingness indicator or
                     engineered feature): the semantic unit used for grouping;
    model input      a transformed column fed to the classifier (one-hot level, scaled numeric, ...).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from src.classification import POSITIVE_LABEL, positive_class_scores
from src.data_loader import ROW_ID, TARGET
from src.features import ACADEMIC_COLUMNS, CU_FIELDS, FeatureConfig, cu
from src.imbalance import build_strategy_pipeline

SEMESTER_BLOCKS = {
    "1st semester record (6 fields)": [cu("1st", f) for f in CU_FIELDS],
    "2nd semester record (6 fields)": [cu("2nd", f) for f in CU_FIELDS],
}
BOTH_SEMESTERS = "Both semester records (12 fields)"


# --- Fold models ---------------------------------------------------------------------------------

def tuned_template(model_name: str, config: FeatureConfig, dictionary: pd.DataFrame, params: dict):
    """Phase 4 'none'-strategy pipeline with the selected hyperparameters (``model__*`` keys)."""
    return build_strategy_pipeline(model_name, config, dictionary, "none").set_params(**params)


def fit_fold_models(template, dev: pd.DataFrame, folds: pd.Series) -> dict[int, dict]:
    """{fold: {"pipe", "train", "val"}}: a fresh clone fitted on each persisted fold's training rows."""
    fold_of_row = dev[ROW_ID].map(folds)
    out = {}
    for fold in sorted(fold_of_row.unique()):
        is_val = (fold_of_row == fold).to_numpy()
        train, val = dev.loc[~is_val], dev.loc[is_val]
        pipe = clone(template).fit(train, train[TARGET])
        out[int(fold)] = {"pipe": pipe, "train": train, "val": val}
    return out


def reproduction_check(fold_models: dict, oof: pd.DataFrame) -> float:
    """Maximum |score difference| between the refitted fold models and persisted OOF scores."""
    persisted = oof.set_index(ROW_ID)["score"]
    diffs = []
    for fm in fold_models.values():
        scores = positive_class_scores(fm["pipe"], fm["val"])
        diffs.append(np.abs(scores - persisted.loc[fm["val"][ROW_ID]].to_numpy()))
    return float(np.max(np.concatenate(diffs)))


# --- Mapping model inputs to semantic features ---------------------------------------------------

def model_input_map(pipe) -> pd.DataFrame:
    """One row per model input column: its builder column (``source``), kind and one-hot level."""
    columns = pipe.named_steps["preprocess"].named_steps["columns"]
    rows = []
    for name, transformer, cols in columns.transformers_:
        if name == "remainder" or len(cols) == 0:
            continue
        if name == "nominal":
            for out_name in transformer.get_feature_names_out(cols):
                source = max((c for c in cols if out_name.startswith(f"{c}_")), key=len)
                level = out_name[len(source) + 1:]
                level = "infrequent (pooled)" if level == "infrequent_sklearn" else level
                rows.append({"column": out_name, "source": source, "kind": "nominal", "level": level})
        else:
            for c in cols:
                rows.append({"column": c, "source": c, "kind": "binary" if name == "binary" else "numeric", "level": ""})
    frame = pd.DataFrame(rows)
    expected = list(columns.get_feature_names_out())
    if frame["column"].tolist() != expected:
        raise AssertionError("Model-input mapping is out of order with the fitted ColumnTransformer")
    return frame


def transform_for_model(pipe, X: pd.DataFrame) -> pd.DataFrame:
    return pipe.named_steps["preprocess"].transform(X)


# --- Logistic Regression coefficients ------------------------------------------------------------

def lr_coefficients(fold_models: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold coefficients with within-variable contrasts; returns (coefficients, intercepts).

    Numeric inputs are standardised with the fold's training mean/SD, so their coefficient is the
    change in log-odds per 1 training SD; binary inputs are unscaled (0 -> 1). Nominal variables are
    fully one-hot encoded (no dropped reference level), so individual level coefficients are not
    relative to anything; ``contrast`` = level coefficient minus the coefficient of the fold's most
    frequent encoded level of the same variable (the reference has contrast 0).
    """
    parts, intercepts = [], []
    for fold, fm in fold_models.items():
        pipe = fm["pipe"]
        model = pipe.named_steps["model"]
        if list(model.classes_).index(POSITIVE_LABEL) != 1:
            raise AssertionError("coef_ must refer to the positive class")
        mapping = model_input_map(pipe).assign(fold=fold, coef=model.coef_[0])
        Xt_train = transform_for_model(pipe, fm["train"])
        numeric = pipe.named_steps["preprocess"].named_steps["columns"].named_transformers_["numeric"]
        scale = dict(zip(numeric.feature_names_in_, numeric.named_steps["scale"].scale_))
        mapping["training_sd_original_units"] = mapping["column"].map(scale)
        mapping["share_of_training_rows"] = np.where(mapping["kind"] == "numeric", np.nan,
                                                     Xt_train.mean().reindex(mapping["column"]).to_numpy())
        mapping["is_reference"] = False
        mapping["contrast"] = np.nan
        for source, block in mapping[mapping["kind"] == "nominal"].groupby("source"):
            ref = block.loc[block["share_of_training_rows"].idxmax()]
            mapping.loc[block.index, "contrast"] = block["coef"] - ref["coef"]
            mapping.loc[ref.name, "is_reference"] = True
            mapping.loc[block.index, "reference_level"] = ref["level"]
        parts.append(mapping)
        intercepts.append({"fold": fold, "intercept": float(model.intercept_[0])})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(intercepts)


def summarise_coefficients(coefs: pd.DataFrame) -> pd.DataFrame:
    """Fold summary: numeric/binary use the coefficient, nominal levels the contrast vs reference."""
    frame = coefs.copy()
    frame["effect"] = np.where(frame["kind"] == "nominal", frame["contrast"], frame["coef"])
    rows = []
    for column, g in frame.groupby("column", sort=False):
        kind = g["kind"].iloc[0]
        effect = g["effect"]
        mean = effect.mean()
        same_sign = int((np.sign(effect) == np.sign(mean)).sum()) if mean != 0 else 0
        if kind == "nominal":
            unit = f"contrast vs fold modal level {g['reference_level'].mode().iloc[0]}"
        else:
            unit = "per 1 training SD" if kind == "numeric" else "0 -> 1"
        rows.append({
            "column": column, "source": g["source"].iloc[0], "kind": kind, "level": g["level"].iloc[0],
            "unit": unit,
            "folds_present": int(len(g)), "is_reference_any_fold": bool(g["is_reference"].any()),
            "effect_mean": mean, "effect_sd": effect.std(ddof=1) if len(g) > 1 else np.nan,
            "effect_min": effect.min(), "effect_max": effect.max(),
            "folds_same_sign": same_sign, "odds_multiplier": float(np.exp(mean)),
            "raw_coef_mean": g["coef"].mean(),
            "training_sd_original_units": g["training_sd_original_units"].mean(),
            "share_of_training_rows": g["share_of_training_rows"].mean(),
        })
    return pd.DataFrame(rows)


def linear_contributions(pipe, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Per-row log-odds contribution of every model input (coef x transformed value) and the intercept."""
    model = pipe.named_steps["model"]
    Xt = transform_for_model(pipe, X)
    return Xt * model.coef_[0], float(model.intercept_[0])


def grouped_contributions(contrib: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Sum model-input contributions to their builder column (all levels of a nominal variable together)."""
    source = mapping.set_index("column")["source"]
    return contrib.T.groupby(source.reindex(contrib.columns).to_numpy(), sort=False).sum().T


def contribution_spread(fold_models: dict) -> pd.DataFrame:
    """Variable-level LR magnitude: SD over validation rows of each builder column's log-odds contribution.

    Unlike single coefficients this is comparable between a numeric feature and a nominal variable
    with many one-hot levels.
    """
    rows = []
    for fold, fm in fold_models.items():
        contrib, _ = linear_contributions(fm["pipe"], fm["val"])
        grouped = grouped_contributions(contrib, model_input_map(fm["pipe"]))
        for source, sd in grouped.std(ddof=0).items():
            rows.append({"fold": fold, "source": source, "contribution_sd": float(sd)})
    per_fold = pd.DataFrame(rows)
    out = per_fold.groupby("source")["contribution_sd"].agg(["mean", "std", "min", "max"]).reset_index()
    return out.rename(columns={"mean": "contribution_sd_mean", "std": "contribution_sd_fold_sd",
                               "min": "contribution_sd_min", "max": "contribution_sd_max"}
                      ).sort_values("contribution_sd_mean", ascending=False).reset_index(drop=True)


def explain_row(pipe, row: pd.DataFrame) -> pd.DataFrame:
    """Log-odds decomposition of one row by builder column; the contributions sum to the decision score."""
    contrib, intercept = linear_contributions(pipe, row)
    grouped = grouped_contributions(contrib, model_input_map(pipe)).iloc[0]
    out = pd.DataFrame({"source": grouped.index, "contribution": grouped.to_numpy()})
    total = intercept + out["contribution"].sum()
    decision = float(pipe.decision_function(row)[0])
    if not np.isclose(total, decision, atol=1e-9):
        raise AssertionError(f"Contributions ({total}) do not reconstruct the decision score ({decision})")
    return pd.concat([pd.DataFrame([{"source": "(intercept)", "contribution": intercept}]), out], ignore_index=True)


# --- Permutation importance ----------------------------------------------------------------------

def raw_permutation_groups(config: FeatureConfig) -> dict[str, list[str]]:
    """Original-input groups: non-academic features individually; each semester's six fields jointly.

    Permuting one semester field alone would create impossible records (e.g. approved > enrolled),
    so a semester is permuted as a whole row-block. The builder then recomputes the missingness
    indicators and engineered features, so a block's importance includes its derivatives.
    """
    groups = {f: [f] for f in config.raw_features if f not in ACADEMIC_COLUMNS}
    if config.academic:
        groups.update(SEMESTER_BLOCKS)
    return groups


def model_input_groups(pipe) -> dict[str, list[str]]:
    """Model-input groups: every non-nominal transformed column alone; each nominal variable's levels jointly."""
    mapping = model_input_map(pipe)
    return {source: g["column"].tolist() for source, g in mapping.groupby("source", sort=False)}


def permutation_drops(score_fn, X: pd.DataFrame, y, groups: dict[str, list[str]], n_repeats: int,
                      seed: int, fold: int) -> pd.DataFrame:
    """AP drop when each group's columns are shuffled jointly (same row permutation for all columns)."""
    y = np.asarray(y)
    baseline = average_precision_score(y, score_fn(X))
    rows = []
    for gi, (name, cols) in enumerate(groups.items()):
        rng = np.random.default_rng([seed, fold, gi])
        for r in range(n_repeats):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[perm]
            ap = average_precision_score(y, score_fn(Xp))
            rows.append({"fold": fold, "group": name, "repeat": r, "baseline_ap": baseline,
                         "permuted_ap": ap, "ap_drop": baseline - ap})
    return pd.DataFrame(rows)


def fold_permutation_importance(fold_models: dict, config: FeatureConfig, n_repeats: int, seed: int,
                                level: str = "raw", extra_groups: dict | None = None) -> pd.DataFrame:
    """Repeat-level AP drops on each validation fold, at the raw-input or model-input level."""
    parts = []
    for fold, fm in fold_models.items():
        pipe, val = fm["pipe"], fm["val"]
        if level == "raw":
            groups = {**raw_permutation_groups(config), **(extra_groups or {})}
            parts.append(permutation_drops(lambda X: positive_class_scores(pipe, X), val, val[TARGET],
                                           groups, n_repeats, seed, fold))
        elif level == "model_input":
            model = pipe.named_steps["model"]
            Xt = transform_for_model(pipe, val)
            parts.append(permutation_drops(lambda X: positive_class_scores(model, X), Xt, val[TARGET],
                                           model_input_groups(pipe), n_repeats, seed, fold))
        else:
            raise ValueError(f"Unknown level {level!r}")
    return pd.concat(parts, ignore_index=True)


def summarise_importance(drops: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Across-fold summary: mean AP drop, fold and repeat variability, ranks and negative values."""
    per_fold = drops.groupby(["group", "fold"])["ap_drop"].agg(["mean", "std"]).reset_index()
    per_fold["fold_rank"] = per_fold.groupby("fold")["mean"].rank(ascending=False, method="min")
    out = per_fold.groupby("group").agg(
        ap_drop_mean=("mean", "mean"), ap_drop_fold_sd=("mean", "std"), ap_drop_repeat_sd=("std", "mean"),
        ap_drop_fold_min=("mean", "min"), ap_drop_fold_max=("mean", "max"),
        folds_negative=("mean", lambda s: int((s < 0).sum())),
        best_fold_rank=("fold_rank", "min"), worst_fold_rank=("fold_rank", "max"),
        folds_in_top=("fold_rank", lambda s: int((s <= top).sum())),
    ).reset_index()
    neg = drops.groupby("group")["ap_drop"].apply(lambda s: float((s < 0).mean())).rename("share_negative_repeats")
    out = out.merge(neg, on="group")
    out["rank"] = out["ap_drop_mean"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank").reset_index(drop=True)


def fold_rank_agreement(drops: pd.DataFrame) -> dict:
    """Mean and range of pairwise Spearman correlations between the folds' importance rankings."""
    table = drops.groupby(["group", "fold"])["ap_drop"].mean().unstack("fold")
    rhos = [spearmanr(table[a], table[b]).statistic for i, a in enumerate(table.columns) for b in table.columns[i + 1:]]
    return {"pairs": len(rhos), "spearman_mean": float(np.mean(rhos)), "spearman_min": float(np.min(rhos)),
            "spearman_max": float(np.max(rhos))}
