"""Phase 3: baseline classifiers x feature configurations A/B/C on the persisted CV folds.

Usage:  .venv/bin/python scripts/run_phase3_baselines.py

Development (training) partition only; the test partition stays sealed. For every fold a fresh
clone of the full preprocessing + model pipeline is fitted on that fold's training rows. No class
weights, resampling, threshold tuning or hyperparameter search (Phase 4).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import classification as C  # noqa: E402
from src import evaluation as E  # noqa: E402
from src import features as F  # noqa: E402
from src.data_dictionary import load_data_dictionary  # noqa: E402
from src.data_loader import PROJECT_ROOT, RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset, sha256_of  # noqa: E402
from src.preprocessing import build_preprocessor, column_groups  # noqa: E402
from src.splits import get_partition, load_split, train_fold_ids, verify_split  # noqa: E402

METRICS = PROJECT_ROOT / "outputs" / "metrics" / "phase3"
FIGURES = PROJECT_ROOT / "outputs" / "figures" / "phase3"
PREDICTIONS = PROJECT_ROOT / "outputs" / "predictions"
CONFIG_ORDER = ["A", "B", "C"]
MODEL_ORDER = list(C.MODEL_SPECS)
LABELS = {k: v.label for k, v in C.MODEL_SPECS.items()}
FOLD_METRICS = ["average_precision", "roc_auc", "precision", "recall", "f1", "balanced_accuracy", "accuracy",
                "specificity", "false_negative_rate", "prop_flagged", "precision_at_10", "recall_at_10",
                "lift_at_10", "precision_at_20", "recall_at_20", "lift_at_20"]
CONFIG_COLOURS = {"A": "#8C8C8C", "B": "#4C72B0", "C": "#DD8452"}

sns.set_theme(style="whitegrid", context="notebook")


def to_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=PROJECT_ROOT, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# --- 1. Pre-experiment verification --------------------------------------------------------------

def _infrequent_levels(pre, config, dictionary) -> dict:
    onehot = pre.named_steps["columns"].named_transformers_["nominal"]
    nominal = column_groups(config, dictionary)["nominal"]
    return {col: (None if cats is None else [int(c) for c in cats])
            for col, cats in zip(nominal, onehot.infrequent_categories_)}


def _encode_unseen_course(pre, template_row: pd.DataFrame) -> dict:
    probe = template_row.copy()
    probe["Course"] = 99999
    out = pre.transform(probe).iloc[0]
    course_cols = [c for c in out.index if c.startswith("Course_")]
    return {
        "active_course_columns": [c for c in course_cols if out[c] == 1],
        "width_unchanged": int(len(out)) == int(pre.transform(template_row).shape[1]),
        "no_error": True,
    }


def unseen_category_check(dev: pd.DataFrame, folds: pd.Series, config, dictionary) -> dict:
    """Unseen nominal codes under min_frequency=0.01, handle_unknown='infrequent_if_exist'.

    Case 1 (infrequent group exists): fit on fold-0 training rows; an unseen Course code goes to
    ``Course_infrequent_sklearn``. Case 2 (no infrequent group): fit on fold-0 training rows from the
    five largest courses only, so every Course level is frequent; an unseen code becomes all zeros.
    """
    train = dev[dev[ROW_ID].map(folds) != 0]
    pre = build_preprocessor(config, dictionary).fit(train)
    case1 = {"fit_rows": int(len(train)), "infrequent_levels_by_feature": _infrequent_levels(pre, config, dictionary),
             **_encode_unseen_course(pre, train.head(1))}
    top_courses = train["Course"].value_counts().index[:5]
    subset = train[train["Course"].isin(top_courses)]
    pre2 = build_preprocessor(config, dictionary).fit(subset)
    levels2 = _infrequent_levels(pre2, config, dictionary)
    case2 = {"fit_rows": int(len(subset)), "course_infrequent_levels": levels2["Course"],
             **_encode_unseen_course(pre2, subset.head(1))}
    return {
        "case1_infrequent_group_exists": case1,
        "case1_unseen_to_infrequent": case1["active_course_columns"] == ["Course_infrequent_sklearn"],
        "case2_no_infrequent_group": case2,
        "case2_unseen_all_zeros": levels2["Course"] is None and case2["active_course_columns"] == [],
    }


def course_pooling_by_fold(dev: pd.DataFrame, folds: pd.Series, config, dictionary) -> dict:
    """Which Course levels each fold's training rows pool as infrequent (fold-specific vocabulary)."""
    out = {}
    fold_of = dev[ROW_ID].map(folds)
    for fold in sorted(fold_of.unique()):
        pre = build_preprocessor(config, dictionary).fit(dev[fold_of != fold])
        levels = _infrequent_levels(pre, config, dictionary)
        out[int(fold)] = {"course_infrequent": levels["Course"],
                          "n_transformed_columns": int(len(pre.get_feature_names_out()))}
    full = build_preprocessor(config, dictionary).fit(dev)
    out["all_development_rows (reference only)"] = {
        "course_infrequent": _infrequent_levels(full, config, dictionary)["Course"],
        "n_transformed_columns": int(len(full.get_feature_names_out()))}
    return out


def fold_unseen_levels(dev: pd.DataFrame, folds: pd.Series, nominal: list[str]) -> list[dict]:
    """How many validation rows per fold carry a nominal code absent from that fold's training rows."""
    rows = []
    fold_of = dev[ROW_ID].map(folds)
    for fold in sorted(fold_of.unique()):
        train, val = dev[fold_of != fold], dev[fold_of == fold]
        for col in nominal:
            unseen = ~val[col].isin(set(train[col]))
            if unseen.any():
                rows.append({"fold": int(fold), "feature": col, "val_rows_with_unseen_code": int(unseen.sum()),
                             "codes": sorted(int(v) for v in val.loc[unseen, col].unique())})
    return rows


def pre_experiment_verification(df, split, dev, folds, configs, dictionary) -> dict:
    a, b, c = (configs[k] for k in CONFIG_ORDER)
    availability = dict(zip(dictionary["feature"], dictionary["availability"]))
    try:
        get_partition(df, split, "test")
        test_sealed = False
    except PermissionError:
        test_sealed = True
    fold_sizes = dev[ROW_ID].map(folds).value_counts().sort_index()
    result = {
        "raw_checksum": sha256_of(RAW_DIR / RAW_FILENAME),
        "split_integrity": verify_split(split, df),
        "test_partition_sealed": test_sealed,
        "development_rows": int(len(dev)), "development_positives": int(dev[TARGET].sum()),
        "validation_rows_per_fold": {int(k): int(v) for k, v in fold_sizes.items()},
        "training_rows_per_fold": {int(k): int(len(dev) - v) for k, v in fold_sizes.items()},
        "a_minus_tuition_equals_b": [x for x in a.output_columns if x != F.TUITION] == b.output_columns,
        "a_b_symmetric_difference": sorted(set(a.output_columns) ^ set(b.output_columns)),
        "c_all_enrollment_time": all(availability.get(x) == "enrollment" for x in c.output_columns),
        "c_excluded_later_or_undocumented": sorted(
            f for f, av in availability.items() if av not in {"enrollment"} and f not in c.output_columns),
        "unseen_category_behaviour": unseen_category_check(dev, folds, c, dictionary),
        "course_pooling_by_fold_config_C": course_pooling_by_fold(dev, folds, c, dictionary),
        "validation_codes_unseen_in_fold_training": fold_unseen_levels(dev, folds, column_groups(b, dictionary)["nominal"]),
    }
    assert result["test_partition_sealed"] and result["a_minus_tuition_equals_b"] and result["c_all_enrollment_time"]
    assert result["a_b_symmetric_difference"] == [F.TUITION]
    assert set(result["training_rows_per_fold"].values()) <= {2831, 2832}
    ucb = result["unseen_category_behaviour"]
    assert ucb["case1_unseen_to_infrequent"] and ucb["case2_unseen_all_zeros"]
    return result


# --- 2. Experiments ------------------------------------------------------------------------------

def fold_metric_rows(oof: pd.DataFrame) -> list[dict]:
    rows = []
    for fold, g in oof.groupby("fold"):
        m = E.threshold_metrics(g["y_true"], g["score"])
        for cap in E.CAPACITIES:
            t = E.top_k_metrics(g["y_true"], g["score"], cap)
            tag = int(round(cap * 100))
            m.update({f"precision_at_{tag}": t["precision_at_k"], f"recall_at_{tag}": t["recall_at_k"],
                      f"lift_at_{tag}": t["lift"]})
        rows.append({"configuration": g["configuration"].iat[0], "model": g["model"].iat[0], "fold": int(fold), **m})
    return rows


def run_experiments(configs, dictionary, dev, folds):
    oof_all, fit_records, fold_rows = [], [], []
    for cfg_name in CONFIG_ORDER:
        for model in MODEL_ORDER:
            oof, records = C.cross_validate_oof(model, configs[cfg_name], dictionary, dev, folds)
            oof_all.append(oof)
            fit_records += records
            fold_rows += fold_metric_rows(oof)
            ap = [r["average_precision"] for r in fold_rows[-5:]]
            print(f"  {cfg_name} {model:<20} AP {np.mean(ap):.3f} ± {np.std(ap, ddof=1):.3f}")
    return pd.concat(oof_all, ignore_index=True), pd.DataFrame(fit_records), pd.DataFrame(fold_rows)


# --- 3. Tables -----------------------------------------------------------------------------------

def pooled_tables(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    default_rows, topk_rows = [], []
    for (cfg, model), g in oof.groupby(["configuration", "model"], sort=False):
        default_rows.append({"configuration": cfg, "model": model, "evaluation": "pooled OOF",
                             **E.threshold_metrics(g["y_true"], g["score"])})
        for cap in E.CAPACITIES:
            topk_rows.append({"configuration": cfg, "model": model, "evaluation": "pooled OOF",
                              **E.top_k_metrics(g["y_true"], g["score"], cap),
                              "n_distinct_scores": int(g["score"].nunique())})
    return pd.DataFrame(default_rows), pd.DataFrame(topk_rows)


def paired_differences(per_fold: pd.DataFrame, metric: str = "average_precision") -> pd.DataFrame:
    wide = per_fold.pivot_table(index=["model", "fold"], columns="configuration", values=metric)
    rows = []

    def add(kind, label, diffs):
        diffs = np.asarray(diffs, dtype=float)
        rows.append({"comparison_type": kind, "comparison": label, "metric": metric,
                     **{f"fold_{i}": d for i, d in enumerate(diffs)},
                     "mean_diff": diffs.mean(), "std_diff": diffs.std(ddof=1),
                     "folds_positive": int((diffs > 0).sum()), "n_folds": len(diffs)})

    for model in MODEL_ORDER:
        w = wide.loc[model]
        add("configuration", f"{model}: A - B", w["A"] - w["B"])
        add("configuration", f"{model}: B - C", w["B"] - w["C"])
    by_cfg = per_fold.pivot_table(index=["configuration", "fold"], columns="model", values=metric)
    for cfg in CONFIG_ORDER:
        w = by_cfg.loc[cfg]
        for model in MODEL_ORDER[1:]:
            add("vs_dummy", f"{cfg}: {model} - dummy_prior", w[model] - w["dummy_prior"])
        for model in ["decision_tree", "random_forest", "gradient_boosting"]:
            add("vs_logistic_regression", f"{cfg}: {model} - logistic_regression", w[model] - w["logistic_regression"])
    return pd.DataFrame(rows)


def fold_rank_table(per_fold: pd.DataFrame) -> pd.DataFrame:
    ranked = per_fold[per_fold["model"] != "dummy_prior"].copy()
    ranked["rank_in_fold"] = ranked.groupby(["configuration", "fold"])["average_precision"].rank(ascending=False)
    return ranked.pivot_table(index=["configuration", "model"], columns="fold", values="rank_in_fold").reset_index()


def select_candidates(summary: pd.DataFrame) -> dict:
    """Per deployable configuration: best mean CV AP, plus any model within one fold-SD of it."""
    out = {}
    for cfg in ["B", "C"]:
        s = summary[(summary["configuration"] == cfg) & (summary["model"] != "dummy_prior")]
        s = s.sort_values("average_precision_mean", ascending=False)
        best = s.iloc[0]
        band = best["average_precision_mean"] - best["average_precision_std"]
        out[cfg] = {
            "ranking_by_mean_cv_ap": [
                {"model": r.model, "ap_mean": round(r.average_precision_mean, 4), "ap_std": round(r.average_precision_std, 4)}
                for r in s.itertuples()],
            "best": best["model"],
            "within_one_sd_of_best": s.loc[s["average_precision_mean"] >= band, "model"].tolist(),
        }
    return out


# --- 4. Figures ----------------------------------------------------------------------------------

def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_ap_bars(per_fold, prevalence):
    summary = per_fold.groupby(["model", "configuration"])["average_precision"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.26
    x = np.arange(len(MODEL_ORDER))
    for i, cfg in enumerate(CONFIG_ORDER):
        s = summary[summary["configuration"] == cfg].set_index("model").loc[MODEL_ORDER]
        pos = x + (i - 1) * width
        ax.bar(pos, s["mean"], width, yerr=s["std"], capsize=3, color=CONFIG_COLOURS[cfg],
               label={"A": "A diagnostic (with tuition)", "B": "B leakage-reduced", "C": "C enrollment-time"}[cfg])
        for j, model in enumerate(MODEL_ORDER):
            vals = per_fold[(per_fold["configuration"] == cfg) & (per_fold["model"] == model)]["average_precision"]
            ax.scatter(np.full(len(vals), pos[j]), vals, s=8, color="black", zorder=3)
    ax.axhline(prevalence, ls="--", color="crimson", lw=1, label=f"Prevalence baseline ({prevalence:.3f})")
    ax.set_xticks(x, [LABELS[m] for m in MODEL_ORDER])
    ax.set_ylabel("Average Precision (5-fold CV)")
    ax.set_title("Model-selection CV: mean AP ± fold SD (dots = individual folds)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "fig01_ap_by_configuration.png")


def fig_pr(oof, summary, cfg, name, prevalence):
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for model in MODEL_ORDER[1:]:  # the Dummy's constant score is represented by the prevalence line
        g = oof[(oof["configuration"] == cfg) & (oof["model"] == model)]
        p, r, _ = precision_recall_curve(g["y_true"], g["score"])
        ap = summary.set_index(["configuration", "model"]).loc[(cfg, model), "average_precision_mean"]
        ax.step(r, p, where="post", label=f"{LABELS[model]} (CV AP {ap:.3f})")
    ax.axhline(prevalence, ls="--", color="crimson", lw=1, label=f"Prevalence = Dummy AP ({prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision-recall curves, configuration {cfg} (pooled OOF scores)")
    ax.legend(fontsize=8)
    save(fig, name)


def fig_roc(oof):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, cfg in zip(axes, ["B", "C"]):
        for model in MODEL_ORDER:
            g = oof[(oof["configuration"] == cfg) & (oof["model"] == model)]
            fpr, tpr, _ = roc_curve(g["y_true"], g["score"])
            ax.plot(fpr, tpr, label=LABELS[model])
        ax.plot([0, 1], [0, 1], ls=":", color="grey")
        ax.set_title(f"ROC, configuration {cfg} (pooled OOF)")
        ax.set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[0].legend(fontsize=8)
    save(fig, "fig04_roc_curves_B_C.png")


def fig_confusion(oof, candidates):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, cfg in zip(axes, ["B", "C"]):
        model = candidates[cfg]["best"]
        g = oof[(oof["configuration"] == cfg) & (oof["model"] == model)]
        m = E.threshold_metrics(g["y_true"], g["score"])
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues", ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"])
        ax.set_title(f"{cfg}: {LABELS[model]}\nscore > 0.5, recall {m['recall']:.2f}, flagged {m['n_flagged']}", fontsize=10)
    save(fig, "fig05_confusion_matrices_leading_B_C.png")


def fig_capacity(topk, prevalence):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    models = MODEL_ORDER
    x = np.arange(len(models))
    width = 0.26
    for col, cap in enumerate(E.CAPACITIES):
        for row, metric in enumerate(["precision_at_k", "recall_at_k"]):
            ax = axes[row, col]
            for i, cfg in enumerate(CONFIG_ORDER):
                s = topk[(topk["configuration"] == cfg) & (topk["capacity"] == cap)].set_index("model").loc[models]
                ax.bar(x + (i - 1) * width, s[metric], width, color=CONFIG_COLOURS[cfg], label=f"Config {cfg}")
            ref = prevalence if metric == "precision_at_k" else cap
            ax.axhline(ref, ls="--", color="crimson", lw=1,
                       label="Random selection" if row == 0 and col == 0 else None)
            k = int(topk[topk["capacity"] == cap]["k"].iat[0])
            ax.set_title(f"{'Precision' if row == 0 else 'Recall'} @ top {int(cap * 100)}% (K = {k})", fontsize=10)
            ax.set_xticks(x, [LABELS[m] for m in models], rotation=20, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Illustrative outreach capacities (pooled OOF; tie-averaged; hypothetical capacities)")
    save(fig, "fig06_capacity_precision_recall.png")


# --- main ----------------------------------------------------------------------------------------

def main() -> None:
    for d in (METRICS, FIGURES, PREDICTIONS):
        d.mkdir(parents=True, exist_ok=True)
    dictionary = load_data_dictionary()
    configs = F.primary_configs(dictionary)
    df = load_dataset()
    split = load_split()
    dev = get_partition(df, split, "train")
    folds = train_fold_ids(split)

    print("Pre-experiment verification ...")
    verification = pre_experiment_verification(df, split, dev, folds, configs, dictionary)
    to_json(verification, METRICS / "pre_experiment_verification.json")

    print("Cross-validation (5 folds x 3 configurations x 5 models) ...")
    oof, fits, per_fold = run_experiments(configs, dictionary, dev, folds)
    coverage = E.check_oof_coverage(oof, dev[ROW_ID])
    assert fits["imputer_medians_match_fold"].all() and fits["onehot_categories_match_fold"].all()
    assert set(fits["preprocess_fit_rows"]) <= {2831, 2832}
    scaled = fits["scaler_n_samples_seen"].dropna()
    assert (scaled.astype(int) == fits.loc[scaled.index, "train_rows"]).all()

    oof.to_csv(PREDICTIONS / "phase3_oof_predictions.csv", index=False)
    fits.to_csv(METRICS / "fold_fit_records.csv", index=False)
    per_fold.to_csv(METRICS / "per_fold_metrics.csv", index=False)
    summary = E.summarise_folds(per_fold, FOLD_METRICS)
    summary.to_csv(METRICS / "cv_summary.csv", index=False)
    pooled_default, topk = pooled_tables(oof)
    pooled_default.to_csv(METRICS / "oof_pooled_default_threshold.csv", index=False)
    topk.to_csv(METRICS / "oof_pooled_capacity.csv", index=False)
    paired_differences(per_fold).to_csv(METRICS / "paired_fold_differences_ap.csv", index=False)
    fold_rank_table(per_fold).to_csv(METRICS / "fold_ranks_ap.csv", index=False)
    candidates = select_candidates(summary)
    to_json(candidates, METRICS / "phase4_candidates.json")
    to_json({
        "git_commit_at_run": git_commit(), "seed": C.SEED, "positive_label": C.POSITIVE_LABEL,
        "default_decision_rule": "score > 0.5 (equals predict())",
        "capacities": list(E.CAPACITIES),
        "top_k_rule": "K = floor(capacity x n), min 1; tie-averaged at the cut-off score",
        "std_convention": "sample standard deviation across 5 folds (ddof=1)",
        "models": {k: {"label": v.label, "scaled_numeric_inputs": v.scale, "hyperparameters": v.hyperparameters}
                   for k, v in C.MODEL_SPECS.items()},
        "configurations": {k: {"n_raw": len(v.raw_features), "n_built": len(v.output_columns)} for k, v in configs.items()},
        "oof_coverage": coverage,
    }, METRICS / "experiment_settings.json")

    prevalence = float(dev[TARGET].mean())
    fig_ap_bars(per_fold, prevalence)
    fig_pr(oof, summary, "B", "fig02_pr_curves_B.png", prevalence)
    fig_pr(oof, summary, "C", "fig03_pr_curves_C.png", prevalence)
    fig_roc(oof)
    fig_confusion(oof, candidates)
    fig_capacity(topk, prevalence)

    cols = ["configuration", "model", "average_precision_mean", "average_precision_std", "roc_auc_mean", "recall_mean",
            "precision_mean", "precision_undefined_folds"]
    print(summary[cols].round(3).to_string(index=False))
    print(json.dumps(candidates, indent=1))


if __name__ == "__main__":
    main()
