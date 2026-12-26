"""Phase 4: imbalance handling, bounded tuning, feature sensitivity and operating points.

Usage:  .venv/bin/python scripts/run_phase4_advanced.py

Development partition and persisted folds only; the 885 test rows stay sealed. The design
(strategies, grids, selection rule, operating-policy rules) is read from configs/experiment.yaml,
where it was declared before this script was first run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import classification as C  # noqa: E402
from src import evaluation as E  # noqa: E402
from src import features as F  # noqa: E402
from src import imbalance as I  # noqa: E402
from src.data_dictionary import load_data_dictionary  # noqa: E402
from src.data_loader import PROJECT_ROOT, RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset, sha256_of  # noqa: E402
from src.splits import get_partition, load_split, train_fold_ids, verify_split  # noqa: E402

METRICS = PROJECT_ROOT / "outputs" / "metrics" / "phase4"
FIGURES = PROJECT_ROOT / "outputs" / "figures" / "phase4"
PREDICTIONS = PROJECT_ROOT / "outputs" / "predictions"
PHASE3_FILES = ["outputs/metrics/phase3", "outputs/figures/phase3", "outputs/predictions/phase3_oof_predictions.csv"]
LABELS = {k: v.label for k, v in C.MODEL_SPECS.items()}
STRATEGY_LABELS = {"none": "Baseline", "class_weight": "Class weight", "ros_0.5": "ROS 1:2", "ros_1.0": "ROS 1:1",
                   "smotenc_0.5": "SMOTENC 1:2", "smotenc_1.0": "SMOTENC 1:1", "tuned": "Tuned"}
SUMMARY_METRICS = [
    "average_precision", "roc_auc", "precision", "recall", "f1", "balanced_accuracy", "accuracy", "specificity",
    "false_negative_rate", "prop_flagged", "precision_at_10", "recall_at_10", "lift_at_10", "precision_at_20",
    "recall_at_20", "lift_at_20"]

sns.set_theme(style="whitegrid", context="notebook")


def to_json(obj, name: str) -> None:
    (METRICS / name).write_text(json.dumps(obj, indent=2, default=str))


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=PROJECT_ROOT).stdout.strip()


def experiment_id(group, cfg, model, strategy):
    return f"{group}|{cfg}|{model}|{strategy}"


def primary_of(config_name: str) -> str:
    """'B' -> 'B'; sensitivity names such as 'S3_B_original_zeros' -> 'B'."""
    return config_name if config_name in ("A", "B", "C") else config_name.split("_")[1]


# --- Verification --------------------------------------------------------------------------------

def verify(df, split, dev) -> dict:
    try:
        get_partition(df, split, "test")
        sealed = False
    except PermissionError:
        sealed = True
    phase3_changed = git("status", "--porcelain", "--", *PHASE3_FILES)
    result = {
        "raw_checksum": sha256_of(RAW_DIR / RAW_FILENAME),
        "split_integrity": verify_split(split, df),
        "test_partition_sealed": sealed,
        "test_rows_sealed": len(split["test_row_ids"]),
        "development_rows": int(len(dev)), "development_positives": int(dev[TARGET].sum()),
        "phase3_outputs_unchanged_vs_git": phase3_changed == "",
        "git_commit_at_run": git("rev-parse", "--short", "HEAD"),
    }
    assert sealed and result["phase3_outputs_unchanged_vs_git"], result
    return result


# --- Experiment execution ------------------------------------------------------------------------

class Runner:
    def __init__(self, dev, folds, dictionary):
        self.dev, self.folds, self.dictionary = dev, folds, dictionary
        self.registry, self.oof, self.fits = [], [], []

    def run(self, group, config, model, strategy, params=None, folds=None, store=True):
        params = params or {}
        eid = experiment_id(group, config.name, model, strategy)
        template = I.build_strategy_pipeline(model, config, self.dictionary,
                                             "none" if strategy == "tuned" else strategy)
        if params:
            template.set_params(**params)
        start = time.perf_counter()
        oof, fits = C.cross_validate_pipeline(template, config, model, self.dev, folds if folds is not None else self.folds, eid)
        seconds = time.perf_counter() - start
        if store:
            self.registry.append({"experiment_id": eid, "group": group, "configuration": config.name, "model": model,
                                  "strategy": strategy, "params": json.dumps(params, default=str),
                                  "raw_features": len(config.raw_features), "cv_seconds": round(seconds, 2)})
            self.oof.append(oof)
            self.fits += fits
        print(f"  {eid:<62} AP {E.threshold_metrics(oof.y_true, oof.score)['average_precision']:.3f} (pooled)  {seconds:.1f}s")
        return eid, oof


def paired_vs(per_fold: pd.DataFrame, eid: str, ref: str, metric="average_precision") -> dict:
    a = per_fold[per_fold["experiment_id"] == eid].set_index("fold")[metric]
    b = per_fold[per_fold["experiment_id"] == ref].set_index("fold")[metric]
    d = (a - b).sort_index()
    return {"experiment_id": eid, "reference": ref, "metric": metric,
            **{f"diff_fold_{k}": v for k, v in d.items()},
            "mean_diff": d.mean(), "std_diff": d.std(ddof=1), "folds_positive": int((d > 0).sum()), "n_folds": len(d)}


def select_preferred(summary: pd.DataFrame, registry: pd.DataFrame, cfg: str) -> dict:
    """Predeclared rule (configs/experiment.yaml phase4.selection_rule)."""
    s = summary.merge(registry, on="experiment_id")
    s = s[(s["configuration"] == cfg) & s["group"].isin(["imbalance", "tuning"])].copy()
    best = s.loc[s["average_precision_mean"].idxmax()]
    floor = best["average_precision_mean"] - best["average_precision_std"]
    eligible = s[s["average_precision_mean"] >= floor].copy()
    eligible["model_rank"] = (eligible["model"] != "logistic_regression").astype(int)
    eligible["strategy_rank"] = eligible["strategy"].map(
        lambda x: 2 if x.startswith("smotenc") else 1 if x.startswith("ros") else 0)
    chosen = eligible.sort_values(["model_rank", "strategy_rank", "average_precision_mean"],
                                  ascending=[True, True, False]).iloc[0]
    return {
        "configuration": cfg, "best_by_mean_ap": best["experiment_id"],
        "best_mean_ap": best["average_precision_mean"], "best_fold_sd": best["average_precision_std"],
        "eligibility_floor": floor,
        "eligible": eligible.sort_values("average_precision_mean", ascending=False)[
            ["experiment_id", "average_precision_mean", "average_precision_std"]].to_dict("records"),
        "preferred": chosen["experiment_id"], "preferred_mean_ap": chosen["average_precision_mean"],
        "preferred_fold_sd": chosen["average_precision_std"], "preferred_params": chosen["params"],
    }


# --- Operating points ----------------------------------------------------------------------------

def operating_points(oof: pd.DataFrame, eid: str, label: str, precision_multiple: float) -> tuple[list[dict], pd.DataFrame]:
    g = oof[oof["experiment_id"] == eid]
    prevalence = g["y_true"].mean()
    sweep = E.threshold_sweep(g["y_true"], g["score"])
    rows = []

    def add(policy, evaluation, metrics, threshold=None, **extra):
        rows.append({"experiment_id": eid, "label": label, "policy": policy, "evaluation": evaluation,
                     "threshold": threshold, **{k: metrics.get(k) for k in
                     ["precision", "recall", "f1", "specificity", "balanced_accuracy", "tp", "fp", "fn", "tn",
                      "n_flagged", "prop_flagged"]}, **extra})

    add("default score > 0.5", "pooled OOF", E.threshold_metrics(g["y_true"], g["score"]), 0.5)
    for rule, kwargs in [("max_f1", {}), ("min_precision", {"min_precision": precision_multiple * prevalence})]:
        t = E.select_threshold(sweep, rule, **kwargs)
        name = "threshold: max F1" if rule == "max_f1" else f"threshold: max recall s.t. precision >= {precision_multiple:g}x prevalence"
        if t is not None:
            add(name, "pooled OOF (chosen and evaluated on same rows; optimistic)",
                E.threshold_metrics(g["y_true"], g["score"], t, inclusive=True), t)
        cv = E.cross_validated_threshold(g, rule, precision_multiple if rule == "min_precision" else None)
        means = cv.drop(columns="fold").mean(numeric_only=True).to_dict()
        add(name, "fold mean, threshold chosen on other 4 folds", means, means.get("threshold"),
            threshold_sd=cv["threshold"].std(ddof=1), recall_sd=cv["recall"].std(ddof=1),
            precision_sd=cv["precision"].std(ddof=1))
    n = len(g)
    for cap in E.CAPACITIES:
        t = E.top_k_metrics(g["y_true"], g["score"], cap)
        cutoff = float(np.sort(g["score"].to_numpy())[::-1][t["k"] - 1])
        rows.append({"experiment_id": eid, "label": label, "policy": f"capacity top {int(cap * 100)}%",
                     "evaluation": "pooled OOF", "threshold": cutoff, "precision": t["precision_at_k"],
                     "recall": t["recall_at_k"], "tp": t["expected_tp"], "fp": t["k"] - t["expected_tp"],
                     "fn": g["y_true"].sum() - t["expected_tp"],
                     "tn": n - t["k"] - (g["y_true"].sum() - t["expected_tp"]),
                     "n_flagged": t["k"], "prop_flagged": t["k"] / n, "lift": t["lift"]})
        fold_vals = []
        for _, fg in g.groupby("fold"):
            fold_vals.append(E.top_k_metrics(fg["y_true"], fg["score"], cap))
        fv = pd.DataFrame(fold_vals)
        rows.append({"experiment_id": eid, "label": label, "policy": f"capacity top {int(cap * 100)}%",
                     "evaluation": "fold mean", "precision": fv["precision_at_k"].mean(),
                     "recall": fv["recall_at_k"].mean(), "n_flagged": fv["k"].mean(), "lift": fv["lift"].mean(),
                     "precision_sd": fv["precision_at_k"].std(ddof=1), "recall_sd": fv["recall_at_k"].std(ddof=1)})
        rows.append({"experiment_id": "random reference", "label": "Random selection (expected)",
                     "policy": f"capacity top {int(cap * 100)}%", "evaluation": "expected value",
                     "precision": prevalence, "recall": t["k"] / n, "n_flagged": t["k"], "lift": 1.0})
    return rows, sweep.assign(experiment_id=eid)


# --- Figures -------------------------------------------------------------------------------------

def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_imbalance(per_fold, registry, prevalence):
    imb = registry[registry["group"] == "imbalance"]
    cands = imb[["configuration", "model"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(1, len(cands), figsize=(4.2 * len(cands), 4.3), sharey=True)
    for ax, (cfg, model) in zip(axes, cands):
        sub = imb[(imb["configuration"] == cfg) & (imb["model"] == model)]
        for i, row in enumerate(sub.itertuples()):
            vals = per_fold[per_fold["experiment_id"] == row.experiment_id]["average_precision"]
            ax.bar(i, vals.mean(), yerr=vals.std(ddof=1), capsize=3,
                   color="#4C72B0" if row.strategy == "none" else "#8FAADC")
            ax.scatter(np.full(len(vals), i), vals, s=8, color="black", zorder=3)
        ax.axhline(prevalence, ls="--", color="crimson", lw=1)
        ax.set_xticks(range(len(sub)), [STRATEGY_LABELS[s] for s in sub["strategy"]], rotation=30, fontsize=8)
        ax.set_title(f"{cfg}: {LABELS[model]}", fontsize=10)
    axes[0].set_ylabel("Average Precision (fold mean ± SD)")
    fig.suptitle("Imbalance strategies: ranking quality (dots = folds; dashed = prevalence)")
    save(fig, "fig01_imbalance_strategies_ap.png")


def fig_baseline_vs_improved(summary, registry, prevalence):
    s = summary.merge(registry, on="experiment_id")
    s = s[s["group"].isin(["imbalance", "tuning"])]
    rows = []
    for (cfg, model), g in s.groupby(["configuration", "model"], sort=False):
        base = g[g["strategy"] == "none"].iloc[0]
        others = g[~g["strategy"].isin(["none", "tuned"])]
        best_imb = others.loc[others["average_precision_mean"].idxmax()]
        tuned = g[g["strategy"] == "tuned"].iloc[0]
        for kind, r in [("Baseline", base), (f"Best imbalance ({STRATEGY_LABELS[best_imb['strategy']]})", best_imb),
                        ("Tuned", tuned)]:
            rows.append({"candidate": f"{cfg}: {LABELS[model]}", "kind": kind.split(" (")[0], "detail": kind,
                         "mean": r["average_precision_mean"], "sd": r["average_precision_std"]})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    cands = t["candidate"].unique()
    colours = {"Baseline": "#4C72B0", "Best imbalance": "#8FAADC", "Tuned": "#55A868"}
    for j, kind in enumerate(colours):
        sub = t[t["kind"] == kind].set_index("candidate").loc[cands]
        ax.bar(np.arange(len(cands)) + (j - 1) * 0.27, sub["mean"], 0.27, yerr=sub["sd"], capsize=3,
               color=colours[kind], label=kind)
    ax.axhline(prevalence, ls="--", color="crimson", lw=1, label="Prevalence")
    ax.set_xticks(range(len(cands)), cands)
    ax.set_ylabel("Mean CV AP ± fold SD")
    ax.set_title("Baseline vs best imbalance strategy vs tuned (development CV; tuned is selection-optimistic)")
    ax.legend(fontsize=8)
    save(fig, "fig02_baseline_vs_improved_ap.png")
    return t


def fig_sensitivity(paired: pd.DataFrame, registry):
    s = paired.merge(registry, on="experiment_id")
    s = s[s["group"] == "sensitivity"].copy()
    s["label"] = s["configuration"] + " · " + s["model"].map(LABELS)
    s = s.sort_values(["configuration", "model"])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(s) + 1.5))
    for i, r in enumerate(s.itertuples()):
        vals = [getattr(r, f"diff_fold_{k}") for k in range(5)]
        ax.scatter(vals, np.full(5, i), s=12, color="grey", zorder=3)
        ax.barh(i, r.mean_diff, color="#4C72B0" if r.mean_diff >= 0 else "#C44E52", alpha=0.7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(s)), s["label"], fontsize=8)
    ax.set_xlabel("AP difference vs the same model on the primary configuration (bar = mean, dots = folds)")
    ax.set_title("One-factor sensitivity experiments (development CV)")
    save(fig, "fig03_sensitivity_paired_ap.png")


def fig_pr(oof, curves, prevalence):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, cfg in zip(axes, ["B", "C"]):
        for eid, label in curves[cfg]:
            g = oof[oof["experiment_id"] == eid]
            p, r, _ = precision_recall_curve(g["y_true"], g["score"])
            ax.step(r, p, where="post", label=label)
        ax.axhline(prevalence, ls="--", color="crimson", lw=1, label="Prevalence")
        ax.set_xlabel("Recall")
        ax.set_title(f"Configuration {cfg} (pooled OOF)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Precision")
    save(fig, "fig04_pr_curves_leading_candidates.png")


def fig_threshold_curves(sweeps, labels):
    fig1, axes1 = plt.subplots(1, len(labels), figsize=(6 * len(labels), 4.3), sharey=True)
    fig2, axes2 = plt.subplots(1, len(labels), figsize=(6 * len(labels), 4.3), sharey=True)
    for ax1, ax2, (eid, label) in zip(np.atleast_1d(axes1), np.atleast_1d(axes2), labels):
        sw = sweeps[sweeps["experiment_id"] == eid].sort_values("threshold")
        ax1.plot(sw["threshold"], sw["precision"], label="Precision")
        ax1.plot(sw["threshold"], sw["recall"], label="Recall")
        ax2.plot(sw["threshold"], sw["f1"], label="F1", color="#55A868")
        ax2.plot(sw["threshold"], sw["prop_flagged"], label="Proportion flagged", color="#8172B3")
        for ax in (ax1, ax2):
            ax.axvline(0.5, ls=":", color="grey")
            ax.set_xlabel("Decision threshold (flag score >= t)")
            ax.set_title(label, fontsize=10)
            ax.legend(fontsize=8)
    np.atleast_1d(axes1)[0].set_ylabel("Pooled OOF value")
    np.atleast_1d(axes2)[0].set_ylabel("Pooled OOF value")
    fig1.suptitle("Precision and recall versus threshold (dotted = default 0.5)")
    fig2.suptitle("F1 and proportion of students flagged versus threshold")
    save(fig1, "fig05_precision_recall_vs_threshold.png")
    save(fig2, "fig06_f1_flagged_vs_threshold.png")


def fig_capacity(ops: pd.DataFrame, order: list[tuple[str, str]]):
    cap = ops[(ops["policy"].str.startswith("capacity")) & (ops["evaluation"].isin(["pooled OOF", "expected value"]))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, metric in zip(axes, ["precision", "recall"]):
        for j, policy in enumerate(["capacity top 10%", "capacity top 20%"]):
            sub = cap[cap["policy"] == policy]
            vals = [sub[sub["experiment_id"] == eid][metric].iloc[0] for eid, _ in order]
            ax.bar(np.arange(len(order)) + (j - 0.5) * 0.38, vals, 0.38, label=policy)
        rnd = cap[cap["experiment_id"] == "random reference"]
        for policy, ls in [("capacity top 10%", "--"), ("capacity top 20%", ":")]:
            ax.axhline(rnd[rnd["policy"] == policy][metric].iloc[0], color="crimson", ls=ls, lw=1,
                       label=f"Random, {policy[-3:]}")
        ax.set_xticks(range(len(order)), [lab for _, lab in order], rotation=20, fontsize=8)
        ax.set_title(f"{metric.capitalize()} at fixed outreach capacity (pooled OOF)")
        ax.legend(fontsize=7)
    save(fig, "fig07_capacity_comparison.png")


def fig_confusions(ops: pd.DataFrame, panels: list[tuple[str, str, str]]):
    fig, axes = plt.subplots(2, len(panels) // 2, figsize=(3.6 * len(panels) // 2, 8))
    fig.subplots_adjust(hspace=0.6)
    for ax, (eid, policy, title) in zip(axes.ravel(), panels):
        r = ops[(ops["experiment_id"] == eid) & (ops["policy"] == policy) & (ops["evaluation"].str.startswith("pooled"))].iloc[0]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=float)
        sns.heatmap(cm, annot=True, fmt=".0f", cbar=False, cmap="Blues", ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"])
        ax.set_title(f"{title}\nrecall {r['recall']:.2f}, precision {r['precision']:.2f}", fontsize=8)
    fig.suptitle("Pooled OOF confusion matrices: baseline vs development operating points (optimistic where chosen on same rows)", fontsize=10)
    save(fig, "fig08_confusion_matrices_operating_points.png")


def fig_ranking_vs_default(summary, registry):
    s = summary.merge(registry, on="experiment_id")
    s = s[s["group"] == "imbalance"]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for (cfg, model), g in s.groupby(["configuration", "model"]):
        ax.scatter(g["average_precision_mean"], g["recall_mean"], label=f"{cfg}: {LABELS[model]}")
        for r in g.itertuples():
            ax.annotate(STRATEGY_LABELS[r.strategy], (r.average_precision_mean, r.recall_mean), fontsize=6,
                        xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("Mean CV Average Precision (ranking)")
    ax.set_ylabel("Mean CV recall at score > 0.5 (operating point)")
    ax.set_title("Imbalance handling moves the default operating point far more than ranking")
    ax.legend(fontsize=7)
    save(fig, "fig09_ranking_vs_default_recall.png")


# --- main ----------------------------------------------------------------------------------------

def main() -> None:
    for d in (METRICS, FIGURES, PREDICTIONS):
        d.mkdir(parents=True, exist_ok=True)
    design = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment.yaml").read_text())["phase4"]
    dictionary = load_data_dictionary()
    # Sensitivity configs are built from "B"/"C"; relabel them so experiment ids stay unique.
    configs = {**F.primary_configs(dictionary),
               **{k: replace(v, name=k) for k, v in F.sensitivity_configs(dictionary).items()}}
    df, split = load_dataset(), load_split()
    dev, folds = get_partition(df, split, "train"), train_fold_ids(split)
    prevalence = float(dev[TARGET].mean())
    to_json(verify(df, split, dev), "verification.json")
    runner = Runner(dev, folds, dictionary)
    candidates = [(c["configuration"], c["model"]) for c in design["candidates"]]

    print("Baseline reproduction and imbalance strategies ...")
    phase3 = pd.read_csv(PREDICTIONS / "phase3_oof_predictions.csv")
    reproduction = {}
    for cfg, model in candidates:
        strategies = list(design["imbalance_strategies"])
        if cfg in design["smotenc"]["configurations"]:
            strategies += design["smotenc"]["strategies"]
        for strategy in strategies:
            eid, oof = runner.run("imbalance", configs[cfg], model, strategy)
            if strategy == "none":
                ref = phase3[(phase3["configuration"] == cfg) & (phase3["model"] == model)].reset_index(drop=True)
                reproduction[eid] = float(np.abs(oof["score"].to_numpy() - ref["score"].to_numpy()).max())
    assert max(reproduction.values()) < 1e-12, reproduction

    print("SMOTENC integrity audit (fold-0 training rows) ...")
    fold0_train = dev[dev[ROW_ID].map(folds) != 0]
    to_json({cfg: [I.smotenc_integrity_audit(configs[cfg], dictionary, fold0_train, r) for r in (0.5, 1.0)]
             for cfg in ("B", "C")}, "smotenc_integrity_audit.json")

    print("Bounded hyperparameter search ...")
    tuning_rows = []
    for cfg, model in candidates:
        grid = design["tuning"]["grids"][model]
        template = I.build_strategy_pipeline(model, configs[cfg], dictionary, "none")
        start = time.perf_counter()
        res = I.grid_search(template, grid, dev, folds)
        seconds = time.perf_counter() - start
        res.to_csv(METRICS / f"tuning_{cfg}_{model}.csv", index=False)
        best = json.loads(res.iloc[0]["params"])
        eid, oof = runner.run("tuning", configs[cfg], model, "tuned", best)
        fold_ap = E.per_fold_metrics(oof)["average_precision"].to_numpy()
        assert np.allclose(fold_ap, res.iloc[0][[f"ap_fold_{k}" for k in range(5)]].to_numpy(dtype=float)), eid
        n_combos = int(np.prod([len(v) for v in grid.values()]))
        tuning_rows.append({"configuration": cfg, "model": model, "search_space": json.dumps(grid),
                            "n_candidates": n_combos, "n_fits": n_combos * 5, "search_seconds": round(seconds, 1),
                            "selected_params": json.dumps(best), "selected_ap_mean": res.iloc[0]["ap_mean"],
                            "selected_ap_std": res.iloc[0]["ap_std"], "experiment_id": eid})
    pd.DataFrame(tuning_rows).to_csv(METRICS / "tuning_summary.csv", index=False)

    print("Feature and preprocessing sensitivity ...")
    for model, names in design["sensitivity"].items():
        for name in names:
            runner.run("sensitivity", configs[name], model, "none")

    registry = pd.DataFrame(runner.registry)
    assert registry["experiment_id"].is_unique
    oof_all = pd.concat(runner.oof, ignore_index=True)
    coverage = E.check_oof_coverage(oof_all.assign(configuration=oof_all["experiment_id"]), dev[ROW_ID])
    fits = pd.DataFrame(runner.fits)
    assert fits["imputer_medians_match_fold"].all() and fits["onehot_categories_match_fold"].all()
    assert set(fits["preprocess_fit_rows"]) <= {2831, 2832}

    per_fold = E.per_fold_metrics(oof_all)
    summary = E.summarise_folds(per_fold, SUMMARY_METRICS, by=("experiment_id",))
    # Every sensitivity model/primary pair is also a candidate, so its baseline already exists.
    baseline_of = {(cfg, model): experiment_id("imbalance", cfg, model, "none") for cfg, model in candidates}

    paired = []
    for r in registry.itertuples():
        ref = baseline_of[(primary_of(r.configuration), r.model)]
        if r.experiment_id != ref:
            paired.append(paired_vs(per_fold, r.experiment_id, ref))
    paired = pd.DataFrame(paired)

    pooled = pd.DataFrame([{"experiment_id": eid, "evaluation": "pooled OOF", **E.threshold_metrics(g["y_true"], g["score"])}
                           for eid, g in oof_all.groupby("experiment_id", sort=False)])

    oof_all.to_csv(PREDICTIONS / "phase4_oof_predictions.csv", index=False)
    registry.to_csv(METRICS / "experiment_registry.csv", index=False)
    fits.to_csv(METRICS / "fold_fit_records.csv", index=False)
    per_fold.to_csv(METRICS / "per_fold_metrics.csv", index=False)
    summary.to_csv(METRICS / "cv_summary.csv", index=False)
    pooled.to_csv(METRICS / "oof_pooled_default_threshold.csv", index=False)
    paired.to_csv(METRICS / "paired_vs_baseline_ap.csv", index=False)

    view = summary.merge(registry, on="experiment_id").merge(
        paired[["experiment_id", "mean_diff", "std_diff", "folds_positive"]], on="experiment_id", how="left")
    cols = ["group", "configuration", "model", "strategy", "params", "average_precision_mean", "average_precision_std",
            "mean_diff", "std_diff", "folds_positive", "roc_auc_mean", "recall_mean", "precision_mean",
            "precision_undefined_folds", "f1_mean", "balanced_accuracy_mean", "prop_flagged_mean",
            "precision_at_10_mean", "recall_at_20_mean", "experiment_id"]
    view[view["group"] == "imbalance"][cols].to_csv(METRICS / "imbalance_comparison.csv", index=False)
    view[view["group"] == "sensitivity"][cols].to_csv(METRICS / "sensitivity_results.csv", index=False)

    print("S3 Course 171 breakdown ...")
    course = dev.set_index(ROW_ID)["Course"]
    s3_rows = []
    for model in ("logistic_regression", "random_forest"):
        aware = oof_all[oof_all["experiment_id"] == baseline_of[("B", model)]].set_index(ROW_ID)
        orig = oof_all[oof_all["experiment_id"] == experiment_id(
            "sensitivity", "S3_B_original_zeros", model, "none")].set_index(ROW_ID)
        orig = orig.loc[aware.index]
        is171 = course.loc[aware.index] == 171
        for name, mask in [("Course 171", is171), ("Other courses", ~is171), ("All", is171 | ~is171)]:
            y = aware.loc[mask, "y_true"]
            row = {"model": model, "group": name, "n": int(mask.sum()), "debtors": int(y.sum()),
                   "mean_score_aware": aware.loc[mask, "score"].mean(), "mean_score_original": orig.loc[mask, "score"].mean(),
                   "mean_abs_score_change": (aware.loc[mask, "score"] - orig.loc[mask, "score"]).abs().mean()}
            if 0 < y.sum() < len(y):
                row["ap_aware"] = E.threshold_metrics(y, aware.loc[mask, "score"])["average_precision"]
                row["ap_original"] = E.threshold_metrics(y, orig.loc[mask, "score"])["average_precision"]
            s3_rows.append(row)
    pd.DataFrame(s3_rows).to_csv(METRICS / "s3_course171_breakdown.csv", index=False)

    print("Selection (predeclared rule) ...")
    selection = {cfg: select_preferred(summary, registry, cfg) for cfg in ("B", "C")}
    to_json(selection, "selection.json")

    print("Alternative-fold check (folds not used for selection) ...")
    alt = StratifiedKFold(n_splits=design["alternative_fold_check"]["n_splits"], shuffle=True,
                          random_state=design["alternative_fold_check"]["seed"])
    alt_assign = np.empty(len(dev), dtype=int)
    for k, (_, val_idx) in enumerate(alt.split(dev, dev[TARGET])):
        alt_assign[val_idx] = k
    alt_folds = pd.Series(alt_assign, index=dev[ROW_ID].to_numpy())
    alt_rows = []
    for cfg, model in candidates:
        tuned_params = json.loads(registry.set_index("experiment_id").loc[experiment_id("tuning", cfg, model, "tuned"), "params"])
        for strategy, params in [("none", {}), ("tuned", tuned_params)]:
            _, oof = runner.run("alt_folds", configs[cfg], model, strategy, params, folds=alt_folds, store=False)
            ap = E.per_fold_metrics(oof)["average_precision"]
            primary = summary.set_index("experiment_id").loc[
                experiment_id("imbalance" if strategy == "none" else "tuning", cfg, model, strategy)]
            alt_rows.append({"configuration": cfg, "model": model, "setting": strategy, "params": json.dumps(params),
                             "ap_mean_persisted_folds": primary["average_precision_mean"],
                             "ap_mean_alternative_folds": ap.mean(), "ap_std_alternative_folds": ap.std(ddof=1)})
    alt_df = pd.DataFrame(alt_rows)
    alt_df.to_csv(METRICS / "alternative_fold_check.csv", index=False)

    print("Operating points ...")
    precision_multiple = 2.0
    op_targets = []
    for cfg in ("B", "C"):
        pref = selection[cfg]["preferred"]
        op_targets.append((pref, f"{cfg} preferred: {LABELS[pref.split('|')[2]]} ({pref.split('|')[3]})"))
        for model in sorted({m for c, m in candidates if c == cfg}):
            base = baseline_of[(cfg, model)]
            if base != pref:
                op_targets.append((base, f"{cfg} baseline: {LABELS[model]}"))
    ops, sweeps = [], []
    for eid, label in op_targets:
        rows, sweep = operating_points(oof_all, eid, label, precision_multiple)
        ops += rows
        sweeps.append(sweep)
    ops = pd.DataFrame(ops).drop_duplicates(subset=["experiment_id", "policy", "evaluation"])
    sweeps = pd.concat(sweeps, ignore_index=True)
    ops.to_csv(METRICS / "operating_points.csv", index=False)
    sweeps.to_csv(METRICS / "threshold_sweeps.csv", index=False)

    proposed = {}
    for cfg in ("B", "C"):
        pref = selection[cfg]["preferred"]
        row = ops[(ops["experiment_id"] == pref) & (ops["policy"] == "capacity top 20%") & (ops["evaluation"] == "pooled OOF")].iloc[0]
        proposed[cfg] = {
            "experiment_id": pref, "params": selection[cfg]["preferred_params"],
            "policy": "flag the highest-scoring 20% of the evaluated cohort (fixed capacity, ties averaged)",
            "development_pooled_oof": {k: row[k] for k in ["precision", "recall", "lift", "n_flagged"]},
            "equivalent_development_score_cutoff": row["threshold"],
            "status": "proposed; not yet tested on the held-out data; development estimates are optimistic",
        }
    to_json(proposed, "proposed_operating_policy.json")

    print("Figures ...")
    fig_imbalance(per_fold, registry, prevalence)
    improved = fig_baseline_vs_improved(summary, registry, prevalence)
    improved.to_csv(METRICS / "baseline_vs_improved.csv", index=False)
    fig_sensitivity(paired, registry)
    curves = {cfg: [(selection[cfg]["preferred"], f"Preferred: {selection[cfg]['preferred'].split('|', 2)[2]}")]
              + [(baseline_of[(cfg, m)], f"Baseline: {LABELS[m]}") for c, m in candidates if c == cfg
                 and baseline_of[(cfg, m)] != selection[cfg]["preferred"]] for cfg in ("B", "C")}
    fig_pr(oof_all, curves, prevalence)
    fig_threshold_curves(sweeps, [(selection[c]["preferred"], f"{c} preferred") for c in ("B", "C")])
    fig_capacity(ops, op_targets)
    panels = []
    for cfg in ("B", "C"):
        pref = selection[cfg]["preferred"]
        base = baseline_of[(cfg, pref.split("|")[2])]
        panels += [(base, "default score > 0.5", f"{cfg} baseline @ 0.5"),
                   (pref, "default score > 0.5", f"{cfg} preferred @ 0.5"),
                   (pref, "threshold: max F1", f"{cfg} preferred @ max-F1"),
                   (pref, "capacity top 20%", f"{cfg} preferred @ top 20%")]
    fig_confusions(ops, panels)
    fig_ranking_vs_default(summary, registry)

    to_json({"baseline_reproduction_max_abs_diff": reproduction, "oof_coverage_experiments": len(coverage),
             "n_experiments": len(registry), "precision_floor_multiple": precision_multiple,
             "prevalence": prevalence}, "run_summary.json")
    print(json.dumps(selection, indent=1, default=str))


if __name__ == "__main__":
    main()
