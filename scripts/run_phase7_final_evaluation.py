"""Phase 7: single held-out evaluation under the frozen protocol (configs/final_evaluation_protocol.yaml).

Usage:
    python scripts/run_phase7_final_evaluation.py --rehearsal   # development folds 1-4 vs fold 0; no test access
    python scripts/run_phase7_final_evaluation.py               # the final evaluation (runs once)
    python scripts/run_phase7_final_evaluation.py --verify      # recompute in memory, compare, never overwrite

The final run refuses to start if the protocol, this runner or src/final_evaluation.py differ from
the committed version, if earlier phase outputs are modified, or if the evaluation manifest already
exists (no second evaluation / model-selection iteration).
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
import sys
import textwrap
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,  # noqa: E402
                             roc_curve, silhouette_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import clustering as CL  # noqa: E402
from src import final_evaluation as FE  # noqa: E402
from src.classification import cross_validate_pipeline, positive_class_scores  # noqa: E402
from src.data_dictionary import load_data_dictionary  # noqa: E402
from src.data_loader import ROW_ID, TARGET, load_dataset  # noqa: E402
from src.splits import get_partition, load_split, train_fold_ids  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

FROZEN_FILES = ["configs/final_evaluation_protocol.yaml", "docs/final_evaluation_protocol.md",
                "src/final_evaluation.py", "scripts/run_phase7_final_evaluation.py"]
PRIOR_OUTPUTS = ["outputs/splits", "outputs/predictions", "outputs/metrics/phase3", "outputs/metrics/phase4",
                 "outputs/metrics/phase5", "outputs/metrics/phase5_addendum", "outputs/metrics/phase6"]
OUT = ROOT / "outputs" / "final_evaluation"
FIG = ROOT / "outputs" / "figures" / "phase7"
MODELS = ROOT / "outputs" / "models" / "final"
REHEARSAL = ROOT / "outputs" / "final_evaluation_rehearsal"
MANIFEST = OUT / "evaluation_manifest.json"
LABELS = {"B_LR": "B Logistic Regression (primary)", "C_LR": "C Logistic Regression (primary)",
          "B_RF": "B Random Forest (comparison)", "C_GB": "C Gradient Boosting (comparison)",
          "A_LR": "A Logistic Regression (diagnostic, uses tuition)", "Dummy": "Dummy (constant score)",
          "CS_LR": "C-S Logistic Regression (sensitivity)"}
COLORS = {"B_LR": "#1f77b4", "C_LR": "#ff7f0e", "B_RF": "#2ca02c", "C_GB": "#d62728", "A_LR": "#7f7f7f",
          "Dummy": "#bcbd22", "CS_LR": "#9467bd"}
BOOT_METRICS = ["average_precision", "roc_auc", "precision_at_20", "recall_at_20", "lift_at_20",
                "precision_at_10", "recall_at_10", "lift_at_10"]


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def git_state() -> dict:
    return {
        "head": git("rev-parse", "HEAD").stdout.strip(),
        "frozen_untracked": [f for f in FROZEN_FILES if git("ls-files", "--error-unmatch", f).returncode != 0],
        "frozen_modified": git("diff", "--name-only", "HEAD", "--", *FROZEN_FILES).stdout.split(),
        "prior_outputs_changed": [ln for ln in git("status", "--porcelain", "--", *PRIOR_OUTPUTS).stdout.splitlines() if ln],
    }


# --- Development references (no test access) -------------------------------------------------------

def development_references(protocol, templates, dev, folds, dictionary):
    p3 = pd.read_csv(ROOT / "outputs" / "predictions" / "phase3_oof_predictions.csv")
    p4 = pd.read_csv(ROOT / "outputs" / "predictions" / "phase4_oof_predictions.csv")
    rows, new_oof = [], {}
    for mid, spec in protocol["models"].items():
        oof, _ = cross_validate_pipeline(templates[mid], FE.config_for(spec["configuration"], dictionary),
                                         spec["model"], dev, folds)
        ref = spec["development_reference"]
        if ref["source"] == "phase4":
            persisted = p4[p4["experiment_id"] == ref["experiment_id"]]
        elif ref["source"] == "phase3":
            persisted = p3[(p3["configuration"] == ref["configuration"]) & (p3["model"] == ref["model"])]
        else:
            persisted = None
            new_oof[mid] = oof
        if persisted is not None:
            a = oof.set_index(ROW_ID)["score"]
            if len(persisted) != len(a):
                raise AssertionError(f"{mid}: persisted OOF has {len(persisted)} rows")
            max_diff = float((a - persisted.set_index(ROW_ID)["score"].loc[a.index]).abs().max())
            if max_diff > 1e-9:
                raise AssertionError(f"{mid}: protocol pipeline does not reproduce development OOF ({max_diff})")
        else:
            max_diff = float("nan")
        per_fold = oof.groupby("fold").apply(
            lambda g: pd.Series({"ap": average_precision_score(g["y_true"], g["score"]),
                                 "auc": roc_auc_score(g["y_true"], g["score"])}), include_groups=False)
        row = {"model": mid, "reproduction_max_abs_diff": max_diff,
               "dev_fold_mean_ap": per_fold["ap"].mean(), "dev_fold_sd_ap": per_fold["ap"].std(ddof=1),
               "dev_fold_mean_roc_auc": per_fold["auc"].mean(),
               "dev_pooled_ap": average_precision_score(oof["y_true"], oof["score"]),
               "dev_pooled_roc_auc": roc_auc_score(oof["y_true"], oof["score"])}
        for cap in (0.10, 0.20):
            m, _ = FE.policy_metrics(oof[ROW_ID], oof["y_true"], oof["score"], cap)
            tag = int(cap * 100)
            row.update({f"dev_pooled_precision_at_{tag}": m["precision_at_k"],
                        f"dev_pooled_recall_at_{tag}": m["recall_at_k"], f"dev_pooled_lift_at_{tag}": m["lift"],
                        f"dev_pooled_tie_averaged_precision_at_{tag}": m["tie_averaged_precision"]})
        rows.append(row)
        print(f"  {mid}: development reference done (reproduction diff {max_diff:.1e})")
    return pd.DataFrame(rows), new_oof


# --- Evaluation ------------------------------------------------------------------------------------

def evaluate(protocol, templates, development, heldout, dictionary, dev_ref, rehearsal: bool):
    tables, fitted = {}, {}
    fit_rows = []
    for mid, spec in protocol["models"].items():
        pipe, rec = FE.fit_final(templates[mid], development)
        if rec["fit_rows"] != len(development) or (rec["scaler_n_samples_seen"] not in (None, len(development))):
            raise AssertionError(f"{mid}: preprocessing not fitted on exactly the development rows")
        if not (rec["imputer_medians_match_fold"] and rec["onehot_categories_match_fold"]):
            raise AssertionError(f"{mid}: fitted preprocessing does not match development statistics")
        fitted[mid] = pipe
        params = {k: v for k, v in pipe.named_steps["model"].get_params().items() if not callable(v)}
        fit_rows.append({"model": mid, "role": spec["role"], "configuration": spec["configuration"],
                         "estimator": type(pipe.named_steps["model"]).__name__,
                         "n_raw_features": len(FE.config_for(spec["configuration"], dictionary).raw_features),
                         **rec, "estimator_params": json.dumps(params, default=str, sort_keys=True)})
    tables["final_fit_records"] = pd.DataFrame(fit_rows)

    # ---- Held-out scoring (models are frozen from here on) ----
    y = heldout[TARGET].to_numpy().astype(int)
    ids = heldout[ROW_ID].to_numpy()
    scores = {mid: positive_class_scores(pipe, heldout) for mid, pipe in fitted.items()}
    pred_parts, default_rows, policy_rows, selections, point = [], [], [], {}, {}
    for mid, s in scores.items():
        d = FE.default_threshold_metrics(y, s)
        default_rows.append({"model": mid, "label": LABELS[mid], "role": protocol["models"][mid]["role"], **d})
        point[mid] = {"average_precision": d["average_precision"], "roc_auc": d["roc_auc"]}
        sel = {}
        for cap in (0.20, 0.10):
            m, chosen = FE.policy_metrics(ids, y, s, cap)
            tag = int(cap * 100)
            sel[tag] = chosen
            policy_rows.append({"model": mid, "label": LABELS[mid], "policy": f"top_{tag}", **m})
            point[mid].update({f"precision_at_{tag}": m["precision_at_k"], f"recall_at_{tag}": m["recall_at_k"],
                               f"lift_at_{tag}": m["lift"]})
        selections[mid] = sel
        pred_parts.append(pd.DataFrame({"model": mid, ROW_ID: ids, "y_true": y, "score": s, "rank": FE.ranks(ids, s),
                                        "selected_top20": sel[20].astype(int), "selected_top10": sel[10].astype(int),
                                        "flag_default_threshold": (s > 0.5).astype(int)}))
    tables["test_predictions"] = pd.concat(pred_parts, ignore_index=True)
    tables["test_metrics_default_threshold"] = pd.DataFrame(default_rows)
    tables["test_policy_metrics"] = pd.DataFrame(policy_rows)

    # ---- Bootstrap (frozen models; ranking and K recomputed per resample) ----
    bs = protocol["uncertainty"]["bootstrap"]
    start = time.perf_counter()
    boot = FE.bootstrap(y, scores, ids, bs["resamples"], bs["seed"])
    point_df = pd.DataFrame(point).T
    tables["bootstrap_intervals"] = FE.bootstrap_intervals(boot, point_df, BOOT_METRICS)
    tables["bootstrap_paired_differences"] = FE.paired_differences(
        boot, point_df, bs["paired_differences"], ["average_precision", "roc_auc", "precision_at_20"])
    print(f"  bootstrap {bs['resamples']} resamples in {time.perf_counter() - start:.0f} s")

    # ---- Subgroups (global top-20% selection; collected for Phase 8) ----
    groups = FE.subgroup_frame(heldout)
    tables["subgroup_metrics_top20"] = pd.concat(
        [FE.subgroup_metrics(groups, y, selections[mid][20], mid) for mid in protocol["subgroups"]["models"]],
        ignore_index=True)

    # ---- Clustering: development-fitted preprocessing + K-Means, applied to held-out rows ----
    names = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())["phase6"]["cluster_names"]
    pre, Zd = CL.fit_matrix(CL.clustering_matrix(development))
    km = CL.fit_kmeans(Zd, 4, 42)
    mapping = FE.size_relabel_map(km.labels_)
    dev_labels = np.array([mapping[c] for c in km.labels_])
    if not rehearsal:
        saved = pd.read_csv(ROOT / "outputs" / "metrics" / "phase6" / "cluster_assignments_dev.csv")
        if not (saved[ROW_ID].tolist() == development[ROW_ID].tolist() and (saved["cluster"].to_numpy() == dev_labels).all()):
            raise AssertionError("Refitted clustering does not reproduce the Phase 6 development assignments")
    Zt = pre.transform(CL.clustering_matrix(heldout)).to_numpy()
    test_labels = np.array([mapping[c] for c in km.predict(Zt)])
    tables["test_cluster_assignments"] = pd.DataFrame({ROW_ID: ids, "cluster": test_labels})
    selection = {"selected_k": 4}
    prof_dev = CL.profile_clusters(CL.descriptive_frame(development), dev_labels, selection).assign(partition="development")
    prof_test = CL.profile_clusters(CL.descriptive_frame(heldout), test_labels, selection).assign(partition="test")
    profiles = pd.concat([prof_dev, prof_test], ignore_index=True)
    profiles["name"] = profiles["cluster"].map(lambda c: names.get(int(c), "") if c != "All" else "All")
    tables["cluster_profiles_dev_vs_test"] = profiles
    comp = prof_dev.set_index("cluster")[["n", "share_of_development", "debtors", "debtor_rate", "debtor_rate_ci_low",
                                          "debtor_rate_ci_high"]].add_prefix("dev_").join(
        prof_test.set_index("cluster")[["n", "share_of_development", "debtors", "debtor_rate", "debtor_rate_ci_low",
                                        "debtor_rate_ci_high"]].add_prefix("test_")).reset_index()
    comp = comp.rename(columns={"dev_share_of_development": "dev_share", "test_share_of_development": "test_share"})
    comp.insert(1, "name", comp["cluster"].map(lambda c: names.get(int(c), "") if c != "All" else "All"))
    sel_rows = []
    for mid in protocol["case_studies"]["models"]:
        for c in range(4):
            m = test_labels == c
            sel_rows.append({"model": mid, "cluster": c, "n": int(m.sum()),
                             "n_selected_top20": int(selections[mid][20][m].sum()),
                             "selection_rate_top20": float(selections[mid][20][m].mean())})
    tables["cluster_validation"] = comp
    tables["cluster_top20_selection"] = pd.DataFrame(sel_rows)
    cluster_summary = {"test_silhouette_dev_fitted_space": float(silhouette_score(Zt, test_labels)),
                       "dev_silhouette": float(silhouette_score(Zd, dev_labels)),
                       "test_cluster_sizes": {int(k): int(v) for k, v in pd.Series(test_labels).value_counts().sort_index().items()}}

    # ---- Case studies (primary Logistic Regression models) ----
    withheld = set(load_data_dictionary().query("sensitivity != 'none'")["feature"])
    ineligible = FE.case_eligibility(heldout).to_numpy()
    cf = CL.clustering_frame(heldout)
    summaries, contribs, excluded = [], [], []
    for mid in protocol["case_studies"]["models"]:
        frame = pd.DataFrame({ROW_ID: ids, "y_true": y, "score": scores[mid], "selected": selections[mid][20],
                              "ineligible": ineligible})
        chosen, excl = FE.select_cases(frame)
        excluded.append(excl.assign(model=mid))
        for cat, row in chosen.items():
            case_id = f"{mid.split('_')[0]}-{cat}"
            n_cat = int(((frame["selected"] == (cat != "FN")) & (frame["y_true"] == (1 if cat != "FP" else 0))).sum())
            if row is None:
                summaries.append({"case_id": case_id, "model": mid, "category": cat, "category_size": n_cat,
                                  "note": "no eligible observation in this category"})
                continue
            pos = int(np.flatnonzero(ids == row[ROW_ID])[0])
            r = heldout.iloc[[pos]]
            parts = FE.case_decomposition(fitted[mid], r, withheld)
            contribs.append(parts.assign(case_id=case_id, model=mid))
            summaries.append({
                "case_id": case_id, "model": mid, "category": cat, "category_size": n_cat,
                "eligible_in_category": n_cat - int((excl["category"] == cat).sum()),
                ROW_ID: int(row[ROW_ID]), "y_true": int(row["y_true"]), "score": float(row["score"]),
                "rank": int(FE.ranks(ids, scores[mid])[pos]), "selected_top20": bool(row["selected"]),
                "decision_score": float(parts["contribution"].sum()), "cluster": int(test_labels[pos]),
                "cluster_name": names[int(test_labels[pos])], "Course": int(r["Course"].iloc[0]),
                "Admission grade": float(r["Admission grade"].iloc[0]),
                "Previous qualification (grade)": float(r["Previous qualification (grade)"].iloc[0]),
                **{f"{f} {s}": float(r[f"Curricular units {s} sem ({f})"].iloc[0])
                   for s in ("1st", "2nd") for f in ("enrolled", "approved", "grade")},
                "completion_rate_1st_sem": float(cf["completion_rate_1st_sem"].iloc[pos]),
                "completion_rate_2nd_sem": float(cf["completion_rate_2nd_sem"].iloc[pos]),
                "note": "semester attributes describe the student; the C model does not use them" if mid == "C_LR" else ""})
    tables["case_summaries"] = pd.DataFrame(summaries)
    tables["case_contributions"] = pd.concat(contribs, ignore_index=True)
    tables["case_error_analysis_log"] = pd.concat(excluded, ignore_index=True)

    # ---- Development vs test ----
    pol = tables["test_policy_metrics"].pivot(index="model", columns="policy")
    dvt = dev_ref.set_index("model").copy()
    dvt["test_ap"] = point_df["average_precision"]
    dvt["test_roc_auc"] = point_df["roc_auc"]
    for tag in (10, 20):
        dvt[f"test_precision_at_{tag}"] = pol[("precision_at_k", f"top_{tag}")]
        dvt[f"test_recall_at_{tag}"] = pol[("recall_at_k", f"top_{tag}")]
        dvt[f"test_lift_at_{tag}"] = pol[("lift", f"top_{tag}")]
    dvt["test_minus_dev_fold_mean_ap"] = dvt["test_ap"] - dvt["dev_fold_mean_ap"]
    tables["development_vs_test"] = dvt.reset_index()
    return tables, fitted, (pre, km, mapping), cluster_summary, scores


# --- Figures ---------------------------------------------------------------------------------------

def figures(tables, scores, y, protocol, fig_dir: Path = FIG):
    fig_dir.mkdir(parents=True, exist_ok=True)
    prevalence = y.mean()
    order = list(protocol["models"])
    for kind, fname in (("pr", "fig01_precision_recall_curves.png"), ("roc", "fig02_roc_curves.png")):
        fig, ax = plt.subplots(figsize=(7.5, 6))
        for mid in order:
            if mid == "Dummy":
                continue
            s = scores[mid]
            ls = "--" if mid in ("A_LR", "CS_LR") else "-"
            if kind == "pr":
                p, r, _ = precision_recall_curve(y, s)
                ap = tables["test_metrics_default_threshold"].set_index("model").loc[mid, "average_precision"]
                ax.step(r, p, where="post", color=COLORS[mid], ls=ls, label=f"{LABELS[mid]}  AP {ap:.3f}")
            else:
                fpr, tpr, _ = roc_curve(y, s)
                auc = tables["test_metrics_default_threshold"].set_index("model").loc[mid, "roc_auc"]
                ax.plot(fpr, tpr, color=COLORS[mid], ls=ls, label=f"{LABELS[mid]}  AUC {auc:.3f}")
        if kind == "pr":
            ax.axhline(prevalence, color="k", lw=0.8, ls=":", label=f"constant score (prevalence {prevalence:.3f})")
            ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
        else:
            ax.plot([0, 1], [0, 1], "k:", lw=0.8, label="random")
            ax.set(xlabel="False positive rate", ylabel="True positive rate")
        ax.set_title(f"Held-out evaluation ({len(y)} students, {int(y.sum())} debtors)")
        ax.legend(fontsize=7.5, loc="upper right" if kind == "pr" else "lower right")
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=150)
        plt.close(fig)

    pol = tables["test_policy_metrics"]
    show = [m for m in order if m != "Dummy"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.8))
    for ax, mid in zip(axes.ravel(), show):
        r = pol[(pol.model == mid) & (pol.policy == "top_20")].iloc[0]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", fontsize=12, color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["not selected", "selected"])
        ax.set_yticks([0, 1], ["non-debtor", "debtor"])
        ax.set_title(LABELS[mid], fontsize=8.5)
    fig.suptitle(f"Top-20% policy confusion matrices ({int(r.k)} of {len(y)} selected)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_top20_confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.12
    for ai, (metric, lo, hi, title) in enumerate((("precision_at_k", "precision_wilson_low", "precision_wilson_high", "Precision@K"),
                                                   ("recall_at_k", "recall_wilson_low", "recall_wilson_high", "Recall@K"))):
        ax = axes[ai]
        for i, mid in enumerate(order):
            sub = pol[pol.model == mid].set_index("policy").loc[["top_10", "top_20"]]
            x = np.arange(2) + (i - 3) * width
            ax.bar(x, sub[metric], width, color=COLORS[mid], label=LABELS[mid])
            ax.errorbar(x, sub[metric], yerr=[sub[metric] - sub[lo], sub[hi] - sub[metric]], fmt="none", ecolor="k", lw=0.8)
        if metric == "precision_at_k":
            ax.axhline(prevalence, color="k", ls=":", lw=0.8, label="random selection")
        else:
            ax.plot([-0.45, 0.45], [0.1, 0.1], "k:", lw=0.8)
            ax.plot([0.55, 1.45], [0.2, 0.2], "k:", lw=0.8)
        ax.set_xticks([0, 1], [f"top {c}% ({int(sub.loc[f'top_{c}', 'k'])})" for c in (10, 20)])
        ax.set_title(f"{title} on the held-out set (Wilson 95% CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(fig_dir / "fig04_outreach_capacity.png", dpi=150)
    plt.close(fig)

    dvt = tables["development_vs_test"].set_index("model")
    ci = tables["bootstrap_intervals"].set_index(["model", "metric"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (dev_col, test_metric, title) in zip(axes, (
            ("dev_fold_mean_ap", "average_precision", "AP: dev fold mean vs test"),
            ("dev_pooled_precision_at_20", "precision_at_20", "Precision@20%: dev pooled OOF vs test"),
            ("dev_pooled_recall_at_20", "recall_at_20", "Recall@20%: dev pooled OOF vs test"))):
        for i, mid in enumerate(order):
            t = ci.loc[(mid, test_metric)]
            ax.plot([i - 0.15], [dvt.loc[mid, dev_col]], "o", color=COLORS[mid], mfc="white")
            ax.errorbar([i + 0.15], [t.estimate], yerr=[[t.estimate - t.ci_low], [t.ci_high - t.estimate]], fmt="s",
                        color=COLORS[mid], capsize=3)
        ax.set_xticks(range(len(order)), [m.replace("_", " ") for m in order], fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].plot([], [], "o", color="k", mfc="white", label="development (CV)")
    axes[0].plot([], [], "s", color="k", label="held-out test (bootstrap 95% CI)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_development_vs_test.png", dpi=150)
    plt.close(fig)

    comp = tables["cluster_validation"]
    comp = comp[comp.cluster != "All"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(comp))
    for off, part, color in ((-0.18, "dev", "#8c7fbf"), (0.18, "test", "#e3a33b")):
        rate = comp[f"{part}_debtor_rate"]
        ax.bar(x + off, rate, 0.36, color=color, label=f"{'development' if part == 'dev' else 'held-out test'}")
        ax.errorbar(x + off, rate, yerr=[rate - comp[f"{part}_debtor_rate_ci_low"], comp[f"{part}_debtor_rate_ci_high"] - rate],
                    fmt="none", ecolor="k", capsize=3)
        for xi, (d, n) in zip(x + off, zip(comp[f"{part}_debtors"], comp[f"{part}_n"])):
            ax.text(xi, 0.005, f"{int(d)}/{int(n)}", ha="center", fontsize=7, rotation=90, color="white")
    ax.set_xticks(x, [textwrap.fill(f"{c}: {n}", 26) for c, n in zip(comp.cluster, comp.name)], fontsize=8)
    ax.set_ylabel("Observed debtor rate (Wilson 95% CI)")
    ax.set_title("Debtor rate by frozen development cluster: development vs held-out")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_cluster_debtor_rates_dev_vs_test.png", dpi=150)
    plt.close(fig)

    cs = tables["case_summaries"].dropna(subset=["score"])
    cc = tables["case_contributions"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (_, case) in zip(axes.ravel(), cs.iterrows()):
        parts = cc[(cc.case_id == case.case_id) & (cc.source != "(intercept)")].copy()
        parts = parts.reindex(parts["contribution"].abs().sort_values(ascending=False).index).head(8)[::-1]
        ax.barh(parts["source"].str.slice(0, 38), parts["contribution"],
                color=np.where(parts["contribution"] > 0, "#d62728", "#1f77b4"))
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(f"{case.case_id}: score {case.score:.3f}, rank {case['rank']}, debtor={case.y_true}", fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes.ravel()[len(cs):]:
        ax.axis("off")
    fig.suptitle("Held-out case studies: largest log-odds contributions (red raises, blue lowers the risk score)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig07_case_contributions.png", dpi=150)
    plt.close(fig)


# --- Main ------------------------------------------------------------------------------------------

def compare_tables(tables, out_dir) -> dict:
    report = {}
    for name, df in tables.items():
        saved = pd.read_csv(out_dir / f"{name}.csv")
        fresh = pd.read_csv(io.StringIO(df.to_csv(index=False)))
        ok = list(saved.columns) == list(fresh.columns) and len(saved) == len(fresh)
        if ok:
            for c in saved.columns:
                if pd.api.types.is_numeric_dtype(saved[c]) and pd.api.types.is_numeric_dtype(fresh[c]):
                    ok &= bool(np.allclose(saved[c], fresh[c], atol=1e-9, equal_nan=True))
                else:
                    ok &= saved[c].astype(str).equals(fresh[c].astype(str))
        report[name] = bool(ok)
    return report


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    start = time.perf_counter()
    protocol = FE.load_protocol()
    state = git_state()

    if not args.rehearsal and not args.verify:
        if MANIFEST.exists():
            sys.exit("Final evaluation already performed (evaluation_manifest.json exists). Use --verify; "
                     "a second evaluation would be a new model-selection iteration.")
        if state["frozen_untracked"] or state["frozen_modified"]:
            sys.exit(f"Protocol/code not frozen in git: untracked {state['frozen_untracked']}, modified {state['frozen_modified']}")
    if args.verify and not MANIFEST.exists():
        sys.exit("Nothing to verify: the final evaluation has not been run.")
    if state["prior_outputs_changed"]:
        sys.exit(f"Earlier phase outputs differ from git: {state['prior_outputs_changed']}")

    df = load_dataset()
    split = load_split()
    checks = FE.verify_inputs(protocol, split)
    dictionary = load_data_dictionary()
    dev = get_partition(df, split, "train")
    folds = train_fold_ids(split)
    templates = {mid: FE.build_model(spec, dictionary) for mid, spec in protocol["models"].items()}
    mismatches = {mid: FE.spec_mismatches(templates[mid], spec) for mid, spec in protocol["models"].items()}
    if any(mismatches.values()):
        raise AssertionError(f"Built models differ from the protocol: {mismatches}")
    print("Inputs and model specifications match the protocol. Development references ...")
    dev_ref, new_oof = development_references(protocol, templates, dev, folds, dictionary)

    if args.rehearsal:
        fold = dev[ROW_ID].map(folds).to_numpy()
        development, heldout = dev[fold != 0].reset_index(drop=True), dev[fold == 0].reset_index(drop=True)
        out_dir = REHEARSAL
    else:
        development = dev
        test_opened_utc = datetime.now(timezone.utc).isoformat()
        heldout = get_partition(df, split, "test", confirm_test_access=True)
        out_dir = OUT
    print(f"Fitting on {len(development)} rows; evaluating {len(heldout)} held-out rows "
          f"({'REHEARSAL: development fold 0' if args.rehearsal else 'TEST PARTITION'}) ...")
    tables, fitted, cluster_objs, cluster_summary, scores = evaluate(
        protocol, templates, development, heldout, dictionary, dev_ref, args.rehearsal)
    tables["development_references"] = dev_ref

    if args.verify:
        report = compare_tables(tables, OUT)
        (OUT / "verification_rerun.json").write_text(json.dumps(
            {"verified_utc": datetime.now(timezone.utc).isoformat(), "git_head": state["head"],
             "tables_identical": report, "all_identical": all(report.values())}, indent=1))
        print("Verification:", "all tables identical" if all(report.values()) else report)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    for mid, oof in new_oof.items():
        oof.to_csv(out_dir / f"{mid.lower()}_development_oof.csv", index=False)
    (out_dir / "cluster_summary.json").write_text(json.dumps(cluster_summary, indent=1))
    if args.rehearsal:
        figures(tables, scores, heldout[TARGET].to_numpy(), protocol, out_dir / "figures")
        print(f"Rehearsal written to {out_dir} in {time.perf_counter() - start:.0f} s")
        return

    MODELS.mkdir(parents=True, exist_ok=True)
    artefacts = {}
    for mid, pipe in fitted.items():
        path = MODELS / f"{mid}.joblib"
        joblib.dump(pipe, path)
        artefacts[mid] = FE.file_sha256(path)
    pre, km, mapping = cluster_objs
    joblib.dump({"preprocessor": pre, "kmeans": km, "label_map": mapping}, MODELS / "clustering_k4.joblib")
    artefacts["clustering_k4"] = FE.file_sha256(MODELS / "clustering_k4.joblib")
    figures(tables, scores, heldout[TARGET].to_numpy(), protocol)
    manifest = {
        "protocol_file_sha256": FE.file_sha256(FE.PROTOCOL_FILE), "protocol_commit": state["head"],
        "test_opened_utc": test_opened_utc, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "input_checks": checks, "model_spec_mismatches": mismatches,
        "development_rows": len(development), "test_rows": len(heldout), "test_positives": int(heldout[TARGET].sum()),
        "model_artefacts_sha256": artefacts, "outputs": sorted(f"{n}.csv" for n in tables),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
        "runtime_seconds": round(time.perf_counter() - start, 1),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"Final evaluation written to {OUT} in {manifest['runtime_seconds']} s (protocol commit {state['head'][:7]})")


if __name__ == "__main__":
    main()
