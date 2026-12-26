"""Phase 5: explainability of the selected Phase 4 models (development partition only).

Usage:  .venv/bin/python scripts/run_phase5_explainability.py

Refits the five fold models of each explained experiment with its exact selected hyperparameters
(verified to reproduce the Phase 4 OOF scores), then computes Logistic Regression coefficients and
contrasts, grouped permutation importance on the validation folds, redundancy diagnostics,
sensitive-attribute dependence and log-odds decompositions of representative development cases.
No hyperparameter search; the 885 test rows stay sealed. Design: configs/experiment.yaml -> phase5.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import evaluation as E  # noqa: E402
from src import explainability as X  # noqa: E402
from src import features as F  # noqa: E402
from src.associations import correlation_ratio, cramers_v  # noqa: E402
from src.data_dictionary import load_data_dictionary  # noqa: E402
from src.data_loader import PROJECT_ROOT, RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset, sha256_of  # noqa: E402
from src.splits import get_partition, load_split, train_fold_ids, verify_split  # noqa: E402

METRICS = PROJECT_ROOT / "outputs" / "metrics" / "phase5"
FIGURES = PROJECT_ROOT / "outputs" / "figures" / "phase5"
PHASE4_PRED = PROJECT_ROOT / "outputs" / "predictions" / "phase4_oof_predictions.csv"
PROTECTED = ["outputs/metrics/phase3", "outputs/figures/phase3", "outputs/predictions/phase3_oof_predictions.csv",
             "outputs/metrics/phase4", "outputs/figures/phase4", "outputs/predictions/phase4_oof_predictions.csv"]
CFG = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment.yaml").read_text())["phase5"]
N_REPEATS, SEED = CFG["permutation_importance"]["n_repeats"], CFG["permutation_importance"]["seed"]
MODEL_LABEL = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
               "gradient_boosting": "Gradient Boosting"}

sns.set_theme(style="whitegrid", context="notebook")


def to_json(obj, name):
    (METRICS / name).write_text(json.dumps(obj, indent=2, default=str))


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=PROJECT_ROOT).stdout.strip()


def short(name: str) -> str:
    """Readable labels: 'Curricular units 2nd sem (approved)' -> '2nd sem approved'."""
    if name.startswith("Curricular units "):
        sem, field = name[len("Curricular units "):].split(" sem (")
        return f"{sem} sem {field.rstrip(')')}"
    return {"academic_record_missing": "academic record missing (indicator)",
            "completion_rate_1st_sem": "completion rate 1st sem", "completion_rate_2nd_sem": "completion rate 2nd sem",
            "completion_rate_change": "completion rate change", "grade_change": "grade change",
            "grade_defined_1st_sem": "grade defined 1st sem (flag)",
            "grade_defined_2nd_sem": "grade defined 2nd sem (flag)"}.get(name, name)


# --- Models ----------------------------------------------------------------------------------------

def explained_models() -> list[dict]:
    """The four explained experiments, with parameters cross-checked against the Phase 4 tuning record."""
    tuning = pd.read_csv(PROJECT_ROOT / "outputs" / "metrics" / "phase4" / "tuning_summary.csv").set_index("experiment_id")
    out = []
    for role, block in (("primary", CFG["primary_models"]), ("comparison", CFG["comparison_models"])):
        for cfg_name, spec in block.items():
            params = json.loads(tuning.loc[spec["experiment_id"], "selected_params"])
            declared = {f"model__{k}": v for k, v in spec["params"].items()}
            assert params == declared, (spec["experiment_id"], params, declared)
            out.append({"role": role, "configuration": cfg_name, "model": spec["model"],
                        "experiment_id": spec["experiment_id"], "params": params,
                        "label": f"{cfg_name} {MODEL_LABEL[spec['model']]} ({role})"})
    return out


def verify(df, split, dev) -> dict:
    try:
        get_partition(df, split, "test")
        sealed = False
    except PermissionError:
        sealed = True
    result = {
        "raw_checksum": sha256_of(RAW_DIR / RAW_FILENAME), "split_integrity": verify_split(split, df),
        "test_partition_sealed": sealed, "test_rows_sealed": len(split["test_row_ids"]),
        "development_rows": int(len(dev)), "development_positives": int(dev[TARGET].sum()),
        "phase3_phase4_outputs_unchanged_vs_git": git("status", "--porcelain", "--", *PROTECTED) == "",
        "git_commit_at_run": git("rev-parse", "--short", "HEAD"),
    }
    assert sealed and result["phase3_phase4_outputs_unchanged_vs_git"], result
    return result


# --- Analyses --------------------------------------------------------------------------------------

def permutation_tables(models, fitted, configs):
    raw_rows, mi_rows, summaries, mi_summaries, agreement = [], [], [], [], {}
    for m in models:
        eid, cfg = m["experiment_id"], configs[m["configuration"]]
        start = time.perf_counter()
        extra = {X.BOTH_SEMESTERS: F.ACADEMIC_COLUMNS} if cfg.academic else None
        raw = X.fold_permutation_importance(fitted[eid], cfg, N_REPEATS, SEED, "raw", extra).assign(experiment_id=eid)
        mi = X.fold_permutation_importance(fitted[eid], cfg, N_REPEATS, SEED, "model_input").assign(experiment_id=eid)
        m["permutation_seconds"] = round(time.perf_counter() - start, 1)
        ranked = raw[raw["group"] != X.BOTH_SEMESTERS]
        summary = X.summarise_importance(ranked)
        if extra:
            both = X.summarise_importance(raw[raw["group"] == X.BOTH_SEMESTERS]).assign(rank=np.nan, folds_in_top=np.nan,
                                                                                         best_fold_rank=np.nan, worst_fold_rank=np.nan)
            summary = pd.concat([summary, both], ignore_index=True)
        summaries.append(summary.assign(experiment_id=eid, configuration=m["configuration"], model=m["model"]))
        mi_summaries.append(X.summarise_importance(mi).assign(experiment_id=eid, configuration=m["configuration"],
                                                              model=m["model"]))
        agreement[eid] = {"raw_level": X.fold_rank_agreement(ranked), "model_input_level": X.fold_rank_agreement(mi)}
        raw_rows.append(raw)
        mi_rows.append(mi)
        print(f"  permutation {eid}: {m['permutation_seconds']} s")
    return (pd.concat(raw_rows, ignore_index=True), pd.concat(mi_rows, ignore_index=True),
            pd.concat(summaries, ignore_index=True), pd.concat(mi_summaries, ignore_index=True), agreement)


def model_family_comparison(summary, models):
    out = {}
    for cfg in ("B", "C"):
        lr = next(m for m in models if m["configuration"] == cfg and m["role"] == "primary")["experiment_id"]
        tree = next(m for m in models if m["configuration"] == cfg and m["role"] == "comparison")["experiment_id"]
        a = summary[(summary.experiment_id == lr) & summary["rank"].notna()].set_index("group")["ap_drop_mean"]
        b = summary[(summary.experiment_id == tree) & summary["rank"].notna()].set_index("group")["ap_drop_mean"]
        b = b.reindex(a.index)
        top = lambda s, k: set(s.sort_values(ascending=False).head(k).index)  # noqa: E731
        out[cfg] = {"logistic_regression": lr, "tree_model": tree, "n_groups": int(len(a)),
                    "spearman_rank_correlation": float(spearmanr(a, b).statistic),
                    "top5_overlap": sorted(top(a, 5) & top(b, 5)), "top5_lr_only": sorted(top(a, 5) - top(b, 5)),
                    "top5_tree_only": sorted(top(b, 5) - top(a, 5))}
    return out


def redundancy_tables(dev, configs, mi_summary, summary):
    """Correlated-feature diagnostics on development rows (descriptive; no model fitting)."""
    built = configs["B"].builder().fit(dev).transform(dev).assign(Course=dev["Course"].to_numpy())
    rows = []
    # Course 171 and the academic-record-missing indicator.
    is171 = dev["Course"] == 171
    miss = built[F.RECORD_MISSING] == 1
    course_vs_missing = {
        "course_171_students": int(is171.sum()), "course_171_with_missing_record": int((is171 & miss).sum()),
        "missing_records_outside_course_171": int((~is171 & miss).sum()),
        "cramers_v_course_vs_indicator": cramers_v(dev["Course"], built[F.RECORD_MISSING])["effect"],
        "debtor_rate_course171_missing": float(dev.loc[is171 & miss, TARGET].mean()),
        "debtor_rate_course171_present": float(dev.loc[is171 & ~miss, TARGET].mean()),
    }
    pairs = [
        (F.cu("1st", "approved"), F.cu("2nd", "approved")), (F.cu("1st", "enrolled"), F.cu("2nd", "enrolled")),
        (F.cu("1st", "grade"), F.cu("2nd", "grade")), (F.cu("1st", "approved"), F.cu("1st", "grade")),
        (F.cu("2nd", "approved"), F.cu("2nd", "grade")), (F.cu("1st", "enrolled"), F.cu("1st", "approved")),
        (F.cu("1st", "evaluations"), F.cu("1st", "approved")),
        (F.cu("1st", "approved"), "completion_rate_1st_sem"), (F.cu("2nd", "approved"), "completion_rate_2nd_sem"),
        ("completion_rate_1st_sem", "completion_rate_2nd_sem"), (F.cu("1st", "credited"), F.cu("2nd", "credited")),
        (F.cu("1st", "credited"), F.cu("1st", "approved")), (F.cu("2nd", "credited"), F.cu("2nd", "approved")),
        (F.cu("1st", "credited"), "Age at enrollment"),
    ]
    for a, b in pairs:
        both = built[[a, b]].dropna()
        rows.append({"feature_a": a, "feature_b": b, "measure": "spearman (records present, defined values)",
                     "n": int(len(both)), "association": float(spearmanr(both[a], both[b]).statistic)})
    for cat, num in (("Application mode", "Age at enrollment"), ("Marital Status", "Age at enrollment"),
                     ("Course", "Age at enrollment"), ("Previous qualification", "Age at enrollment")):
        rows.append({"feature_a": cat, "feature_b": num, "measure": "correlation ratio (eta)", "n": int(len(dev)),
                     "association": correlation_ratio(dev[cat], dev[num])})
    rows.append({"feature_a": "Application mode", "feature_b": "Age >= 23 (binary)", "measure": "cramers_v",
                 "n": int(len(dev)), "association": cramers_v(dev["Application mode"], dev["Age at enrollment"] >= 23)["effect"]})
    credited = built[F.cu("1st", "credited")] > 0
    rows.append({"feature_a": "1st sem credited > 0", "feature_b": "debtor rate (credited > 0 vs = 0)",
                 "measure": "difference in debtor rate", "n": int(credited.sum()),
                 "association": float(dev.loc[credited, TARGET].mean() - dev.loc[~credited & ~miss, TARGET].mean())})
    age_by_mode = (dev.groupby("Application mode")
                   .agg(n=("Age at enrollment", "size"), median_age=("Age at enrollment", "median"),
                        debtor_rate=(TARGET, "mean")).query("n >= 30").reset_index())
    # Importance split: semester block (raw, joint) vs sum of its individual model-input columns.
    split_rows = []
    sem_cols = {s: [*X.SEMESTER_BLOCKS[f"{s} semester record (6 fields)"], F.COMPLETION_RATE[s], F.GRADE_DEFINED[s]]
                for s in F.SEMESTERS}
    for eid in summary.loc[summary.configuration == "B", "experiment_id"].unique():
        raw = summary[summary.experiment_id == eid].set_index("group")["ap_drop_mean"]
        mi = mi_summary[mi_summary.experiment_id == eid].set_index("group")["ap_drop_mean"]
        for s in F.SEMESTERS:
            block = f"{s} semester record (6 fields)"
            parts = mi.reindex(sem_cols[s]).dropna()
            split_rows.append({"experiment_id": eid, "semester": s, "raw_block_ap_drop": raw[block],
                               "sum_individual_model_input_drops": parts.sum(),
                               "largest_individual_column": parts.idxmax(), "largest_individual_drop": parts.max(),
                               "both_semesters_block_drop": raw.get(X.BOTH_SEMESTERS, np.nan)})
    return course_vs_missing, pd.DataFrame(rows), age_by_mode, pd.DataFrame(split_rows)


SENSITIVE = F.SENSITIVE_DEMOGRAPHICS


def sensitive_tables(summary, coef_summaries, oof, dev, models):
    rows = []
    for m in models:
        s = summary[summary.experiment_id == m["experiment_id"]].set_index("group")
        n_ranked = int(s["rank"].notna().sum())
        for f in SENSITIVE:
            if f not in s.index:
                continue
            rows.append({"experiment_id": m["experiment_id"], "feature": f, "ap_drop_mean": s.loc[f, "ap_drop_mean"],
                         "ap_drop_fold_sd": s.loc[f, "ap_drop_fold_sd"], "folds_negative": s.loc[f, "folds_negative"],
                         "rank": s.loc[f, "rank"], "of_groups": n_ranked})
    dependence = pd.DataFrame(rows)
    coef_rows = []
    for cfg, cs in coef_summaries.items():
        sub = cs[cs["source"].isin(SENSITIVE)]
        coef_rows.append(sub.assign(configuration=cfg))
    coefs = pd.concat(coef_rows, ignore_index=True)
    # Descriptive top-20% selection by group (development OOF; Phase 8 will analyse properly).
    frame = dev[[ROW_ID, TARGET, *SENSITIVE]].copy()
    frame["Age band"] = pd.cut(frame["Age at enrollment"], [0, 19, 22, 29, 200], labels=["17-19", "20-22", "23-29", "30+"])
    frame["Marital Status (grouped)"] = np.where(frame["Marital Status"] == 1, "single (code 1)", "other codes")
    sel_rows = []
    for m in (m for m in models if m["role"] == "primary"):
        o = oof[oof.experiment_id == m["experiment_id"]]
        selected = set(E.top_k_selection(o[ROW_ID], o["score"], 0.20))
        f2 = frame.assign(selected=frame[ROW_ID].isin(selected))
        for attr in ("Gender", "Age band", "International", "Marital Status (grouped)", "Educational special needs"):
            for level, g in f2.groupby(attr, observed=True):
                sel_rows.append({"experiment_id": m["experiment_id"], "attribute": attr, "level": str(level),
                                 "n": int(len(g)), "debtors": int(g[TARGET].sum()), "debtor_rate": g[TARGET].mean(),
                                 "selection_rate": g["selected"].mean(),
                                 "precision_in_group": g.loc[g.selected, TARGET].mean() if g.selected.any() else np.nan,
                                 "recall_in_group": g.loc[g[TARGET] == 1, "selected"].mean() if g[TARGET].any() else np.nan})
    matrix = pd.read_csv(PROJECT_ROOT / "outputs" / "metrics" / "phase1" / "predictor_association_matrix_train.csv", index_col=0)
    proxy_rows = []
    excluded = {TARGET, "Target", F.TUITION, "Nacionality", F.ATTENDANCE, *F.MACRO}
    for f in SENSITIVE:
        col = matrix[f].drop([f, *[e for e in excluded if e in matrix.index]], errors="ignore").sort_values(ascending=False)
        for other, value in col.head(4).items():
            proxy_rows.append({"sensitive_feature": f, "associated_predictor": other, "association": float(value)})
    s2 = pd.read_csv(PROJECT_ROOT / "outputs" / "metrics" / "phase4" / "sensitivity_results.csv")
    s2 = s2[s2["configuration"].str.startswith("S2")][["configuration", "model", "average_precision_mean", "mean_diff",
                                                      "folds_positive"]]
    return dependence, coefs, pd.DataFrame(sel_rows), pd.DataFrame(proxy_rows), s2


def case_explanations(models, fitted, oof, dictionary):
    sensitivity = dict(zip(dictionary["feature"], dictionary["sensitivity"]))
    rows, cases = [], []
    for m in (m for m in models if m["role"] == "primary"):
        o = oof[oof.experiment_id == m["experiment_id"]].copy()
        k = E.top_k_size(len(o), 0.20)
        order = o.sort_values(["score", ROW_ID], ascending=[False, True]).reset_index(drop=True)
        order["rank"] = np.arange(1, len(order) + 1)
        order["selected"] = order["rank"] <= k
        assert set(order.loc[order.selected, ROW_ID]) == set(E.top_k_selection(o[ROW_ID], o["score"], 0.20))
        cutoff = float(order.loc[k - 1, "score"])
        kinds = {"selected debtor (true positive)": order.selected & (order.y_true == 1),
                 "debtor not selected (false negative)": ~order.selected & (order.y_true == 1),
                 "non-debtor selected (false positive)": order.selected & (order.y_true == 0)}
        for kind, mask in kinds.items():
            group = order[mask].sort_values(["score", ROW_ID]).reset_index(drop=True)
            case = group.iloc[len(group) // 2]  # median score within the category (deterministic)
            fm = fitted[m["experiment_id"]][int(case["fold"])]
            row = fm["val"][fm["val"][ROW_ID] == case[ROW_ID]]
            expl = X.explain_row(fm["pipe"], row)
            decision = float(fm["pipe"].decision_function(row)[0])
            score = 1 / (1 + np.exp(-decision))
            assert np.isclose(score, case["score"], atol=1e-12), (score, case["score"])
            built = fm["pipe"].named_steps["preprocess"].named_steps["academic"].transform(row).iloc[0]
            case_id = f"{m['configuration']}-{len(cases) % 3 + 1}"
            cases.append({"case_id": case_id, "experiment_id": m["experiment_id"], "case_type": kind,
                          ROW_ID: int(case[ROW_ID]), "fold": int(case["fold"]), "y_true": int(case["y_true"]),
                          "score": float(case["score"]), "rank": int(case["rank"]), "k": k, "cutoff_score": cutoff,
                          "category_size": int(len(group)), "decision_score": decision,
                          "intercept": float(expl.loc[0, "contribution"]),
                          "sum_of_contributions_plus_intercept": float(expl["contribution"].sum())})
            for _, r in expl.iterrows():
                src = r["source"]
                if src == "(intercept)":
                    value = ""
                elif sensitivity.get(src, "none") != "none":
                    value = "withheld (sensitive)"
                else:
                    v = built[src]
                    value = "missing" if pd.isna(v) else (f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v))
                rows.append({"case_id": case_id, "source": src, "contribution": float(r["contribution"]), "value": value})
    return pd.DataFrame(cases), pd.DataFrame(rows)


def phase1_consistency(summary, models):
    assoc = pd.read_csv(PROJECT_ROOT / "outputs" / "metrics" / "phase1" / "target_associations_train.csv")
    assoc = assoc[~assoc["feature"].isin([F.TUITION, "Target", *F.MACRO])].reset_index(drop=True)
    assoc["phase1_rank_abs_effect"] = assoc["abs_effect"].rank(ascending=False, method="min")
    rows = []
    for _, a in assoc.iterrows():
        group = a["feature"]
        for s in F.SEMESTERS:
            if group in X.SEMESTER_BLOCKS[f"{s} semester record (6 fields)"]:
                group = f"{s} semester record (6 fields)"
        row = {"feature": a["feature"], "phase1_measure": a["measure"], "phase1_effect": a["effect"],
               "phase1_rank_abs_effect": a["phase1_rank_abs_effect"], "permutation_group": group}
        for m in models:
            s = summary[summary.experiment_id == m["experiment_id"]].set_index("group")
            row[f"rank_{m['configuration']}_{m['model']}"] = s["rank"].get(group, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# --- Figures ---------------------------------------------------------------------------------------

def fig_permutation(summary, raw_drops, eid, title, name, top=15):
    s = summary[(summary.experiment_id == eid) & summary["rank"].notna()].head(top).iloc[::-1]
    fold_means = raw_drops[raw_drops.experiment_id == eid].groupby(["group", "fold"])["ap_drop"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(s) + 1.5))
    y = np.arange(len(s))
    ax.barh(y, s["ap_drop_mean"], xerr=s["ap_drop_fold_sd"], color="#4c72b0", alpha=0.8, capsize=3,
            label="mean over 5 folds (± fold SD)")
    for i, g in enumerate(s["group"]):
        pts = fold_means[fold_means.group == g]["ap_drop"]
        ax.scatter(pts, np.full(len(pts), i), color="black", s=10, zorder=3, label="fold mean" if i == 0 else None)
    ax.set_yticks(y, [short(g) for g in s["group"]])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Decrease in validation-fold Average Precision when permuted")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, name)


def fig_coefficients(coef_summaries, name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for ax, (cfg, cs) in zip(axes, coef_summaries.items()):
        s = cs[cs["kind"] != "nominal"].sort_values("effect_mean")
        y = np.arange(len(s))
        lo, hi = np.exp(s["effect_min"]), np.exp(s["effect_max"])
        om = s["odds_multiplier"]
        colors = np.where(om >= 1, "#c44e52", "#4c72b0")
        ax.hlines(y, lo, hi, color="grey", lw=1.5)
        ax.scatter(om, y, color=colors, zorder=3)
        ax.set_yticks(y, [f"{short(c)}  [{'per SD' if k == 'numeric' else '0→1'}]" for c, k in zip(s["column"], s["kind"])],
                      fontsize=8)
        ax.axvline(1, color="black", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("Odds multiplier exp(coef) — dot: fold mean of coef; line: fold min–max")
        ax.set_title(f"Config {cfg} Logistic Regression: numeric (per training SD) and binary (0→1) inputs\n"
                     "red > 1 raises the risk score, blue < 1 lowers it (holding other inputs fixed)", fontsize=10)
    fig.tight_layout()
    save(fig, name)


def fig_contrasts(coef_summaries, name, top=14):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (cfg, cs) in zip(axes, coef_summaries.items()):
        s = cs[(cs["kind"] == "nominal") & ~cs["is_reference_any_fold"] & (cs["folds_present"] == 5)]
        s = s.reindex(s["effect_mean"].abs().sort_values(ascending=False).index).head(top).sort_values("effect_mean")
        y = np.arange(len(s))
        ax.hlines(y, s["effect_min"], s["effect_max"], color="grey", lw=1.5)
        ax.scatter(s["effect_mean"], y, color=np.where(s["effect_mean"] >= 0, "#c44e52", "#4c72b0"), zorder=3)
        labels = [f"{r.source} = {r.level}  (vs {r.unit.split('level ')[-1]}; {100 * r.share_of_training_rows:.1f}%)"
                  for r in s.itertuples()]
        ax.set_yticks(y, labels, fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Log-odds contrast vs modal level\n(dot: fold mean; line: fold min–max)")
        ax.set_title(f"Config {cfg} Logistic Regression: largest category contrasts\n(label: level vs modal level; share of training rows)",
                     fontsize=10)
    fig.tight_layout()
    save(fig, name)


def fig_family_comparison(summary, models, name, top=12):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, cfg in zip(axes, ("B", "C")):
        ms = [m for m in models if m["configuration"] == cfg]
        s = summary[summary.configuration == cfg]
        s = s[s["rank"].notna()]
        groups = (s.groupby("group")["ap_drop_mean"].max().sort_values(ascending=False).head(top).index[::-1])
        y = np.arange(len(groups))
        for i, m in enumerate(ms):
            v = s[s.experiment_id == m["experiment_id"]].set_index("group").reindex(groups)
            ax.barh(y + (i - 0.5) * 0.4, v["ap_drop_mean"], height=0.4, xerr=v["ap_drop_fold_sd"], capsize=2,
                    label=MODEL_LABEL[m["model"]], color=["#4c72b0", "#dd8452"][i], alpha=0.85)
        ax.set_yticks(y, [short(g) for g in groups], fontsize=9)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("Mean AP decrease when permuted (± fold SD)")
        ax.set_title(f"Config {cfg}: Logistic Regression vs tree ensemble (original-input level)", fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, name)


def fig_stability(raw_drops, summary, models, name, top=12):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, m in zip(axes.flat, models):
        eid = m["experiment_id"]
        s = summary[(summary.experiment_id == eid) & summary["rank"].notna()]
        groups = s.head(top)["group"].tolist()
        d = raw_drops[(raw_drops.experiment_id == eid) & (raw_drops.group != X.BOTH_SEMESTERS)]
        ranks = (d.groupby(["group", "fold"])["ap_drop"].mean().unstack("fold")
                 .rank(ascending=False, method="min").reindex(groups))
        sns.heatmap(ranks, annot=True, fmt=".0f", cmap="viridis_r", cbar=False, ax=ax, vmin=1, vmax=len(s))
        ax.set_yticklabels([short(g) for g in groups], fontsize=8, rotation=0)
        ax.set_xlabel("Validation fold")
        ax.set_ylabel("")
        ax.set_title(f"{m['label']}: importance rank per fold (1 = largest AP drop)", fontsize=10)
    fig.tight_layout()
    save(fig, name)


def fig_cases(cases, contributions, name, top=8):
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for ax, (_, c) in zip(axes.flat, cases.iterrows()):
        contrib = contributions[(contributions.case_id == c["case_id"]) & (contributions.source != "(intercept)")]
        contrib = contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).index)
        head, rest = contrib.head(top), contrib.iloc[top:]
        labels = [f"{short(r.source)} = {r.value}" for r in head.itertuples()] + [f"{len(rest)} other features"]
        values = list(head["contribution"]) + [rest["contribution"].sum()]
        y = np.arange(len(values))[::-1]
        ax.barh(y, values, color=["#c44e52" if v > 0 else "#4c72b0" for v in values])
        ax.set_yticks(y, labels, fontsize=7.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Contribution to log-odds (relative to a zero transformed input)", fontsize=8)
        ax.set_title(f"Case {c['case_id']}: {c['case_type']}\nscore {c['score']:.3f}, rank {c['rank']} of 3,539 "
                     f"(top-20% cut-off rank {c['k']}); intercept {c['intercept']:+.2f}, log-odds {c['decision_score']:+.2f}",
                     fontsize=8.5)
    fig.suptitle("Development out-of-fold cases (Phase 4 primary Logistic Regression models; B top row, C bottom row)",
                 fontsize=11)
    fig.tight_layout()
    save(fig, name)


def fig_model_input(mi_summary, models, name, top=15):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, m in zip(axes, [m for m in models if m["configuration"] == "B"]):
        s = mi_summary[mi_summary.experiment_id == m["experiment_id"]].head(top).iloc[::-1]
        y = np.arange(len(s))
        ax.barh(y, s["ap_drop_mean"], xerr=s["ap_drop_fold_sd"], capsize=2, color="#55a868", alpha=0.85)
        ax.set_yticks(y, [short(g) for g in s["group"]], fontsize=8)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("Mean AP decrease (± fold SD)")
        ax.set_title(f"{m['label']}: individual model-input columns\n(nominal variables: all levels jointly)", fontsize=10)
    fig.tight_layout()
    save(fig, name)


# --- Main ------------------------------------------------------------------------------------------

def main():
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dictionary, split, df = load_data_dictionary(), load_split(), load_dataset()
    dev, folds = get_partition(df, split, "train"), train_fold_ids(split)
    to_json(verify(df, split, dev), "verification.json")
    configs = F.primary_configs(dictionary)
    oof = pd.read_csv(PHASE4_PRED)
    models = explained_models()

    print("Refitting fold models")
    fitted = {}
    for m in models:
        template = X.tuned_template(m["model"], configs[m["configuration"]], dictionary, m["params"])
        fitted[m["experiment_id"]] = X.fit_fold_models(template, dev, folds)
        m["max_abs_diff_vs_phase4_oof"] = X.reproduction_check(fitted[m["experiment_id"]],
                                                               oof[oof.experiment_id == m["experiment_id"]])
        assert m["max_abs_diff_vs_phase4_oof"] < 1e-9, m

    print("Logistic Regression coefficients")
    coef_summaries = {}
    for m in (m for m in models if m["model"] == "logistic_regression"):
        cfg = m["configuration"]
        coefs, intercepts = X.lr_coefficients(fitted[m["experiment_id"]])
        coefs.to_csv(METRICS / f"lr_coefficients_by_fold_{cfg}.csv", index=False)
        intercepts.to_csv(METRICS / f"lr_intercepts_{cfg}.csv", index=False)
        coef_summaries[cfg] = X.summarise_coefficients(coefs)
        coef_summaries[cfg].to_csv(METRICS / f"lr_coefficient_summary_{cfg}.csv", index=False)
        X.contribution_spread(fitted[m["experiment_id"]]).to_csv(METRICS / f"lr_contribution_spread_{cfg}.csv", index=False)

    print("Permutation importance")
    raw_drops, mi_drops, summary, mi_summary, agreement = permutation_tables(models, fitted, configs)
    raw_drops.to_csv(METRICS / "permutation_raw_repeats.csv", index=False)
    mi_drops.to_csv(METRICS / "permutation_model_input_repeats.csv", index=False)
    summary.to_csv(METRICS / "permutation_raw_summary.csv", index=False)
    mi_summary.to_csv(METRICS / "permutation_model_input_summary.csv", index=False)
    to_json(agreement, "fold_rank_agreement.json")
    to_json(model_family_comparison(summary, models), "model_family_comparison.json")

    print("Redundancy, sensitive attributes, cases")
    course_missing, assoc, age_by_mode, split_tbl = redundancy_tables(dev, configs, mi_summary, summary)
    to_json(course_missing, "course171_vs_missing_indicator.json")
    assoc.to_csv(METRICS / "redundancy_associations.csv", index=False)
    age_by_mode.to_csv(METRICS / "age_by_application_mode.csv", index=False)
    split_tbl.to_csv(METRICS / "semester_importance_split.csv", index=False)
    dependence, sens_coefs, selection, proxies, s2 = sensitive_tables(summary, coef_summaries, oof, dev, models)
    dependence.to_csv(METRICS / "sensitive_permutation_dependence.csv", index=False)
    sens_coefs.to_csv(METRICS / "sensitive_lr_coefficients.csv", index=False)
    selection.to_csv(METRICS / "sensitive_group_top20_selection_dev.csv", index=False)
    proxies.to_csv(METRICS / "sensitive_proxy_associations.csv", index=False)
    s2.to_csv(METRICS / "s2_ablation_context.csv", index=False)
    cases, contributions = case_explanations(models, fitted, oof, dictionary)
    cases.to_csv(METRICS / "case_summaries_dev.csv", index=False)
    contributions.to_csv(METRICS / "case_contributions_dev.csv", index=False)
    phase1_consistency(summary, models).to_csv(METRICS / "phase1_consistency.csv", index=False)

    print("Figures")
    b_lr = next(m for m in models if m["configuration"] == "B" and m["role"] == "primary")["experiment_id"]
    c_lr = next(m for m in models if m["configuration"] == "C" and m["role"] == "primary")["experiment_id"]
    fig_permutation(summary, raw_drops, b_lr, "Config B Logistic Regression (C=0.1, balanced): original-input permutation "
                    "importance\nvalidation folds, 10 repeats; semester fields permuted as whole-semester blocks",
                    "fig01_permutation_importance_B.png")
    fig_permutation(summary, raw_drops, c_lr, "Config C Logistic Regression (C=0.3): original-input permutation importance\n"
                    "validation folds, 10 repeats", "fig02_permutation_importance_C.png")
    fig_coefficients(coef_summaries, "fig03a_lr_odds_multipliers.png")
    fig_contrasts(coef_summaries, "fig03b_lr_category_contrasts.png")
    fig_family_comparison(summary, models, "fig04_lr_vs_tree_importance.png")
    fig_stability(raw_drops, summary, models, "fig05_importance_rank_stability.png")
    fig_cases(cases, contributions, "fig06_development_case_explanations.png")
    fig_model_input(mi_summary, models, "fig07_model_input_importance_B.png")

    to_json({"models": models, "n_repeats": N_REPEATS, "seed": SEED,
             "runtime_seconds": round(time.perf_counter() - t0, 1)}, "run_summary.json")
    print(f"Done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
