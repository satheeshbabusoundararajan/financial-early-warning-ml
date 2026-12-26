"""Phase 8: responsible-AI analysis from saved Phase 5-7 artefacts only.

No model is refitted, no dataset partition is loaded and the held-out data are not reopened: every
number is computed from frozen artefact files (subgroup counts, saved predictions, Phase 5 tables).

Usage:
    python scripts/run_phase8_responsible_ai.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fairness as F  # noqa: E402

FINAL = ROOT / "outputs" / "final_evaluation"
P5 = ROOT / "outputs" / "metrics" / "phase5"
OUT = ROOT / "outputs" / "metrics" / "phase8"
FIG = ROOT / "outputs" / "figures" / "phase8"
INPUTS = {
    "subgroups": FINAL / "subgroup_metrics_top20.csv",
    "predictions": FINAL / "test_predictions.csv",
    "policy": FINAL / "test_policy_metrics.csv",
    "dev_selection": P5 / "sensitive_group_top20_selection_dev.csv",
    "proxy_associations": P5 / "sensitive_proxy_associations.csv",
    "lr_coefficients": P5 / "sensitive_lr_coefficients.csv",
    "permutation": P5 / "sensitive_permutation_dependence.csv",
    "age_by_mode": P5 / "age_by_application_mode.csv",
    "addendum": ROOT / "outputs" / "metrics" / "phase5_addendum" / "age_application_mode_comparison.csv",
}
PRIOR_OUTPUTS = ["outputs/splits", "outputs/predictions", "outputs/metrics/phase3", "outputs/metrics/phase4",
                 "outputs/metrics/phase5", "outputs/metrics/phase5_addendum", "outputs/metrics/phase6",
                 "outputs/final_evaluation"]
MODELS = ["B_LR", "C_LR", "CS_LR"]
LABELS = {"B_LR": "B LR", "C_LR": "C LR", "CS_LR": "C-S LR"}
COLORS = {"B_LR": "#1f77b4", "C_LR": "#ff7f0e", "CS_LR": "#9467bd"}
ATTRIBUTES = ["Gender", "Age band", "International", "Marital status (grouped)", "Educational special needs", "Displaced"]
DEV_NAMES = {"Marital Status (grouped)": "Marital status (grouped)"}
DEV_LEVELS = {"Gender": {"0": "female", "1": "male"}, "International": {"0": "no", "1": "yes"},
              "Educational special needs": {"0": "no", "1": "yes"}}
DEV_MODELS = {"tuning|B|logistic_regression|tuned": "B_LR", "tuning|C|logistic_regression|tuned": "C_LR"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyse(inputs: dict[str, Path]) -> dict[str, pd.DataFrame]:
    sub = pd.read_csv(inputs["subgroups"], keep_default_na=False, na_values=[""])
    sub = sub[sub.model.isin(MODELS)].copy()
    sub["level"] = sub["level"].astype(str)
    pred = pd.read_csv(inputs["predictions"])
    disp = F.disparities(sub)
    tables = {
        "fairness_disparities": disp,
        "fairness_attribute_summary": F.attribute_summary(sub),
        "c_vs_cs_subgroup_changes": F.model_comparison(sub, "C_LR", "CS_LR"),
        "c_vs_cs_disparity_change": F.disparity_change(disp, "C_LR", "CS_LR"),
        "b_vs_c_disparity_change": F.disparity_change(disp, "C_LR", "B_LR"),
        "selection_overlap": F.selection_overlap(pred, MODELS),
    }

    dev = pd.read_csv(inputs["dev_selection"], dtype={"level": str})
    dev = dev[dev.experiment_id.isin(DEV_MODELS)].copy()
    dev["model"] = dev.experiment_id.map(DEV_MODELS)
    dev["attribute"] = dev.attribute.replace(DEV_NAMES)
    dev["level"] = [DEV_LEVELS.get(a, {}).get(l, l) for a, l in zip(dev.attribute, dev.level)]
    test = sub.assign(precision_in_group=sub.precision, recall_in_group=sub.recall_tpr)
    keys = ["model", "attribute", "level"]
    tables["dev_vs_test_selection"] = dev[keys + ["n", "debtor_rate", "selection_rate", "precision_in_group", "recall_in_group"]].merge(
        test[keys + ["n", "prevalence", "selection_rate", "precision_in_group", "recall_in_group", "flags"]],
        on=keys, suffixes=("_dev", "_test"))

    coefs = pd.read_csv(inputs["lr_coefficients"])
    perm = pd.read_csv(inputs["permutation"])
    prox = pd.read_csv(inputs["proxy_associations"])
    add = pd.read_csv(inputs["addendum"])
    rows = []
    for _, r in coefs[coefs["kind"] != "nominal"].iterrows():
        rows.append({"sensitive_feature": r.source, "evidence": "direct LR effect (development folds)",
                     "model": f"{r.configuration}_LR", "quantity": f"odds multiplier ({r.unit})",
                     "value": r.odds_multiplier, "detail": f"{r.folds_same_sign}/5 folds same sign"})
    nominal = coefs[(coefs["kind"] == "nominal") & ~coefs["is_reference_any_fold"]]
    for cfg, g in nominal.groupby("configuration"):
        top = g.loc[g["effect_mean"].abs().idxmax()]
        rows.append({"sensitive_feature": "Marital Status", "evidence": "direct LR effect (development folds)",
                     "model": f"{cfg}_LR", "quantity": "largest |contrast| vs modal level (odds multiplier)",
                     "value": float(np.exp(top.effect_mean)), "detail": f"level {top.level}"})
    for _, r in perm[perm.experiment_id.isin(DEV_MODELS)].iterrows():
        rows.append({"sensitive_feature": r.feature, "evidence": "grouped permutation AP drop (development folds)",
                     "model": DEV_MODELS[r.experiment_id], "quantity": "mean AP drop", "value": r.ap_drop_mean,
                     "detail": f"rank {int(r['rank'])} of {int(r.of_groups)}"})
    for feat, g in prox.groupby("sensitive_feature", sort=False):
        for _, r in g.head(2).iterrows():
            rows.append({"sensitive_feature": feat, "evidence": "proxy association (development data)", "model": "",
                         "quantity": f"association with {r.associated_predictor}", "value": r.association,
                         "detail": "Cramer's V / correlation ratio / |Spearman| by variable types (Phase 5)"})
    for _, r in add[add.experiment_id.isin(DEV_MODELS)].iterrows():
        rows.append({"sensitive_feature": "Age at enrollment", "evidence": "joint Age + Application mode permutation",
                     "model": DEV_MODELS[r.experiment_id], "quantity": "joint AP drop",
                     "value": r["Age + Application mode (joint)"], "detail": f"Age alone {r['Age at enrollment']:.4f}"})
    tables["proxy_evidence"] = pd.DataFrame(rows)
    return tables


# --- Figures ---------------------------------------------------------------------------------------

def metric_panels(sub, metric, title, fname, show_prevalence=False, reference=None):
    num, den, criterion = F.METRICS[metric]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, attr in zip(axes.ravel(), ATTRIBUTES):
        g = sub[sub.attribute == attr]
        levels = list(dict.fromkeys(g.level))
        x = np.arange(len(levels))
        for i, m in enumerate(MODELS):
            gm = g[g.model == m].set_index("level").loc[levels]
            k, n = gm[num].astype(int), gm[den].astype(int)
            v = np.where(n > 0, k / n.where(n > 0, 1), np.nan)
            ci = np.array([F.wilson_interval(int(a), int(b)) if b > 0 else (np.nan, np.nan) for a, b in zip(k, n)])
            xs = x + (i - 1) * 0.25
            ax.bar(xs, v, 0.25, color=COLORS[m], label=LABELS[m])
            ax.errorbar(xs, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor="k", lw=0.7)
        if show_prevalence:
            prev = g[g.model == MODELS[0]].set_index("level").loc[levels]
            ax.plot(x, prev.positives / prev.n, "kD", ms=5, label="debtor prevalence")
        if reference is not None:
            ax.axhline(reference, color="grey", ls=":", lw=0.8)
        nlab = g[g.model == MODELS[0]].set_index("level").loc[levels]
        ax.set_xticks(x, [f"{l}\nn={int(r.n)}, d={int(r.positives)}" + ("\u26a0" if r["flags"] != "none" else "")
                          for l, r in nlab.iterrows()], fontsize=7)
        ax.set_title(attr, fontsize=10)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{title} — held-out top-20% policy ({criterion}); Wilson 95% CI; \u26a0 = small-sample flag", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def figures(tables, sub, inputs):
    FIG.mkdir(parents=True, exist_ok=True)
    metric_panels(sub, "selection_rate", "Selection rate by subgroup", "fig01_selection_rates.png", True, 0.2)
    metric_panels(sub, "recall_tpr", "True-positive rate (recall) by subgroup", "fig02_true_positive_rates.png")
    metric_panels(sub, "false_positive_rate", "False-positive rate by subgroup", "fig03_false_positive_rates.png")
    metric_panels(sub, "precision", "Precision by subgroup", "fig04_precision.png")

    d = tables["fairness_disparities"]
    d = d[d.model.isin(["C_LR", "CS_LR"]) & d.metric.isin(["selection_rate", "recall_tpr", "false_positive_rate"])]
    comps = list(dict.fromkeys(zip(d.attribute, d.level, d.reference_level)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, metric in zip(axes, ["selection_rate", "recall_tpr", "false_positive_rate"]):
        for j, (attr, lev, ref) in enumerate(comps):
            for m, off in (("C_LR", -0.15), ("CS_LR", 0.15)):
                r = d[(d.model == m) & (d.metric == metric) & (d.attribute == attr) & (d.level == lev)]
                if r.empty:
                    continue
                r = r.iloc[0]
                if np.isnan(r.difference):
                    continue
                flagged = d[(d.model == "C_LR") & (d.attribute == attr) & (d.level == lev)]["flags"].iloc[0] != "none"
                ax.errorbar(r.difference, j + off, xerr=[[r.difference - r.difference_ci_low], [r.difference_ci_high - r.difference]],
                            fmt="o", color=COLORS[m], mfc="white" if flagged else COLORS[m], capsize=2,
                            label=LABELS[m] if j == 0 else None)
        ax.axvline(0, color="k", lw=0.7)
        ax.set_title(f"{F.METRICS[metric][2]}: difference in {metric.replace('_', ' ')}", fontsize=9)
    flagged = {(a, l) for a, l, f in zip(d.attribute, d.level, d["flags"]) if f != "none"}
    axes[0].set_yticks(range(len(comps)), [f"{a}: {l} vs {r}" + (" \u26a0" if (a, l) in flagged else "") for a, l, r in comps], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)
    fig.suptitle("C vs C-S: subgroup differences relative to the reference level (Newcombe 95% CI; hollow/\u26a0 = small-sample flag; undefined omitted)")
    fig.tight_layout()
    fig.savefig(FIG / "fig05_c_vs_cs_disparities.png", dpi=150)
    plt.close(fig)

    mode = pd.read_csv(inputs["age_by_mode"]).sort_values("median_age")
    prox = pd.read_csv(inputs["proxy_associations"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    ax.bar(mode["Application mode"].astype(str), mode["median_age"], color="#9467bd")
    for i, (_, r) in enumerate(mode.iterrows()):
        ax.text(i, r.median_age + 0.4, f"n={int(r.n)}", ha="center", fontsize=7)
    ax.set(xlabel="Application mode code", ylabel="Median age at enrollment", title="Age by application mode (development rows)")
    ax = axes[1]
    top = prox.groupby("sensitive_feature", sort=False).head(2)
    labels = [textwrap.shorten(f"{s} ~ {p}", 48) for s, p in zip(top.sensitive_feature, top.associated_predictor)]
    ax.barh(labels[::-1], top.association[::-1], color="#8c564b")
    ax.set(xlabel="Association strength (Phase 5)", title="Strongest proxy associations per sensitive attribute")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig06_proxy_relationships.png", dpi=150)
    plt.close(fig)

    dvt = tables["dev_vs_test_selection"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for m in ("B_LR", "C_LR"):
        g = dvt[dvt.model == m]
        ok = g["flags"] == "none"
        ax.scatter(g.selection_rate_dev[ok], g.selection_rate_test[ok], color=COLORS[m], label=f"{LABELS[m]}")
        ax.scatter(g.selection_rate_dev[~ok], g.selection_rate_test[~ok], color=COLORS[m], marker="x", label=f"{LABELS[m]} (flagged)")
    ax.plot([0, 0.6], [0, 0.6], "k:", lw=0.8)
    ax.set(xlabel="Development selection rate (pooled OOF, Phase 5)", ylabel="Held-out selection rate (Phase 7)",
           title="Subgroup selection rates: development vs held-out")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig07_dev_vs_test_selection.png", dpi=150)
    plt.close(fig)


def main():
    changed = subprocess.run(["git", "status", "--porcelain", "--", *PRIOR_OUTPUTS], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()
    if changed:
        sys.exit(f"Earlier phase outputs differ from git:\n{changed}")
    tables = analyse(INPUTS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
    sub = pd.read_csv(INPUTS["subgroups"], keep_default_na=False, na_values=[""])
    sub = sub[sub.model.isin(MODELS)].copy()
    sub["level"] = sub["level"].astype(str)
    figures(tables, sub, INPUTS)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "models": MODELS,
               "reference_levels": F.reference_levels(sub),
               "input_sha256": {k: sha256(p) for k, p in INPUTS.items()},
               "held_out_data_reopened": False, "models_refitted": False, "outputs": sorted(f"{n}.csv" for n in tables)}
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"Phase 8 outputs written to {OUT} and {FIG}")


if __name__ == "__main__":
    main()
