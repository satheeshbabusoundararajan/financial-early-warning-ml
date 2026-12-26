"""Figure functions. Each returns a Matplotlib figure; callers decide whether to save or show it."""

from __future__ import annotations

import math

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.associations import rate_by_level

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {0: "#4C72B0", 1: "#C44E52"}
AVAILABILITY_COLOURS = {
    "enrollment": "#4C72B0",
    "enrollment_cohort": "#8172B3",
    "end_sem1": "#DD8452",
    "end_sem2": "#C44E52",
    "status_reference_date_undocumented": "#55A868",
}


def _rate_axis(ax, label="Observed debtor rate"):
    ax.set_ylabel(label)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def class_distribution(y: pd.Series, title: str) -> plt.Figure:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Non-debtor (0)", "Debtor (1)"], counts.values, color=[PALETTE[0], PALETTE[1]])
    for bar, n in zip(bars, counts.values):
        ax.annotate(f"{n:,}\n({n / counts.sum():.1%})", (bar.get_x() + bar.get_width() / 2, n),
                    ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Students")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def feature_associations(assoc: pd.DataFrame, title: str) -> plt.Figure:
    categorical = assoc[assoc["measure"] == "cramers_v"].sort_values("effect")
    numeric = assoc[assoc["measure"] == "rank_biserial"].sort_values("effect")
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1, 1]})
    for ax, data, xlabel in [
        (axes[0], categorical, "Cramér's V (bias-corrected)"),
        (axes[1], numeric, "Rank-biserial r  (+ = higher among debtors)"),
    ]:
        colours = [AVAILABILITY_COLOURS[a] for a in data["availability"]]
        ax.barh(data["feature"], data["effect"], color=colours)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].set_title("Binary and nominal predictors")
    axes[1].set_title("Ordinal, count and continuous predictors")
    handles = [matplotlib.patches.Patch(color=c, label=k) for k, c in AVAILABILITY_COLOURS.items()]
    fig.legend(handles=handles, title="Documented availability", loc="lower center", ncol=5, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


def rate_by_binary(df: pd.DataFrame, feature: str, target: str, labels: dict, title: str) -> plt.Figure:
    rates = rate_by_level(df, feature, target)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = [labels[v] for v in rates[feature]]
    ax.bar(x, rates["rate"], color=["#8C8C8C", "#55A868"][: len(rates)])
    ax.errorbar(x, rates["rate"], yerr=[rates["rate"] - rates["ci_low"], rates["ci_high"] - rates["rate"]],
                fmt="none", ecolor="black", capsize=6)
    for xi, (_, r) in zip(x, rates.iterrows()):
        ax.annotate(f"{r['rate']:.1%}\n{int(r['positives'])}/{int(r['n'])}", (xi, r["ci_high"]),
                    ha="center", va="bottom", fontsize=9)
    ax.axhline(df[target].mean(), ls="--", color="grey", lw=1, label="Overall training rate")
    _rate_axis(ax)
    ax.set_ylim(0, max(rates["ci_high"]) * 1.35)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def academic_vs_target(df: pd.DataFrame, target: str, title: str) -> plt.Figure:
    panels = [
        "Curricular units 1st sem (approved)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (grade)",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, col in zip(axes, panels):
        sns.boxplot(data=df, x=target, y=col, hue=target, palette=PALETTE, legend=False, ax=ax,
                    showmeans=True, meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
        ax.set_xticks([0, 1], ["Non-debtor", "Debtor"])
        ax.set_xlabel("")
        ax.set_title(col.replace("Curricular units ", ""), fontsize=10)
        ax.set_ylabel("Units" if "approved" in col else "Grade (0-20)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def rate_by_numeric_bins(df: pd.DataFrame, feature: str, target: str, bins: list, ax=None, title: str = ""):
    data = df.assign(_bin=pd.cut(df[feature], bins=bins, include_lowest=True, right=False))
    rates = rate_by_level(data, "_bin", target)
    rates = rates[rates["n"] > 0]
    ax = ax or plt.gca()
    labels = [str(b) for b in rates["_bin"]]
    ax.bar(labels, rates["rate"], color="#C44E52", alpha=0.8)
    ax.errorbar(labels, rates["rate"], yerr=[rates["rate"] - rates["ci_low"], rates["ci_high"] - rates["rate"]],
                fmt="none", ecolor="black", capsize=3)
    for lbl, (_, r) in zip(labels, rates.iterrows()):
        ax.annotate(f"n={int(r['n'])}", (lbl, 0.005), ha="center", fontsize=7, rotation=90, color="white")
    _rate_axis(ax)
    ax.set_xlabel(feature)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.set_title(title, fontsize=10)
    return ax


def annotated_crosstab_heatmap(long: pd.DataFrame, row: str, column: str, row_labels: dict, col_labels: dict,
                               title: str) -> plt.Figure:
    counts = long.pivot(index=row, columns=column, values="count")
    row_pct = long.pivot(index=row, columns=column, values="pct_of_row")
    col_pct = long.pivot(index=row, columns=column, values="pct_of_column")
    annotations = counts.copy().astype(object)
    for r in counts.index:
        for c in counts.columns:
            annotations.loc[r, c] = (f"n = {counts.loc[r, c]:,}\n{row_pct.loc[r, c]:.1f}% of row\n"
                                     f"{col_pct.loc[r, c]:.1f}% of column")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(row_pct, annot=annotations.to_numpy(), fmt="", cmap="Reds", cbar_kws={"label": "% of row"},
                linewidths=1, linecolor="white", ax=ax, vmin=0, vmax=100, annot_kws={"fontsize": 10})
    ax.set_yticklabels([row_labels[v] for v in counts.index], rotation=0)
    ax.set_xticklabels([col_labels[v] for v in counts.columns])
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def rate_by_category(rates: pd.DataFrame, level_col: str, overall: float, title: str, xlabel: str,
                     figsize=(9, 4)) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    labels = [str(v) for v in rates[level_col]]
    ax.bar(labels, rates["rate"], color="#8172B3")
    ax.errorbar(labels, rates["rate"], yerr=[rates["rate"] - rates["ci_low"], rates["ci_high"] - rates["rate"]],
                fmt="none", ecolor="black", capsize=4)
    for lbl, (_, r) in zip(labels, rates.iterrows()):
        ax.annotate(f"n={int(r['n'])}", (lbl, r["ci_high"]), ha="center", va="bottom", fontsize=8)
    ax.axhline(overall, ls="--", color="grey", lw=1, label="Overall training rate")
    _rate_axis(ax)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.legend(fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def numeric_distributions(df: pd.DataFrame, columns: list[str], title: str) -> plt.Figure:
    ncols = 4
    nrows = math.ceil(len(columns) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows))
    for ax, col in zip(axes.flat, columns):
        discrete = df[col].nunique() <= 30
        sns.histplot(df[col], ax=ax, discrete=discrete, bins=None if discrete else 40, color="#4C72B0")
        ax.set_title(col.replace("Curricular units ", "CU "), fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def categorical_distributions(df: pd.DataFrame, columns: list[str], title: str, top: int = 12) -> plt.Figure:
    ncols = 4
    nrows = math.ceil(len(columns) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows))
    for ax, col in zip(axes.flat, columns):
        counts = df[col].value_counts()
        shown = counts.head(top)
        other = counts.iloc[top:].sum()
        if other:
            shown = pd.concat([shown, pd.Series({"other": other})])
        ax.bar([str(i) for i in shown.index], shown.values, color="#55A868")
        ax.set_title(f"{col} ({len(counts)} levels)", fontsize=9)
        ax.tick_params(axis="x", rotation=60, labelsize=7)
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def association_heatmap(matrix: pd.DataFrame, title: str) -> plt.Figure:
    short = [c.replace("Curricular units ", "CU ").replace("(without evaluations)", "(w/o eval)") for c in matrix.index]
    fig, ax = plt.subplots(figsize=(15, 13))
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    sns.heatmap(matrix, mask=mask, cmap="viridis", vmin=0, vmax=1, square=True, ax=ax,
                xticklabels=short, yticklabels=short, cbar_kws={"label": "Association strength (0-1)", "shrink": 0.6})
    ax.tick_params(labelsize=7)
    ax.set_title(title)
    fig.tight_layout()
    return fig
