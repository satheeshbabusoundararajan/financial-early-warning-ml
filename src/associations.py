"""Type-appropriate association measures.

Measure selection follows the variable's measurement type from the data dictionary, never its
storage dtype:

* nominal or binary vs binary target -> Cramér's V (bias-corrected; equals |phi| for 2x2) with a
  chi-square test of independence;
* ordinal, count or continuous vs binary target -> rank-biserial correlation (= 2*AUC - 1) with a
  Mann-Whitney U test, which assumes no normality or linearity;
* predictor vs predictor -> Spearman (numeric-numeric), Cramér's V (categorical-categorical),
  correlation ratio eta (categorical-numeric).

All functions here are intended for **training data only** when a target is involved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CATEGORICAL_TYPES = {"nominal", "binary"}
NUMERIC_TYPES = {"ordinal", "count", "continuous"}


def cramers_v(x: pd.Series, y: pd.Series, bias_correction: bool = True) -> dict:
    table = pd.crosstab(x, y)
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = chi2 / n
    if bias_correction:
        phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
        r_corr = r - (r - 1) ** 2 / (n - 1)
        k_corr = k - (k - 1) ** 2 / (n - 1)
        denom = min(k_corr - 1, r_corr - 1)
    else:
        denom = min(k - 1, r - 1)
    v = float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0
    return {
        "effect": v,
        "statistic": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "pct_cells_expected_lt5": float(100 * (expected < 5).mean()),
    }


def rank_biserial(values: pd.Series, binary_target: pd.Series) -> dict:
    """Rank-biserial r = 2*AUC - 1; positive means higher values among target == 1."""
    pos, neg = values[binary_target == 1], values[binary_target == 0]
    u, p = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    auc = u / (len(pos) * len(neg))
    return {
        "effect": float(2 * auc - 1),
        "statistic": float(u),
        "p_value": float(p),
        "univariate_auc": float(auc),
        "median_target1": float(pos.median()),
        "median_target0": float(neg.median()),
        "mean_target1": float(pos.mean()),
        "mean_target0": float(neg.mean()),
    }


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Eta: share of the numeric variable's spread explained by category membership (0..1)."""
    grand_mean = values.mean()
    groups = values.groupby(categories)
    between = (groups.count() * (groups.mean() - grand_mean) ** 2).sum()
    total = ((values - grand_mean) ** 2).sum()
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def holm_adjust(p_values: pd.Series) -> pd.Series:
    order = p_values.sort_values().index
    m = len(p_values)
    adjusted = pd.Series(index=order, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted.reindex(p_values.index)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (centre - half, centre + half)


def rate_by_level(df: pd.DataFrame, feature: str, target: str) -> pd.DataFrame:
    """Observed target rate per feature level with 95% Wilson intervals."""
    grouped = df.groupby(feature, observed=True)[target].agg(n="size", positives="sum")
    grouped["rate"] = grouped["positives"] / grouped["n"]
    intervals = [wilson_interval(int(s), int(n)) for s, n in zip(grouped["positives"], grouped["n"])]
    grouped["ci_low"], grouped["ci_high"] = zip(*intervals)
    return grouped.reset_index()


def target_associations(df: pd.DataFrame, dictionary: pd.DataFrame, target: str) -> pd.DataFrame:
    """Association of every predictor with the binary target, with Holm-adjusted p-values."""
    rows = []
    for _, spec in dictionary[dictionary["role"] == "predictor"].iterrows():
        feature, kind = spec["feature"], spec["measurement_type"]
        if kind in CATEGORICAL_TYPES:
            result = {"measure": "cramers_v", **cramers_v(df[feature], df[target])}
            if kind == "binary":
                rates = df.groupby(feature)[target].mean()
                result.update(
                    rate_when_0=float(rates.get(0, np.nan)),
                    rate_when_1=float(rates.get(1, np.nan)),
                    risk_ratio_1_vs_0=float(rates.get(1, np.nan) / rates.get(0, np.nan)),
                )
        else:
            result = {"measure": "rank_biserial", **rank_biserial(df[feature], df[target])}
        rows.append({"feature": feature, "measurement_type": kind, "availability": spec["availability"], **result})
    out = pd.DataFrame(rows)
    out["abs_effect"] = out["effect"].abs()
    out["p_holm"] = holm_adjust(out["p_value"])
    return out.sort_values("abs_effect", ascending=False).reset_index(drop=True)


def mixed_association_matrix(df: pd.DataFrame, types: dict[str, str]) -> pd.DataFrame:
    """Symmetric predictor-predictor association matrix using type-appropriate measures (0..1)."""
    features = list(types)
    matrix = pd.DataFrame(np.eye(len(features)), index=features, columns=features)
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            ta, tb = types[a], types[b]
            if ta in NUMERIC_TYPES and tb in NUMERIC_TYPES:
                value = abs(stats.spearmanr(df[a], df[b]).statistic)
            elif ta in CATEGORICAL_TYPES and tb in CATEGORICAL_TYPES:
                value = cramers_v(df[a], df[b])["effect"]
            elif ta in CATEGORICAL_TYPES:
                value = correlation_ratio(df[a], df[b])
            else:
                value = correlation_ratio(df[b], df[a])
            matrix.loc[a, b] = matrix.loc[b, a] = value
    return matrix


def annotated_crosstab(df: pd.DataFrame, row: str, column: str) -> pd.DataFrame:
    """Long-format cross-tabulation with counts, row %, column % and overall %."""
    counts = pd.crosstab(df[row], df[column])
    long = counts.stack().rename("count").reset_index()
    long["pct_of_row"] = long.apply(lambda r: 100 * r["count"] / counts.loc[r[row]].sum(), axis=1)
    long["pct_of_column"] = long.apply(lambda r: 100 * r["count"] / counts[r[column]].sum(), axis=1)
    long["pct_of_total"] = 100 * long["count"] / counts.to_numpy().sum()
    return long
