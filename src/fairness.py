"""Phase 8: descriptive group-fairness analysis from saved subgroup counts (no data access, no retraining).

Inputs are the frozen Phase 7 subgroup table (``subgroup_metrics_top20.csv``: counts per model,
attribute and level under the global top-20% policy) and Phase 5-7 artefacts. Every quantity is a
function of those counts, so the analysis cannot change any model, threshold or subgroup.

Fairness criteria are compared group-by-group against a reference level (the attribute's largest
level). They are descriptive diagnostics of one fixed policy on one held-out sample, not tests of
discrimination and not causal statements.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.associations import wilson_interval

# metric -> (numerator count, denominator count, fairness criterion it describes)
METRICS = {
    "prevalence": ("positives", "n", "base rate (context, not a fairness criterion)"),
    "selection_rate": ("n_selected", "n", "demographic parity"),
    "recall_tpr": ("tp", "positives", "equal opportunity / equalized odds"),
    "false_positive_rate": ("fp", "negatives", "equalized odds"),
    "false_negative_rate": ("fn", "positives", "equal opportunity (complement)"),
    "precision": ("tp", "n_selected", "predictive parity"),
}


def _rate(k: int, n: int) -> float:
    return k / n if n > 0 else float("nan")


def newcombe_difference(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> tuple[float, float, float]:
    """p1 - p2 with Newcombe's hybrid score interval (method 10, built from Wilson intervals)."""
    if n1 == 0 or n2 == 0:
        return (float("nan"),) * 3
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_interval(k1, n1, z)
    l2, u2 = wilson_interval(k2, n2, z)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def katz_ratio(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> tuple[float, float, float]:
    """p1 / p2 with the Katz log interval; interval NaN when a numerator is 0, ratio NaN when p2 = 0."""
    if n1 == 0 or n2 == 0 or k2 == 0:
        return (float("nan"),) * 3
    ratio = (k1 / n1) / (k2 / n2)
    if k1 == 0:
        return ratio, float("nan"), float("nan")
    se = math.sqrt(1 / k1 - 1 / n1 + 1 / k2 - 1 / n2)
    return ratio, ratio * math.exp(-z * se), ratio * math.exp(z * se)


def reference_levels(sub: pd.DataFrame) -> dict[str, str]:
    """Largest level of each attribute (ties alphabetical); identical for every model."""
    one = sub[sub["model"] == sub["model"].iloc[0]]
    return {a: g.sort_values(["n", "level"], ascending=[False, True]).iloc[0]["level"] for a, g in one.groupby("attribute")}


def disparities(sub: pd.DataFrame) -> pd.DataFrame:
    """Every non-reference level vs the reference level, for every metric: difference and ratio with intervals."""
    refs = reference_levels(sub)
    rows = []
    for (model, attr), g in sub.groupby(["model", "attribute"], sort=False):
        ref = g[g["level"] == refs[attr]].iloc[0]
        for _, lev in g[g["level"] != refs[attr]].iterrows():
            for metric, (num, den, criterion) in METRICS.items():
                k1, n1, k0, n0 = int(lev[num]), int(lev[den]), int(ref[num]), int(ref[den])
                d, dlo, dhi = newcombe_difference(k1, n1, k0, n0)
                r, rlo, rhi = katz_ratio(k1, n1, k0, n0)
                flags = sorted({f for f in f"{lev['flags']};{ref['flags']}".split(";") if f and f != "none"})
                if n1 == 0 or n0 == 0:
                    flags.append("undefined_metric")
                rows.append({
                    "model": model, "attribute": attr, "metric": metric, "criterion": criterion,
                    "reference_level": refs[attr], "level": lev["level"],
                    "reference_numerator": k0, "reference_denominator": n0, "reference_value": _rate(k0, n0),
                    "level_numerator": k1, "level_denominator": n1, "level_value": _rate(k1, n1),
                    "difference": d, "difference_ci_low": dlo, "difference_ci_high": dhi,
                    "difference_ci_excludes_zero": bool(dlo > 0 or dhi < 0) if not np.isnan(d) else False,
                    "ratio": r, "ratio_ci_low": rlo, "ratio_ci_high": rhi,
                    "flags": ";".join(flags) or "none",
                })
    return pd.DataFrame(rows)


def attribute_summary(sub: pd.DataFrame) -> pd.DataFrame:
    """Per model, attribute and metric: range across levels (max - min) and min/max ratio; flagged levels noted."""
    rows = []
    for (model, attr), g in sub.groupby(["model", "attribute"], sort=False):
        for metric, (num, den, criterion) in METRICS.items():
            values = (g[num] / g[den].where(g[den] > 0)).astype(float)
            defined = values.dropna()
            rows.append({
                "model": model, "attribute": attr, "metric": metric, "criterion": criterion,
                "levels": int(len(g)), "levels_defined": int(len(defined)),
                "min_level": g.loc[defined.idxmin(), "level"] if len(defined) else "",
                "max_level": g.loc[defined.idxmax(), "level"] if len(defined) else "",
                "min_value": defined.min() if len(defined) else np.nan,
                "max_value": defined.max() if len(defined) else np.nan,
                "range": defined.max() - defined.min() if len(defined) > 1 else np.nan,
                "min_max_ratio": defined.min() / defined.max() if len(defined) > 1 and defined.max() > 0 else np.nan,
                "any_flagged_level": bool((g["flags"] != "none").any()),
            })
    out = pd.DataFrame(rows)
    eo = (out[out.metric.isin(["recall_tpr", "false_positive_rate"])]
          .groupby(["model", "attribute"], sort=False)["range"].max().rename("equalized_odds_max_range").reset_index())
    return out.merge(eo, on=["model", "attribute"])


def model_comparison(sub: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Subgroup metric values of model ``b`` minus model ``a`` (e.g. C-S minus C), level by level."""
    cols = ["attribute", "level", "n", "positives", "flags"]
    ga, gb = sub[sub.model == a].set_index(["attribute", "level"]), sub[sub.model == b].set_index(["attribute", "level"])
    out = ga[["n", "positives", "flags"]].copy()
    for metric, (num, den, _) in METRICS.items():
        if metric == "prevalence":
            continue
        va = ga[num] / ga[den].where(ga[den] > 0)
        vb = gb[num] / gb[den].where(gb[den] > 0)
        out[f"{metric}_{a}"], out[f"{metric}_{b}"], out[f"{metric}_change"] = va, vb, vb - va
    return out.reset_index()[cols + [c for c in out.columns if c not in cols[2:]]]


def disparity_change(disp: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Difference-vs-reference under model ``a`` and ``b`` and the change in its absolute size."""
    keys = ["attribute", "metric", "criterion", "reference_level", "level"]
    da = disp[disp.model == a].set_index(keys)
    db = disp[disp.model == b].set_index(keys)
    out = pd.DataFrame({f"difference_{a}": da["difference"], f"difference_{b}": db["difference"],
                        f"ratio_{a}": da["ratio"], f"ratio_{b}": db["ratio"], "flags": da["flags"]})
    out["abs_difference_change"] = out[f"difference_{b}"].abs() - out[f"difference_{a}"].abs()
    return out.reset_index()


def selection_overlap(pred: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Pairwise overlap of the concrete top-20% selections (row ids and labels from saved predictions)."""
    sel = {m: set(pred[(pred.model == m) & (pred.selected_top20 == 1)]["row_id"]) for m in models}
    debtor = set(pred[(pred.model == models[0]) & (pred.y_true == 1)]["row_id"])
    rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            both, only_a, only_b = sel[a] & sel[b], sel[a] - sel[b], sel[b] - sel[a]
            rows.append({"model_a": a, "model_b": b, "selected_a": len(sel[a]), "selected_b": len(sel[b]),
                         "both": len(both), "only_a": len(only_a), "only_b": len(only_b),
                         "jaccard": len(both) / len(sel[a] | sel[b]),
                         "debtors_both": len(both & debtor), "debtors_only_a": len(only_a & debtor),
                         "debtors_only_b": len(only_b & debtor)})
    return pd.DataFrame(rows)
