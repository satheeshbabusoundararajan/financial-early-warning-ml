"""Evaluation metrics for risk scores on an imbalanced binary target.

Conventions (applied identically to every model):

* **Average Precision (AP)** is scikit-learn's step-wise sum  AP = sum_n (R_n - R_{n-1}) P_n.
  It is *not* the trapezoidal area under the precision-recall curve (which interpolates linearly
  and can be optimistic). A constant score gives AP = positive-class prevalence.
* **Default decision rule:** flag a student when score > 0.5, which is what ``predict()`` does for
  the binary models used here.
* **Undefined values:** precision is NaN when nobody is flagged (TP + FP = 0). F1 uses
  2TP / (2TP + FP + FN), which is defined whenever positives exist (it is 0 when TP = 0).
  ROC-AUC and AP are NaN if a fold contains a single class (not possible with the stratified folds).
* **Top-K outreach:** K = floor(capacity x n), at least 1 (the capacity is a ceiling on contacts).
  Students are ranked by score; students tied at the cut-off score share the remaining places
  equally, so the reported precision/recall are the expected values under random tie-breaking.
  This makes the result independent of row order (relevant for the constant Dummy score and the
  few distinct scores of a shallow Decision Tree). ``top_k_selection`` gives a concrete list,
  breaking ties by ascending row_id.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

CAPACITIES = (0.10, 0.20)


def _safe_ratio(num: float, den: float) -> float:
    return num / den if den > 0 else float("nan")


def threshold_metrics(y_true, score, threshold: float = 0.5, inclusive: bool = False) -> dict:
    """Metrics when flagging score > threshold (default rule) or score >= threshold (``inclusive``,
    used for thresholds chosen from the observed scores)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    pred = ((s >= threshold) if inclusive else (s > threshold)).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    recall = _safe_ratio(tp, tp + fn)
    specificity = _safe_ratio(tn, tn + fp)
    two_classes = len(np.unique(y)) == 2
    return {
        "average_precision": float(average_precision_score(y, s)) if two_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, s)) if two_classes else float("nan"),
        "precision": _safe_ratio(tp, tp + fp),
        "recall": recall,
        "f1": _safe_ratio(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (recall + specificity) / 2,
        "accuracy": (tp + tn) / len(y),
        "specificity": specificity,
        "false_negative_rate": _safe_ratio(fn, tp + fn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_flagged": tp + fp,
        "prop_flagged": (tp + fp) / len(y),
        "prevalence": float(y.mean()),
    }


def top_k_size(n: int, capacity: float) -> int:
    return max(1, math.floor(capacity * n + 1e-9))


def top_k_metrics(y_true, score, capacity: float) -> dict:
    """Tie-averaged precision, recall and lift when contacting the top ``capacity`` share."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    n, positives = len(y), int(y.sum())
    k = top_k_size(n, capacity)
    cutoff = np.sort(s)[::-1][k - 1]
    above = s > cutoff
    tied = s == cutoff
    places_left = k - int(above.sum())
    expected_tp = y[above].sum() + places_left * y[tied].mean()
    precision = expected_tp / k
    prevalence = positives / n
    return {
        "capacity": capacity, "k": k, "expected_tp": float(expected_tp),
        "precision_at_k": float(precision),
        "recall_at_k": _safe_ratio(expected_tp, positives),
        "lift": _safe_ratio(precision, prevalence),
        "n_tied_at_cutoff": int(tied.sum()),
        "places_shared_among_ties": int(places_left),
    }


def top_k_selection(row_ids, score, capacity: float) -> np.ndarray:
    """Concrete row_ids flagged at a capacity: highest score first, ties by ascending row_id."""
    frame = pd.DataFrame({"row_id": np.asarray(row_ids), "score": np.asarray(score, dtype=float)})
    k = top_k_size(len(frame), capacity)
    return frame.sort_values(["score", "row_id"], ascending=[False, True]).head(k)["row_id"].to_numpy()


def check_oof_coverage(oof: pd.DataFrame, dev_row_ids) -> dict:
    """Every development row exactly once per (configuration, model); raise otherwise."""
    expected = set(int(r) for r in dev_row_ids)
    report = {}
    for (cfg, model), group in oof.groupby(["configuration", "model"]):
        ids = group["row_id"].astype(int)
        ok = {"n_rows": int(len(ids)), "unique": bool(ids.is_unique), "complete": set(ids) == expected,
              "scores_finite": bool(np.isfinite(group["score"]).all())}
        if not (ok["unique"] and ok["complete"] and ok["scores_finite"] and ok["n_rows"] == len(expected)):
            raise ValueError(f"OOF coverage failure for {cfg}/{model}: {ok}")
        report[f"{cfg}/{model}"] = ok
    return report


def per_fold_metrics(oof: pd.DataFrame, keys=("experiment_id",)) -> pd.DataFrame:
    """Default-rule metrics plus 10%/20% top-K metrics for every fold of every experiment."""
    rows = []
    for group_keys, g in oof.groupby([*keys, "fold"], sort=False):
        m = threshold_metrics(g["y_true"], g["score"])
        for cap in CAPACITIES:
            t = top_k_metrics(g["y_true"], g["score"], cap)
            tag = int(round(cap * 100))
            m.update({f"precision_at_{tag}": t["precision_at_k"], f"recall_at_{tag}": t["recall_at_k"],
                      f"lift_at_{tag}": t["lift"]})
        rows.append({**dict(zip([*keys, "fold"], group_keys)), **m})
    return pd.DataFrame(rows)


# --- Operating points ------------------------------------------------------------------------------

def threshold_sweep(y_true, score) -> pd.DataFrame:
    """Metrics for every distinct observed score t used as threshold (flag score >= t)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    group_end = np.r_[np.nonzero(s_sorted[1:] != s_sorted[:-1])[0], len(s) - 1]
    positives, n = int(y.sum()), len(y)
    flagged = group_end + 1
    tp = tp[group_end]
    return pd.DataFrame({
        "threshold": s_sorted[group_end], "n_flagged": flagged, "prop_flagged": flagged / n,
        "tp": tp, "fp": flagged - tp, "fn": positives - tp,
        "precision": tp / flagged, "recall": tp / positives, "f1": 2 * tp / (flagged + positives),
    })


def select_threshold(sweep: pd.DataFrame, rule: str, min_precision: float | None = None) -> float | None:
    """``max_f1``: highest F1. ``min_precision``: highest recall with precision >= ``min_precision``.
    Ties go to the higher threshold (fewer students flagged). Returns None if no threshold qualifies."""
    if rule == "max_f1":
        candidates = sweep
        best = candidates["f1"].max()
        chosen = candidates[candidates["f1"] == best]
    elif rule == "min_precision":
        candidates = sweep[sweep["precision"] >= min_precision]
        if candidates.empty:
            return None
        chosen = candidates[candidates["recall"] == candidates["recall"].max()]
    else:
        raise ValueError(f"Unknown rule {rule!r}")
    return float(chosen["threshold"].max())


def cross_validated_threshold(oof: pd.DataFrame, rule: str, precision_multiple: float | None = None) -> pd.DataFrame:
    """Choose the threshold on the other four folds' OOF scores, apply it to the held-out fold.

    Reduces the optimism of choosing and evaluating a threshold on the same rows. It is not fully
    nested: the models that scored the other folds were trained partly on the evaluated fold.
    ``precision_multiple`` sets the precision floor as a multiple of the selection rows' prevalence.
    """
    rows = []
    for fold in sorted(oof["fold"].unique()):
        select, evaluate = oof[oof["fold"] != fold], oof[oof["fold"] == fold]
        floor = precision_multiple * select["y_true"].mean() if precision_multiple else None
        t = select_threshold(threshold_sweep(select["y_true"], select["score"]), rule, floor)
        if t is None:
            rows.append({"fold": int(fold), "threshold": np.nan})
            continue
        rows.append({"fold": int(fold), "threshold": t,
                     **threshold_metrics(evaluate["y_true"], evaluate["score"], t, inclusive=True)})
    return pd.DataFrame(rows)


def summarise_folds(per_fold: pd.DataFrame, metrics: list[str], by=("configuration", "model")) -> pd.DataFrame:
    """Mean, sample standard deviation (ddof=1), min and max across folds, plus undefined-fold counts."""
    rows = []
    for keys, group in per_fold.groupby(list(by), sort=False):
        row = dict(zip(by, keys))
        for m in metrics:
            values = group[m].astype(float)
            row[f"{m}_mean"] = values.mean()
            row[f"{m}_std"] = values.std(ddof=1)
            row[f"{m}_min"] = values.min()
            row[f"{m}_max"] = values.max()
            row[f"{m}_undefined_folds"] = int(values.isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)
