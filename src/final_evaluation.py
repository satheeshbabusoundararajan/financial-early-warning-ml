"""Phase 7: final fit on all development rows and the single held-out evaluation, as frozen in
``configs/final_evaluation_protocol.yaml``.

Everything here is protocol-driven: models are built from the protocol's specifications and checked
against them, policies use the established ranking/tie rule, and the bootstrap, subgroup and
case-study procedures follow the predeclared settings. Scores are risk scores, not probabilities.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from src import evaluation as E
from src.associations import wilson_interval
from src.classification import fold_preprocessing_audit, positive_class_scores
from src.data_loader import EXPECTED_SHA256, PROJECT_ROOT, ROW_ID, TARGET
from src.explainability import explain_row
from src.features import FeatureConfig, academic_record_missing_mask, cu, primary_configs, sensitivity_configs
from src.imbalance import build_strategy_pipeline
from src.splits import SPLIT_FILE

PROTOCOL_FILE = PROJECT_ROOT / "configs" / "final_evaluation_protocol.yaml"
AGE_BINS = [0, 19, 22, 29, 200]
AGE_LABELS = ["17-19", "20-22", "23-29", "30+"]


def load_protocol(path: Path = PROTOCOL_FILE) -> dict:
    return yaml.safe_load(path.read_text())


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha256(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(int(i) for i in ids)).encode()).hexdigest()


def verify_inputs(protocol: dict, split: dict) -> dict:
    """Checksums and partition identity against the frozen protocol; raise on any mismatch."""
    p = protocol["split"]
    checks = {
        "dataset_sha256": protocol["dataset"]["sha256"] == EXPECTED_SHA256 == split["dataset_sha256"],
        "split_file_sha256": file_sha256(SPLIT_FILE) == p["file_sha256"],
        "development_ids": ids_sha256(split["train_row_ids"]) == p["development"]["row_ids_sha256"],
        "test_ids": ids_sha256(split["test_row_ids"]) == p["test"]["row_ids_sha256"],
        "development_counts": (len(split["train_row_ids"]) == p["development"]["n"]
                               and split["class_distribution"]["train"]["counts"]["1"] == p["development"]["positives"]),
        "test_counts": (len(split["test_row_ids"]) == p["test"]["n"]
                        and split["class_distribution"]["test"]["counts"]["1"] == p["test"]["positives"]),
        "no_overlap": set(split["train_row_ids"]).isdisjoint(split["test_row_ids"]),
        "feature_manifest_sha256": file_sha256(PROJECT_ROOT / "configs" / "feature_manifest.csv")
        == protocol["features"]["feature_manifest_sha256"],
    }
    if not all(checks.values()):
        raise ValueError(f"Protocol input checks failed: {[k for k, v in checks.items() if not v]}")
    return checks


# --- Models ----------------------------------------------------------------------------------------

def config_for(name: str, dictionary: pd.DataFrame) -> FeatureConfig:
    if name == "C-S":
        return sensitivity_configs(dictionary)["S2_C_without_sensitive"]
    return primary_configs(dictionary)[name]


def build_model(spec: dict, dictionary: pd.DataFrame):
    """Phase 4 'none'-strategy pipeline with the protocol parameters (as ``explainability.tuned_template``)."""
    pipe = build_strategy_pipeline(spec["model"], config_for(spec["configuration"], dictionary), dictionary, "none")
    return pipe.set_params(**{f"model__{k}": v for k, v in spec["params"].items()})


def spec_mismatches(pipe, spec: dict) -> list[str]:
    """Estimator parameters that differ from the protocol's ``params`` and ``fixed`` settings."""
    actual = pipe.named_steps["model"].get_params()
    return [f"{k}: {actual.get(k)!r} != {v!r}" for k, v in {**spec["params"], **spec["fixed"]}.items()
            if actual.get(k) != v]


def fit_final(template, development: pd.DataFrame) -> tuple[object, dict]:
    """Fresh clone fitted on every development row; returns (pipeline, fit record)."""
    pipe = clone(template).fit(development, development[TARGET])
    audit = fold_preprocessing_audit(pipe, development)
    return pipe, {"fit_rows": int(len(development)), "fit_positives": int(development[TARGET].sum()), **audit}


# --- Metrics ---------------------------------------------------------------------------------------

def ranks(row_ids, score) -> np.ndarray:
    """1 = highest score; ties by ascending row_id (the selection order of ``top_k_selection``)."""
    frame = pd.DataFrame({"row_id": np.asarray(row_ids), "score": np.asarray(score, dtype=float)})
    order = frame.sort_values(["score", "row_id"], ascending=[False, True]).index
    out = np.empty(len(frame), dtype=int)
    out[order] = np.arange(1, len(frame) + 1)
    return out


def wilson(k: float, n: float) -> tuple[float, float]:
    return wilson_interval(int(k), int(n)) if n > 0 else (float("nan"), float("nan"))


def default_threshold_metrics(y, score) -> dict:
    m = E.threshold_metrics(y, score)
    m["false_positive_rate"] = E._safe_ratio(m["fp"], m["fp"] + m["tn"])
    return m


def policy_metrics(row_ids, y, score, capacity: float) -> dict:
    """Deterministic integer outreach result plus separately labelled tie-averaged values."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    ids = np.asarray(row_ids)
    chosen = set(E.top_k_selection(ids, s, capacity).tolist())
    selected = np.array([r in chosen for r in ids])
    k, positives = int(selected.sum()), int(y.sum())
    tp = int((selected & (y == 1)).sum())
    fp, fn = k - tp, positives - tp
    tn = len(y) - k - fn
    boundary = float(np.sort(s)[::-1][k - 1])
    precision, recall = tp / k, E._safe_ratio(tp, positives)
    expected = E.top_k_metrics(y, s, capacity)
    p_lo, p_hi = wilson(tp, k)
    r_lo, r_hi = wilson(tp, positives)
    return {
        "capacity": capacity, "n": len(y), "positives": positives, "prevalence": positives / len(y),
        "k": k, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision_at_k": precision, "precision_wilson_low": p_lo, "precision_wilson_high": p_hi,
        "recall_at_k": recall, "recall_wilson_low": r_lo, "recall_wilson_high": r_hi,
        "f1": 2 * tp / (k + positives), "lift": precision / (positives / len(y)),
        "boundary_score": boundary, "n_tied_at_boundary": int((s == boundary).sum()),
        "tie_averaged_expected_tp": expected["expected_tp"], "tie_averaged_precision": expected["precision_at_k"],
        "tie_averaged_recall": expected["recall_at_k"], "tie_averaged_lift": expected["lift"],
    }, selected


def _top_k_tp(y, s, r, k) -> int:
    order = np.lexsort((np.arange(len(s)), r, -s))  # score desc, row_id asc, then resample position
    return int(y[order[:k]].sum())


def bootstrap(y, scores: dict[str, np.ndarray], row_ids, resamples: int, seed: int,
              capacities=(0.10, 0.20)) -> pd.DataFrame:
    """Per-resample metrics (models frozen); ranking and K recomputed inside every resample."""
    y = np.asarray(y).astype(int)
    r = np.asarray(row_ids)
    n = len(y)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(resamples):
        idx = rng.integers(0, n, n)
        yb, rb = y[idx], r[idx]
        if yb.min() == yb.max():
            rows.append({"resample": b, "model": None, "degenerate": True})
            continue
        prevalence = yb.mean()
        for name, s in scores.items():
            sb = np.asarray(s, dtype=float)[idx]
            row = {"resample": b, "model": name, "degenerate": False,
                   "average_precision": average_precision_score(yb, sb), "roc_auc": roc_auc_score(yb, sb)}
            for cap in capacities:
                k = E.top_k_size(n, cap)
                tp = _top_k_tp(yb, sb, rb, k)
                tag = int(round(cap * 100))
                row[f"precision_at_{tag}"] = tp / k
                row[f"recall_at_{tag}"] = tp / yb.sum()
                row[f"lift_at_{tag}"] = (tp / k) / prevalence
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_intervals(boot: pd.DataFrame, point: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Percentile 95% intervals per model and metric; ``point`` is indexed by model."""
    valid = boot[~boot["degenerate"]]
    rows = []
    for (model, g) in valid.groupby("model", sort=False):
        for m in metrics:
            rows.append({"model": model, "metric": m, "estimate": float(point.loc[model, m]),
                         "ci_low": float(np.percentile(g[m], 2.5)), "ci_high": float(np.percentile(g[m], 97.5)),
                         "bootstrap_mean": float(g[m].mean()), "valid_resamples": int(len(g)),
                         "degenerate_resamples": int(boot.loc[boot["degenerate"], "resample"].nunique())})
    return pd.DataFrame(rows)


def paired_differences(boot: pd.DataFrame, point: pd.DataFrame, pairs, metrics: list[str]) -> pd.DataFrame:
    valid = boot[~boot["degenerate"]].set_index(["resample", "model"])
    rows = []
    for a, b in pairs:
        for m in metrics:
            diff = (valid.xs(a, level="model")[m] - valid.xs(b, level="model")[m]).to_numpy()
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append({"model_a": a, "model_b": b, "metric": m,
                         "difference": float(point.loc[a, m] - point.loc[b, m]),
                         "ci_low": float(lo), "ci_high": float(hi),
                         "share_resamples_a_greater": float((diff > 0).mean()),
                         "interval_excludes_zero": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# --- Subgroups -------------------------------------------------------------------------------------

def subgroup_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Protocol subgroup level of every row (one column per attribute)."""
    return pd.DataFrame({
        "Gender": df["Gender"].map({1: "male", 0: "female"}).to_numpy(),
        "Age band": pd.cut(df["Age at enrollment"], AGE_BINS, labels=AGE_LABELS).astype(str).to_numpy(),
        "International": df["International"].map({0: "no", 1: "yes"}).to_numpy(),
        "Marital status (grouped)": np.where(df["Marital Status"] == 1, "single (code 1)", "other codes"),
        "Educational special needs": df["Educational special needs"].map({0: "no", 1: "yes"}).to_numpy(),
        "Displaced": df["Displaced"].map({0: "no", 1: "yes"}).to_numpy(),
    })


def subgroup_metrics(groups: pd.DataFrame, y, selected, model: str) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    sel = np.asarray(selected).astype(bool)
    rows = []
    for attr in groups.columns:
        for level in sorted(groups[attr].unique()):
            m = (groups[attr] == level).to_numpy()
            n, pos = int(m.sum()), int(y[m].sum())
            neg, ns = n - pos, int(sel[m].sum())
            tp = int((sel & m & (y == 1)).sum())
            fp, fn = ns - tp, pos - tp
            tn = neg - fp
            row = {"model": model, "attribute": attr, "level": level, "n": n, "positives": pos, "negatives": neg,
                   "prevalence": pos / n, "n_selected": ns, "selection_rate": ns / n,
                   "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "precision": E._safe_ratio(tp, ns), "recall_tpr": E._safe_ratio(tp, pos),
                   "false_positive_rate": E._safe_ratio(fp, neg), "false_negative_rate": E._safe_ratio(fn, pos)}
            for name, (k, d) in {"prevalence": (pos, n), "selection_rate": (ns, n), "precision": (tp, ns),
                                 "recall_tpr": (tp, pos), "false_positive_rate": (fp, neg),
                                 "false_negative_rate": (fn, pos)}.items():
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = wilson(k, d)
            flags = [f for f, bad in (("small_n", n < 30), ("few_positives", pos < 10), ("few_negatives", neg < 10),
                                      ("few_selected", ns < 10)) if bad]
            flags += [f"undefined_{k}" for k in ("precision", "recall_tpr", "false_positive_rate") if np.isnan(row[k])]
            row["flags"] = ";".join(flags) or "none"
            rows.append(row)
    return pd.DataFrame(rows)


# --- Case studies ----------------------------------------------------------------------------------

def case_eligibility(df: pd.DataFrame) -> pd.Series:
    """Empty string for eligible rows, otherwise the failed data-quality checks."""
    reasons = pd.Series([""] * len(df), index=df.index, dtype=object)

    def add(mask, text):
        reasons[mask] = reasons[mask].map(lambda r: f"{r};{text}" if r else text)

    add(academic_record_missing_mask(df).to_numpy(), "academic record missing")
    for s in ("1st", "2nd"):
        approved = df[cu(s, "approved")]
        add((approved > df[cu(s, "enrolled")]).to_numpy(), f"approved > enrolled ({s})")
        add((df[cu(s, "credited")] > approved).to_numpy(), f"credited > approved ({s})")
        add(((approved > 0) & (df[cu(s, "grade")] <= 0)).to_numpy(), f"approved > 0 but grade 0 ({s})")
    return reasons


def select_cases(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """``frame`` has row_id, y_true, score, selected, ineligible. Returns ({category: row or None}, excluded log)."""
    categories = {"TP": frame["selected"] & (frame["y_true"] == 1),
                  "FN": ~frame["selected"] & (frame["y_true"] == 1),
                  "FP": frame["selected"] & (frame["y_true"] == 0)}
    chosen, excluded = {}, []
    for cat, mask in categories.items():
        members = frame[mask]
        excluded.append(members[members["ineligible"] != ""].assign(category=cat))
        eligible = members[members["ineligible"] == ""].sort_values(["score", ROW_ID])
        chosen[cat] = None if eligible.empty else eligible.iloc[(len(eligible) - 1) // 2]
    return chosen, pd.concat(excluded, ignore_index=True)


def case_decomposition(pipe, row: pd.DataFrame, withheld: set[str]) -> pd.DataFrame:
    """Exact log-odds decomposition by builder column; values withheld for sensitive attributes."""
    parts = explain_row(pipe, row)
    built = pipe.named_steps["preprocess"].named_steps["academic"].transform(row).iloc[0]
    parts["value"] = [("" if src == "(intercept)" else "withheld (sensitive)" if src in withheld else built.get(src))
                      for src in parts["source"]]
    decision = float(pipe.decision_function(row)[0])
    score = float(positive_class_scores(pipe, row)[0])
    if not (np.isclose(parts["contribution"].sum(), decision, atol=1e-9) and np.isclose(expit(decision), score)):
        raise AssertionError("Decomposition does not reconstruct the score")
    return parts


def size_relabel_map(labels: np.ndarray) -> dict[int, int]:
    """K-Means label -> Phase 6 id (0 = largest development cluster, ties by original label)."""
    counts = pd.Series(labels).value_counts()
    order = sorted(counts.index, key=lambda c: (-counts[c], c))
    return {int(old): new for new, old in enumerate(order)}
