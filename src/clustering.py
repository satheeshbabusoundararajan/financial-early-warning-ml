"""Phase 6: K-Means segmentation of development students and post-hoc cluster profiling.

Clusters are built from a small set of academic-progress, prior-attainment and family-background
features only. Debtor status, the original outcome, tuition and scholarship status, classifier
scores, macro indicators and protected demographics never enter the clustering matrix; they are
used afterwards, and only to *describe* clusters whose number and assignments are already fixed
(``select_k`` sees internal metrics only; ``profile_clusters`` requires that frozen selection).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

from src.associations import wilson_interval
from src.data_loader import ROW_ID, TARGET
from src.features import (
    ACADEMIC_COLUMNS, ATTENDANCE, CLUSTERING_FEATURES, MACRO, SCHOLARSHIP, TUITION, academic_record_missing_mask,
    clustering_frame, cu,
)
from src.preprocessing import build_clustering_preprocessor

AGE = "Age at enrollment"
PRIMARY_FEATURES = [f for f in CLUSTERING_FEATURES if f != AGE]
WITH_AGE_FEATURES = list(CLUSTERING_FEATURES)
PROTECTED_NOT_CLUSTERED = ["Gender", "International", "Marital Status", "Educational special needs", "Nacionality"]
FORBIDDEN = {TARGET, "Target", TUITION, SCHOLARSHIP, *MACRO, *PROTECTED_NOT_CLUSTERED}
FEATURE_GROUPS = {
    "completion_rate_1st_sem": "academic progress", "completion_rate_2nd_sem": "academic progress",
    "Admission grade": "prior attainment", "Previous qualification (grade)": "prior attainment",
    AGE: "demographic (sensitivity only)", "Displaced": "living situation", ATTENDANCE: "study mode",
    "mother_higher_education": "family background", "father_higher_education": "family background",
}
KMEANS = {"n_init": 20, "max_iter": 500, "algorithm": "lloyd"}


def clustering_matrix(df: pd.DataFrame, features: list[str] = PRIMARY_FEATURES) -> pd.DataFrame:
    """Clustering features (original units, NaN where a completion rate is undefined), indexed by row_id."""
    bad = set(features) & FORBIDDEN
    if bad:
        raise ValueError(f"Features not allowed in the clustering matrix: {sorted(bad)}")
    frame = clustering_frame(df)[features]
    frame.index = df[ROW_ID].to_numpy()
    return frame


def fit_matrix(frame: pd.DataFrame):
    """Median imputation + standardisation fitted on the given (development) rows; returns (pipeline, Z)."""
    pre = build_clustering_preprocessor()
    Z = pre.fit_transform(frame)
    return pre, Z.to_numpy()


def fit_kmeans(Z: np.ndarray, k: int, random_state: int = 42, n_init: int = KMEANS["n_init"]) -> KMeans:
    return KMeans(n_clusters=k, n_init=n_init, max_iter=KMEANS["max_iter"], algorithm=KMEANS["algorithm"],
                  random_state=random_state).fit(Z)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Deterministic cluster ids: 0 = largest cluster (ties by original label)."""
    counts = pd.Series(labels).value_counts()
    order = sorted(counts.index, key=lambda c: (-counts[c], c))
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[c] for c in labels])


def k_metrics(Z: np.ndarray, k_values, random_state: int = 42) -> pd.DataFrame:
    """Internal metrics per K: inertia, silhouette, Davies-Bouldin, sizes."""
    rows = []
    for k in k_values:
        km = fit_kmeans(Z, k, random_state)
        sizes = np.bincount(km.labels_, minlength=k)
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(silhouette_score(Z, km.labels_)),
                     "davies_bouldin": float(davies_bouldin_score(Z, km.labels_)),
                     "sizes": "/".join(str(s) for s in sorted(sizes, reverse=True)),
                     "min_size": int(sizes.min()), "min_share": float(sizes.min() / len(Z)), "n_iter": int(km.n_iter_)})
    return pd.DataFrame(rows)


def _pairwise_ari(label_sets) -> list[float]:
    return [adjusted_rand_score(a, b) for a, b in itertools.combinations(label_sets, 2)]


def initialization_stability(Z: np.ndarray, k: int, seeds, n_init: int = KMEANS["n_init"]) -> dict:
    """Pairwise ARI between refits that differ only in their random initialisation."""
    labels = [fit_kmeans(Z, k, s, n_init).labels_ for s in seeds]
    ari = _pairwise_ari(labels)
    return {"k": k, "n_init": n_init, "refits": len(labels), "ari_mean": float(np.mean(ari)), "ari_min": float(np.min(ari))}


def subsample_stability(Z: np.ndarray, k: int, reference: np.ndarray, reps: int = 10, fraction: float = 0.8,
                        seed: int = 100) -> dict:
    """Fit on random subsamples, assign every row to the subsample centroids, compare with the full fit.

    Measures sensitivity to which development students are present; it is not evidence of
    generalisation to a different student population.
    """
    ari = []
    for i in range(reps):
        rng = np.random.default_rng(seed + i)
        idx = rng.choice(len(Z), size=int(fraction * len(Z)), replace=False)
        km = fit_kmeans(Z[idx], k, 42)
        ari.append(adjusted_rand_score(reference, km.predict(Z)))
    return {"k": k, "reps": reps, "fraction": fraction, "ari_mean": float(np.mean(ari)), "ari_min": float(np.min(ari))}


def select_k(metrics: pd.DataFrame, min_share=0.05, min_init_ari=0.90, min_subsample_ari=0.80, max_k=6,
             tolerance=0.01) -> dict:
    """Predeclared K rule on internal metrics and stability only (no outcome information is accepted)."""
    required = {"k", "silhouette", "min_share", "init_ari_mean", "subsample_ari_mean"}
    if not required <= set(metrics.columns):
        raise ValueError(f"metrics must contain {sorted(required)}")
    if {TARGET, "debtor_rate"} & set(metrics.columns):
        raise ValueError("K selection must not see outcome information")
    m = metrics.copy()
    m["eligible"] = ((m["min_share"] >= min_share) & (m["init_ari_mean"] >= min_init_ari)
                     & (m["subsample_ari_mean"] >= min_subsample_ari) & (m["k"] <= max_k))
    eligible = m[m["eligible"]].sort_values("k")
    if eligible.empty:
        raise ValueError("No K satisfies the predeclared rule")
    best = eligible.loc[eligible["silhouette"].idxmax()]
    chosen = eligible[eligible["silhouette"] >= best["silhouette"] - tolerance].iloc[0]
    return {"selected_k": int(chosen["k"]), "best_silhouette_k": int(best["k"]),
            "eligible_k": eligible["k"].astype(int).tolist(),
            "rule": {"min_share": min_share, "min_init_ari": min_init_ari, "min_subsample_ari": min_subsample_ari,
                     "max_k": max_k, "silhouette_tolerance": tolerance}}


def feature_separation(Z: np.ndarray, labels: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Share of each standardised feature's variance explained by cluster membership (between-cluster SS / total SS)."""
    rows = []
    for j, f in enumerate(features):
        x = Z[:, j]
        between = sum((labels == c).sum() * (x[labels == c].mean() - x.mean()) ** 2 for c in np.unique(labels))
        rows.append({"feature": f, "group": FEATURE_GROUPS.get(f, ""), "r2_between_clusters": float(between / ((x - x.mean()) ** 2).sum())})
    return pd.DataFrame(rows).sort_values("r2_between_clusters", ascending=False).reset_index(drop=True)


def descriptive_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Interpretable per-student descriptors in original units (academic values NaN for missing records)."""
    missing = academic_record_missing_mask(df).to_numpy()
    out = pd.DataFrame({ROW_ID: df[ROW_ID].to_numpy()})
    cf = clustering_frame(df)
    for c in WITH_AGE_FEATURES:
        out[c] = cf[c].to_numpy()
    for s in ("1st", "2nd"):
        approved = df[cu(s, "approved")].astype(float).to_numpy()
        out[f"approved_units_{s}"] = np.where(missing, np.nan, approved)
        out[f"enrolled_units_{s}"] = np.where(missing, np.nan, df[cu(s, "enrolled")].astype(float))
        out[f"grade_{s}_if_defined"] = np.where(missing | (approved == 0), np.nan, df[cu(s, "grade")])
        out[f"no_units_approved_{s}"] = np.where(missing, np.nan, (approved == 0).astype(float))
    out["academic_record_missing"] = missing.astype(float)
    out["evening_attendance"] = (df[ATTENDANCE] == 0).astype(float).to_numpy()
    out["female"] = (df["Gender"] == 0).astype(float).to_numpy()
    out["international"] = df["International"].astype(float).to_numpy()
    out["scholarship_holder"] = df[SCHOLARSHIP].astype(float).to_numpy()
    out[TARGET] = df[TARGET].to_numpy()
    assert set(ACADEMIC_COLUMNS) <= set(df.columns)
    return out


MEDIANS = ["completion_rate_1st_sem", "completion_rate_2nd_sem", "approved_units_1st", "approved_units_2nd",
           "enrolled_units_1st", "grade_1st_if_defined", "grade_2nd_if_defined", "Admission grade",
           "Previous qualification (grade)", AGE]
SHARES = ["no_units_approved_2nd", "academic_record_missing", "Displaced", "evening_attendance",
          "mother_higher_education", "father_higher_education", "scholarship_holder", "female", "international"]


def profile_clusters(descriptors: pd.DataFrame, labels: np.ndarray, selection: dict) -> pd.DataFrame:
    """Post-selection profile per cluster (plus 'All'); debtor rates with Wilson 95% intervals.

    Requires the frozen K selection so that outcome summaries are produced only for an already
    fixed clustering.
    """
    if "selected_k" not in selection or len(np.unique(labels)) != selection["selected_k"]:
        raise ValueError("Profile only a clustering whose K has been selected and frozen")
    if len(labels) != len(descriptors):
        raise ValueError("Exactly one cluster label per development row is required")
    frame = descriptors.assign(cluster=labels)
    rows = []
    for name, g in [*((str(c), frame[frame.cluster == c]) for c in sorted(frame.cluster.unique())), ("All", frame)]:
        debtors = int(g[TARGET].sum())
        lo, hi = wilson_interval(debtors, len(g))
        row = {"cluster": name, "n": int(len(g)), "share_of_development": len(g) / len(frame)}
        row.update({f"median_{c}": g[c].median() for c in MEDIANS})
        row["n_with_grade_2nd"] = int(g["grade_2nd_if_defined"].notna().sum())
        row.update({f"pct_{c}": 100 * g[c].mean() for c in SHARES})
        row.update({"debtors": debtors, "debtor_rate": debtors / len(g), "debtor_rate_ci_low": lo, "debtor_rate_ci_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)
