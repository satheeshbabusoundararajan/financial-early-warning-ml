"""Phase 6: K-Means segmentation of the development partition and post-hoc profiling.

Usage:  .venv/bin/python scripts/run_phase6_clustering.py

Order of operations (enforced by the code): build the clustering matrix (no outcome, financial or
protected attributes) -> internal metrics and stability for K = 2..10 -> apply the predeclared K
rule and write selection.json -> only then profile clusters, including observed debtor rates.
Development rows only; the 885 test rows stay sealed. Design: configs/experiment.yaml -> phase6.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import yaml  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import clustering as CL  # noqa: E402
from src import evaluation as E  # noqa: E402
from src.data_loader import PROJECT_ROOT, RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset, sha256_of  # noqa: E402
from src.splits import get_partition, load_split, verify_split  # noqa: E402

METRICS = PROJECT_ROOT / "outputs" / "metrics" / "phase6"
FIGURES = PROJECT_ROOT / "outputs" / "figures" / "phase6"
PROTECTED = ["outputs/metrics/phase3", "outputs/metrics/phase4", "outputs/metrics/phase5",
             "outputs/predictions/phase3_oof_predictions.csv", "outputs/predictions/phase4_oof_predictions.csv"]
CFG = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment.yaml").read_text())["phase6"]
K_VALUES = list(range(CFG["kmeans"]["k_range"][0], CFG["kmeans"]["k_range"][1] + 1))
SEED = CFG["kmeans"]["random_state"]
PRIMARY_MODELS = {"B": "tuning|B|logistic_regression|tuned", "C": "tuning|C|logistic_regression|tuned"}

sns.set_theme(style="whitegrid", context="notebook")


def to_json(obj, name):
    (METRICS / name).write_text(json.dumps(obj, indent=2, default=str))


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=PROJECT_ROOT).stdout.strip()


def verify(df, split, dev):
    try:
        get_partition(df, split, "test")
        sealed = False
    except PermissionError:
        sealed = True
    result = {"raw_checksum": sha256_of(RAW_DIR / RAW_FILENAME), "split_integrity": verify_split(split, df),
              "test_partition_sealed": sealed, "development_rows": int(len(dev)),
              "earlier_outputs_unchanged_vs_git": git("status", "--porcelain", "--", *PROTECTED) == "",
              "git_commit_at_run": git("rev-parse", "--short", "HEAD")}
    assert sealed and result["earlier_outputs_unchanged_vs_git"], result
    return result


# --- Selection (no outcome information) ------------------------------------------------------------

def metrics_and_stability(Z):
    metrics = CL.k_metrics(Z, K_VALUES, SEED)
    stab = []
    for k in K_VALUES:
        ref = CL.fit_kmeans(Z, k, SEED).labels_
        init = CL.initialization_stability(Z, k, range(1, 11))
        single = CL.initialization_stability(Z, k, range(1, 11), n_init=1)
        sub = CL.subsample_stability(Z, k, ref, reps=10, fraction=0.8, seed=100)
        stab.append({"k": k, "init_ari_mean": init["ari_mean"], "init_ari_min": init["ari_min"],
                     "single_start_ari_mean": single["ari_mean"], "single_start_ari_min": single["ari_min"],
                     "subsample_ari_mean": sub["ari_mean"], "subsample_ari_min": sub["ari_min"]})
    return metrics.merge(pd.DataFrame(stab), on="k")


def distance_influence(frame, Z, features):
    corr = pd.DataFrame(Z, columns=features).corr(method="pearson")
    rows = []
    n_feat = len(features)
    for j, f in enumerate(features):
        x = frame[f]
        binary = set(x.dropna().unique()) <= {0, 1}
        p = x.mean() if binary else np.nan
        rows.append({"feature": f, "group": CL.FEATURE_GROUPS[f], "type": "binary" if binary else "continuous",
                     "original_sd": float(x.std()), "missing_imputed": int(x.isna().sum()),
                     "prevalence_if_binary": p,
                     "standardised_gap_between_binary_values": float(1 / np.sqrt(p * (1 - p))) if binary else np.nan,
                     "variance_after_scaling": float(Z[:, j].var()),
                     "share_of_expected_squared_distance": 1 / n_feat,
                     "max_abs_correlation_with_other_feature": float(corr[f].drop(f).abs().max())})
    out = pd.DataFrame(rows)
    groups = out.groupby("group")["share_of_expected_squared_distance"].sum().rename("group_share").reset_index()
    return out, groups, corr


def run_primary(dev, descriptors):
    frame = CL.clustering_matrix(dev, CL.PRIMARY_FEATURES)
    pre, Z = CL.fit_matrix(frame)
    scaler = pre.named_steps["scale"]
    assert int(scaler.n_samples_seen_) == len(dev) and frame.index.tolist() == dev[ROW_ID].tolist()
    infl, groups, corr = distance_influence(frame, Z, CL.PRIMARY_FEATURES)
    infl.to_csv(METRICS / "distance_influence.csv", index=False)
    groups.to_csv(METRICS / "distance_influence_by_group.csv", index=False)
    corr.to_csv(METRICS / "clustering_feature_correlations.csv")

    metrics = metrics_and_stability(Z)
    metrics.to_csv(METRICS / "k_selection_metrics.csv", index=False)
    selection = CL.select_k(metrics, min_share=0.05, min_init_ari=0.90, min_subsample_ari=0.80, max_k=6)
    selection["features"] = CL.PRIMARY_FEATURES
    selection["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    selection["outcome_information_used"] = False
    to_json(selection, "k_selection.json")          # written before any profiling or debtor summary
    k = selection["selected_k"]
    km = CL.fit_kmeans(Z, k, SEED)
    labels = CL.relabel_by_size(km.labels_)
    return frame, pre, Z, metrics, selection, labels


# --- Post-selection analyses ----------------------------------------------------------------------

def centroids_original_units(pre, Z, labels, features):
    centers = np.vstack([Z[labels == c].mean(axis=0) for c in np.unique(labels)])
    original = pre.named_steps["scale"].inverse_transform(centers)
    return pd.DataFrame(original, columns=features).assign(cluster=np.unique(labels)), pd.DataFrame(centers, columns=features)


def oof_scores_by_cluster(assign):
    oof = pd.read_csv(PROJECT_ROOT / "outputs" / "predictions" / "phase4_oof_predictions.csv")
    rows = []
    for cfg, eid in PRIMARY_MODELS.items():
        o = oof[oof.experiment_id == eid][[ROW_ID, "score"]]
        selected = set(E.top_k_selection(o[ROW_ID], o["score"], 0.20))
        m = assign.merge(o, on=ROW_ID)
        m["selected_top20"] = m[ROW_ID].isin(selected)
        for c, g in m.groupby("cluster"):
            rows.append({"model": f"{cfg} Logistic Regression (primary)", "cluster": c, "n": len(g),
                         "median_oof_score": g["score"].median(), "mean_oof_score": g["score"].mean(),
                         "top20_selection_rate": g["selected_top20"].mean()})
    return pd.DataFrame(rows)


def sensitivity_runs(dev, descriptors, primary_labels, k, selection):
    out, profiles = [], []
    # Demographic sensitivity: original Phase 2 nine features (with age).
    frame = CL.clustering_matrix(dev, CL.WITH_AGE_FEATURES)
    _, Z = CL.fit_matrix(frame)
    m = metrics_and_stability(Z)
    m.to_csv(METRICS / "sensitivity_with_age_k_metrics.csv", index=False)
    own = CL.select_k(m)
    lab = CL.relabel_by_size(CL.fit_kmeans(Z, k, SEED).labels_)
    out.append({"run": "with_age (9 features)", "fit_rows": len(dev), "k": k, "own_rule_selected_k": own["selected_k"],
                "silhouette_at_k": float(m.loc[m.k == k, "silhouette"].iloc[0]),
                "ari_vs_primary_all_rows": adjusted_rand_score(primary_labels, lab)})
    profiles.append(CL.profile_clusters(descriptors, lab, selection).assign(run="with_age"))
    # Structural-missingness sensitivity: fit on rows with an academic record only, assign everyone.
    missing = descriptors["academic_record_missing"].to_numpy() == 1
    frame_all = CL.clustering_matrix(dev, CL.PRIMARY_FEATURES)
    pre = CL.build_clustering_preprocessor().fit(frame_all[~missing])
    Zp = pre.transform(frame_all[~missing]).to_numpy()
    km = CL.fit_kmeans(Zp, k, SEED)
    lab_all = CL.relabel_by_size(km.predict(pre.transform(frame_all).to_numpy()))
    from sklearn.metrics import silhouette_score
    out.append({"run": "present_records_only (fit on 3,383; missing records assigned)", "fit_rows": int((~missing).sum()),
                "k": k, "own_rule_selected_k": None, "silhouette_at_k": float(silhouette_score(Zp, km.labels_)),
                "ari_vs_primary_all_rows": adjusted_rand_score(primary_labels, lab_all),
                "ari_vs_primary_present_rows": adjusted_rand_score(primary_labels[~missing], lab_all[~missing])})
    profiles.append(CL.profile_clusters(descriptors, lab_all, selection).assign(run="present_records_only"))
    return pd.DataFrame(out), pd.concat(profiles, ignore_index=True)


# --- Figures -----------------------------------------------------------------------------------------

def figures(metrics, selection, labels, Z, profile, cent_std, sep, oof_by_cluster, names):
    k = selection["selected_k"]
    mark = dict(color="#c44e52", ls="--", lw=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(metrics.k, metrics.silhouette, "o-", label="silhouette (higher = better)")
    ax2 = ax.twinx()
    ax2.plot(metrics.k, metrics.davies_bouldin, "s--", color="#55a868", label="Davies–Bouldin (lower = better)")
    ax.axvline(k, **mark)
    ax.set_xlabel("K"); ax.set_ylabel("Silhouette"); ax2.set_ylabel("Davies–Bouldin")
    ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Internal metrics vs K (selected K = {k}, dashed)", fontsize=10)
    save(fig, "fig01_silhouette_db_vs_k.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(metrics.k, metrics.inertia, "o-")
    ax.axvline(k, **mark)
    ax.set_xlabel("K"); ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_title("Inertia vs K (elbow plot)", fontsize=10)
    save(fig, "fig02_inertia_vs_k.png")

    sizes = pd.Series(labels).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([names[c] for c in sizes.index], sizes.values, color="#4c72b0")
    for i, v in enumerate(sizes.values):
        ax.text(i, v, f"{v}\n({100 * v / len(labels):.1f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Development students"); ax.set_title(f"Cluster sizes (K = {k})", fontsize=10)
    ax.tick_params(axis="x", labelsize=7, rotation=15)
    ax.set_ylim(0, sizes.max() * 1.2)
    save(fig, "fig03_cluster_sizes.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(metrics.k, metrics.init_ari_mean, "o-", label="random initialisation, n_init=20 (mean ARI)")
    ax.plot(metrics.k, metrics.single_start_ari_mean, "^-", label="single initialisation, n_init=1 (mean ARI)")
    ax.plot(metrics.k, metrics.subsample_ari_mean, "s-", label="80% subsamples vs full fit (mean ARI)")
    ax.axhline(0.9, color="grey", lw=0.8, ls=":"); ax.axhline(0.8, color="grey", lw=0.8, ls=":")
    ax.axvline(k, **mark)
    ax.set_ylim(0, 1.05); ax.set_xlabel("K"); ax.set_ylabel("Adjusted Rand index")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Stability of assignments (same development students; not generalisation)", fontsize=10)
    save(fig, "fig04_stability_vs_k.png")

    pca = PCA(n_components=2, random_state=SEED).fit(Z)
    P = pca.transform(Z)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for c in np.unique(labels):
        ax.scatter(P[labels == c, 0], P[labels == c, 1], s=6, alpha=0.5, label=names[c])
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}% of variance)"); ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f}% of variance)")
    ax.set_title(f"2-D PCA projection of the {Z.shape[1]}-feature clustering space ({100 * ev.sum():.1f}% of variance)\n"
                 "a projection only: overlap or separation here is not a test of cluster quality", fontsize=9)
    ax.legend(fontsize=7, markerscale=3)
    save(fig, "fig05_pca_projection.png")

    fig, ax = plt.subplots(figsize=(9, 0.5 * k + 2.5))
    show = cent_std.copy()
    show.index = [names[c] for c in range(k)]
    sns.heatmap(show, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "centroid (SD units)"})
    ax.set_xticklabels([c.replace("_", " ") for c in show.columns], rotation=30, ha="right", fontsize=8)
    ax.set_title("Cluster centroids in standardised units (clustering features only)", fontsize=10)
    save(fig, "fig06_cluster_profile_heatmap.png")

    p = profile[profile.cluster != "All"].reset_index(drop=True)
    overall = profile[profile.cluster == "All"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(p))
    ax.bar(x, p.debtor_rate, color="#8172b2", alpha=0.85)
    ax.errorbar(x, p.debtor_rate, yerr=[p.debtor_rate - p.debtor_rate_ci_low, p.debtor_rate_ci_high - p.debtor_rate],
                fmt="none", color="black", capsize=4)
    for i, r in p.iterrows():
        ax.text(i, r.debtor_rate_ci_high + 0.005, f"{r.debtors}/{r.n}", ha="center", fontsize=8)
    ax.axhline(overall.debtor_rate, color="grey", ls="--", lw=1, label=f"development overall {overall.debtor_rate:.3f}")
    ax.set_xticks(x, [names[int(c)] for c in p.cluster], fontsize=7, rotation=15)
    ax.set_ylabel("Observed debtor rate (Wilson 95% CI)")
    ax.set_title("Observed debtor rate by cluster (computed after K was fixed)", fontsize=10)
    ax.legend(fontsize=8)
    save(fig, "fig07_debtor_rate_by_cluster.png")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh([s.replace("_", " ") for s in sep.feature[::-1]], sep.r2_between_clusters[::-1], color="#64b5cd")
    ax.set_xlabel("Share of feature variance explained by cluster membership (R²)")
    ax.set_title("Which features separate the clusters", fontsize=10)
    save(fig, "fig08_feature_separation.png")
    return {"pca_explained_variance_ratio": [float(v) for v in ev]}


def main():
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    split, df = load_split(), load_dataset()
    dev = get_partition(df, split, "train")
    to_json(verify(df, split, dev), "verification.json")
    descriptors = CL.descriptive_frame(dev)

    frame, pre, Z, metrics, selection, labels = run_primary(dev, descriptors)
    k = selection["selected_k"]
    print(f"Selected K = {k} (eligible {selection['eligible_k']})")

    # ---- everything below happens after the K selection was written ----
    names = {int(c): f"Cluster {c}" for c in range(k)}
    names.update({int(c): f"{c}: {n}" for c, n in (CFG.get("cluster_names") or {}).items()})
    assign = pd.DataFrame({ROW_ID: dev[ROW_ID].to_numpy(), "cluster": labels,
                           "academic_record_missing": descriptors["academic_record_missing"].astype(int)})
    assign.to_csv(METRICS / "cluster_assignments_dev.csv", index=False)
    cent_orig, cent_std = centroids_original_units(pre, Z, labels, CL.PRIMARY_FEATURES)
    cent_orig.to_csv(METRICS / "centroids_original_units.csv", index=False)
    cent_std.to_csv(METRICS / "centroids_standardised.csv", index=False)
    sep = CL.feature_separation(Z, labels, CL.PRIMARY_FEATURES)
    sep.to_csv(METRICS / "feature_separation.csv", index=False)
    missing_tab = pd.crosstab(assign.cluster, assign.academic_record_missing, margins=True)
    missing_tab.to_csv(METRICS / "cluster_vs_missing_record.csv")

    profile = CL.profile_clusters(descriptors, labels, selection)
    profile["name"] = profile["cluster"].map(lambda c: names.get(int(c), c) if c != "All" else "All")
    profile.to_csv(METRICS / "cluster_profiles.csv", index=False)
    oof_by_cluster = oof_scores_by_cluster(assign)
    oof_by_cluster.to_csv(METRICS / "oof_scores_by_cluster.csv", index=False)
    sens, sens_profiles = sensitivity_runs(dev, descriptors, labels, k, selection)
    sens.to_csv(METRICS / "sensitivity_runs.csv", index=False)
    sens_profiles.to_csv(METRICS / "sensitivity_profiles.csv", index=False)
    extra = figures(metrics, selection, labels, Z, profile, cent_std, sep, oof_by_cluster, names)
    to_json({"selected_k": k, "n_rows": len(dev), **extra, "runtime_seconds": round(time.perf_counter() - t0, 1)},
            "run_summary.json")
    print(f"Done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
