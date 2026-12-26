"""Phase 6 tests: clustering matrix exclusions, development-only fitting, determinism, metrics, profiles."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import davies_bouldin_score, silhouette_score

from src import clustering as CL
from src.data_loader import PROJECT_ROOT, RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset
from src.features import MACRO, SCHOLARSHIP, TUITION
from src.splits import SPLIT_FILE, get_partition, load_split
from tests.conftest import needs_dev_cluster_assignments

M6 = PROJECT_ROOT / "outputs" / "metrics" / "phase6"
needs_data = pytest.mark.skipif(not ((RAW_DIR / RAW_FILENAME).exists() and SPLIT_FILE.exists()),
                                reason="dataset or frozen split missing")


@pytest.fixture(scope="module")
def dev():
    return get_partition(load_dataset(), load_split(), "train")


def _blobs():
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
    return X


# --- Feature configuration -------------------------------------------------------------------------

def test_primary_features_exclude_outcomes_proxies_and_protected_attributes():
    banned = {TARGET, "Target", TUITION, SCHOLARSHIP, *MACRO, "Gender", "International", "Marital Status",
              "Educational special needs", CL.AGE}
    assert not set(CL.PRIMARY_FEATURES) & banned
    assert len(CL.PRIMARY_FEATURES) == 8 and set(CL.WITH_AGE_FEATURES) - set(CL.PRIMARY_FEATURES) == {CL.AGE}


@needs_data
def test_clustering_matrix_rejects_forbidden_columns(dev):
    for bad in (TARGET, TUITION, SCHOLARSHIP, "Gender"):
        with pytest.raises(ValueError):
            CL.clustering_matrix(dev, [*CL.PRIMARY_FEATURES, bad])
    frame = CL.clustering_matrix(dev)
    assert list(frame.columns) == CL.PRIMARY_FEATURES
    assert frame.index.tolist() == dev[ROW_ID].tolist()


@needs_data
def test_preprocessing_fitted_on_development_rows_only(dev):
    frame = CL.clustering_matrix(dev)
    pre, Z = CL.fit_matrix(frame)
    assert int(pre.named_steps["scale"].n_samples_seen_) == len(dev) == 3539
    assert np.allclose(pre.named_steps["impute"].statistics_, frame.median().to_numpy())
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9) and not np.isnan(Z).any()


@needs_data
def test_test_partition_still_sealed():
    with pytest.raises(PermissionError):
        get_partition(load_dataset(), load_split(), "test")


# --- K-Means and metrics ---------------------------------------------------------------------------

def test_kmeans_is_deterministic_for_a_seed():
    X = _blobs()
    a, b = CL.fit_kmeans(X, 3, 42).labels_, CL.fit_kmeans(X, 3, 42).labels_
    assert np.array_equal(a, b)


def test_k_metrics_match_definitions():
    X = _blobs()
    m = CL.k_metrics(X, [2, 3], 42).set_index("k")
    km = CL.fit_kmeans(X, 3, 42)
    centers = km.cluster_centers_[km.labels_]
    assert m.loc[3, "inertia"] == pytest.approx(((X - centers) ** 2).sum())
    assert m.loc[3, "silhouette"] == pytest.approx(silhouette_score(X, km.labels_))
    assert m.loc[3, "davies_bouldin"] == pytest.approx(davies_bouldin_score(X, km.labels_))
    assert sum(int(s) for s in m.loc[3, "sizes"].split("/")) == len(X)
    assert m.loc[3, "silhouette"] > m.loc[2, "silhouette"]  # three true blobs


def test_stability_measures_on_clear_structure():
    X = _blobs()
    assert CL.initialization_stability(X, 3, range(1, 4))["ari_mean"] == pytest.approx(1.0)
    ref = CL.fit_kmeans(X, 3, 42).labels_
    assert CL.subsample_stability(X, 3, ref, reps=3)["ari_mean"] > 0.95


def test_relabel_by_size_orders_clusters():
    labels = CL.relabel_by_size(np.array([5, 5, 2, 2, 2, 9]))
    assert labels.tolist() == [1, 1, 0, 0, 0, 2]


def test_select_k_uses_internal_metrics_only():
    metrics = pd.DataFrame({"k": [2, 3, 4, 5], "silhouette": [0.30, 0.335, 0.34, 0.40],
                            "min_share": [0.3, 0.2, 0.1, 0.01], "init_ari_mean": [1, 1, 1, 1],
                            "subsample_ari_mean": [1, 1, 1, 1]})
    sel = CL.select_k(metrics)
    assert sel["eligible_k"] == [2, 3, 4]          # K = 5 fails the minimum cluster share
    assert sel["best_silhouette_k"] == 4 and sel["selected_k"] == 3   # smaller K within 0.01
    with pytest.raises(ValueError):
        CL.select_k(metrics.assign(debtor_rate=0.1))


# --- Profiles ------------------------------------------------------------------------------------

def _descriptors(n=40, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({c: rng.random(n) for c in CL.MEDIANS})
    for c in CL.SHARES:
        frame[c] = rng.integers(0, 2, n).astype(float)
    frame[TARGET] = rng.integers(0, 2, n)
    return frame


def test_profiles_require_frozen_selection_and_sum_correctly():
    desc = _descriptors()
    labels = np.repeat([0, 1, 2, 3], 10)
    with pytest.raises(ValueError):
        CL.profile_clusters(desc, labels, {})
    with pytest.raises(ValueError):
        CL.profile_clusters(desc, labels, {"selected_k": 3})
    prof = CL.profile_clusters(desc, labels, {"selected_k": 4}).set_index("cluster")
    clusters = prof.drop(index="All")
    assert clusters["n"].sum() == prof.loc["All", "n"] == 40
    assert clusters["debtors"].sum() == prof.loc["All", "debtors"] == desc[TARGET].sum()
    assert (clusters["debtor_rate_ci_low"] <= clusters["debtor_rate"]).all()
    assert (clusters["debtor_rate"] <= clusters["debtor_rate_ci_high"]).all()


@needs_data
@needs_dev_cluster_assignments
def test_saved_outputs_one_assignment_per_row_and_selection_first(dev):
    assign = pd.read_csv(M6 / "cluster_assignments_dev.csv")
    assert len(assign) == len(dev) and assign[ROW_ID].is_unique
    assert set(assign[ROW_ID]) == set(dev[ROW_ID])
    assert TARGET not in assign.columns
    selection = json.loads((M6 / "k_selection.json").read_text())
    assert selection["outcome_information_used"] is False
    assert assign["cluster"].nunique() == selection["selected_k"]
    profiles = pd.read_csv(M6 / "cluster_profiles.csv")
    assert profiles.loc[profiles.cluster != "All", "n"].sum() == len(dev)
    assert (M6 / "k_selection.json").stat().st_mtime <= (M6 / "cluster_profiles.csv").stat().st_mtime
