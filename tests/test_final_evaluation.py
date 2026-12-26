"""Phase 7 tests: protocol conformity, evaluation mechanics and (after the single evaluation) artefact integrity."""

import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from src import clustering as CL
from src import evaluation as E
from src import final_evaluation as FE
from src.data_dictionary import load_data_dictionary
from src.data_loader import PROJECT_ROOT, RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset
from src.features import SENSITIVE_DEMOGRAPHICS
from src.splits import SPLIT_FILE, get_partition, load_split
from tests.conftest import (
    needs_case_artefacts,
    needs_dev_cluster_assignments,
    needs_final_models,
    needs_test_cluster_assignments,
    needs_test_predictions,
)

OUT = PROJECT_ROOT / "outputs" / "final_evaluation"
MODELS = PROJECT_ROOT / "outputs" / "models" / "final"
MANIFEST = OUT / "evaluation_manifest.json"
needs_data = pytest.mark.skipif(not ((RAW_DIR / RAW_FILENAME).exists() and SPLIT_FILE.exists()),
                                reason="dataset or frozen split missing")
evaluated = pytest.mark.skipif(not MANIFEST.exists(), reason="final evaluation not yet run")


@pytest.fixture(scope="module")
def protocol():
    return FE.load_protocol()


@pytest.fixture(scope="module")
def dictionary():
    return load_data_dictionary()


# --- Protocol conformity (valid before and after the evaluation) ------------------------------------

def test_models_built_from_protocol_match_frozen_specifications(protocol, dictionary):
    assert set(protocol["models"]) == {"B_LR", "C_LR", "B_RF", "C_GB", "A_LR", "Dummy", "CS_LR"}
    for mid, spec in protocol["models"].items():
        assert FE.spec_mismatches(FE.build_model(spec, dictionary), spec) == [], mid
    assert protocol["models"]["B_LR"]["params"] == {"C": 0.1, "class_weight": "balanced"}
    assert protocol["models"]["C_LR"]["params"] == {"C": 0.3, "class_weight": None}
    assert protocol["models"]["CS_LR"]["params"] == protocol["models"]["C_LR"]["params"]


def test_cs_configuration_is_c_minus_the_five_s2_attributes(protocol, dictionary):
    c, cs = FE.config_for("C", dictionary), FE.config_for("C-S", dictionary)
    assert set(c.raw_features) - set(cs.raw_features) == set(SENSITIVE_DEMOGRAPHICS)
    assert list(cs.raw_features) == protocol["features"]["configurations"]["C-S"]["raw_features"]


@needs_data
def test_protocol_checksums_and_partitions(protocol):
    split = load_split()
    assert all(FE.verify_inputs(protocol, split).values())
    assert set(split["train_row_ids"]).isdisjoint(split["test_row_ids"])
    assert E.top_k_size(885, 0.20) == protocol["policies"]["primary"]["k_test"] == 177
    assert E.top_k_size(885, 0.10) == protocol["policies"]["secondary"]["k_test"] == 88


# --- Mechanics on synthetic data -------------------------------------------------------------------

def test_policy_metrics_counts_and_tie_rule():
    ids = np.arange(20)
    y = np.array([1, 0] * 10)
    s = np.r_[np.linspace(1, 0.5, 10), np.full(10, 0.1)]
    m, selected = FE.policy_metrics(ids, y, s, 0.2)
    assert m["k"] == selected.sum() == 4 and m["tp"] + m["fp"] + m["fn"] + m["tn"] == 20
    assert m["tp"] == 2 and m["lift"] == pytest.approx(0.5 / 0.5)
    flat, sel = FE.policy_metrics(ids, y, np.zeros(20), 0.2)   # all tied: ascending row_id wins
    assert sel[:4].all() and not sel[4:].any()
    assert flat["tie_averaged_precision"] == pytest.approx(0.5)


def test_bootstrap_is_deterministic():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    scores = {"a": rng.random(200), "b": rng.random(200)}
    b1 = FE.bootstrap(y, scores, np.arange(200), 20, 42)
    b2 = FE.bootstrap(y, scores, np.arange(200), 20, 42)
    pd.testing.assert_frame_equal(b1, b2)


def test_subgroup_denominators():
    groups = pd.DataFrame({"G": ["a"] * 6 + ["b"] * 4})
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    sel = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    out = FE.subgroup_metrics(groups, y, sel, "m").set_index("level")
    assert out.loc["a", "precision"] == pytest.approx(0.5) and out.loc["a", "recall_tpr"] == pytest.approx(0.5)
    assert out.loc["a", "false_positive_rate"] == pytest.approx(0.25)
    assert np.isnan(out.loc["b", "recall_tpr"]) and "undefined_recall_tpr" in out.loc["b", "flags"]
    assert out["n"].sum() == 10 and out["n_selected"].sum() == 3


def test_case_selection_takes_lower_median_eligible_row():
    frame = pd.DataFrame({ROW_ID: range(6), "y_true": [1, 1, 1, 0, 0, 1], "score": [0.9, 0.8, 0.7, 0.6, 0.2, 0.1],
                          "selected": [True, True, True, True, False, False],
                          "ineligible": ["", "", "bad", "", "", ""]})
    chosen, excluded = FE.select_cases(frame)
    assert chosen["TP"][ROW_ID] == 1          # eligible TP scores 0.8, 0.9 -> lower median 0.8
    assert chosen["FN"][ROW_ID] == 5 and chosen["FP"][ROW_ID] == 3
    assert excluded[ROW_ID].tolist() == [2]


# --- Artefacts of the single evaluation ------------------------------------------------------------

@pytest.fixture(scope="module")
def test_rows():
    return get_partition(load_dataset(), load_split(), "test", confirm_test_access=True)


@evaluated
@needs_data
@needs_final_models
def test_final_fits_used_exactly_the_development_rows(protocol):
    fits = pd.read_csv(OUT / "final_fit_records.csv").set_index("model")
    assert (fits["fit_rows"] == 3539).all() and (fits["fit_positives"] == 402).all()
    assert (fits.loc[["B_LR", "C_LR", "A_LR", "CS_LR"], "scaler_n_samples_seen"] == 3539).all()
    assert fits["imputer_medians_match_fold"].all() and fits["onehot_categories_match_fold"].all()
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["protocol_file_sha256"] == FE.file_sha256(FE.PROTOCOL_FILE)
    for mid in protocol["models"]:
        assert FE.file_sha256(MODELS / f"{mid}.joblib") == manifest["model_artefacts_sha256"][mid]


@evaluated
@needs_data
@needs_final_models
@needs_test_predictions
def test_predictions_map_to_test_rows_and_reproduce(protocol, dictionary, test_rows):
    pred = pd.read_csv(OUT / "test_predictions.csv")
    split = load_split()
    for mid, spec in protocol["models"].items():
        p = pred[pred.model == mid].set_index(ROW_ID)
        assert p.index.is_unique and set(p.index) == set(split["test_row_ids"])
        assert not set(p.index) & set(split["train_row_ids"])
        assert p["selected_top20"].sum() == 177 and p["selected_top10"].sum() == 88
        assert (p.loc[test_rows[ROW_ID], "y_true"].to_numpy() == test_rows[TARGET].to_numpy()).all()
        saved = joblib.load(MODELS / f"{mid}.joblib")
        rescored = FE.positive_class_scores(saved, test_rows)
        assert np.allclose(rescored, p.loc[test_rows[ROW_ID], "score"].to_numpy(), atol=1e-12)


@evaluated
@needs_data
@needs_test_predictions
def test_refit_from_protocol_reproduces_test_scores(protocol, dictionary, test_rows):
    dev = get_partition(load_dataset(), load_split(), "train")
    pred = pd.read_csv(OUT / "test_predictions.csv")
    for mid in ("B_LR", "C_LR", "C_GB", "CS_LR"):
        pipe, _ = FE.fit_final(FE.build_model(protocol["models"][mid], dictionary), dev)
        saved = pred[pred.model == mid].set_index(ROW_ID).loc[test_rows[ROW_ID], "score"].to_numpy()
        assert np.allclose(FE.positive_class_scores(pipe, test_rows), saved, atol=1e-9), mid


@evaluated
def test_confusion_matrices_sum_to_test_size():
    for name in ("test_policy_metrics", "test_metrics_default_threshold"):
        t = pd.read_csv(OUT / f"{name}.csv")
        assert ((t["tp"] + t["fp"] + t["fn"] + t["tn"]) == 885).all()
        assert ((t["tp"] + t["fn"]) == 101).all()
    pol = pd.read_csv(OUT / "test_policy_metrics.csv")
    assert set(pol.loc[pol.policy == "top_20", "k"]) == {177} and set(pol.loc[pol.policy == "top_10", "k"]) == {88}


@evaluated
@needs_data
@needs_test_predictions
def test_subgroup_counts_and_denominators(protocol, test_rows):
    sub = pd.read_csv(OUT / "subgroup_metrics_top20.csv")
    pred = pd.read_csv(OUT / "test_predictions.csv")
    groups = FE.subgroup_frame(test_rows)
    for mid in protocol["subgroups"]["models"]:
        s = sub[sub.model == mid]
        for attr, g in s.groupby("attribute"):
            assert g["n"].sum() == 885 and g["positives"].sum() == 101 and g["n_selected"].sum() == 177
        p = pred[pred.model == mid].set_index(ROW_ID).loc[test_rows[ROW_ID]]
        recomputed = FE.subgroup_metrics(groups, p["y_true"].to_numpy(), p["selected_top20"].astype(bool).to_numpy(), mid)
        assert np.allclose(recomputed["tp"], s["tp"]) and np.allclose(recomputed["fp"], s["fp"])
        ok = s["n_selected"] > 0
        assert np.allclose(s.loc[ok, "precision"], s.loc[ok, "tp"] / s.loc[ok, "n_selected"])


@evaluated
@needs_case_artefacts
@needs_test_predictions
def test_case_explanations_reconstruct_scores():
    cases = pd.read_csv(OUT / "case_summaries.csv").dropna(subset=["score"])
    contrib = pd.read_csv(OUT / "case_contributions.csv")
    pred = pd.read_csv(OUT / "test_predictions.csv")
    assert len(cases) == 6
    for _, c in cases.iterrows():
        total = contrib.loc[contrib.case_id == c.case_id, "contribution"].sum()
        assert total == pytest.approx(c.decision_score, abs=1e-9)
        assert expit(total) == pytest.approx(c.score, abs=1e-12)
        saved = pred[(pred.model == c.model) & (pred[ROW_ID] == c[ROW_ID])].iloc[0]
        assert saved["score"] == pytest.approx(c.score, abs=1e-12) and logit(saved["score"]) == pytest.approx(total, abs=1e-6)


@evaluated
@needs_data
@needs_final_models
@needs_dev_cluster_assignments
@needs_test_cluster_assignments
def test_cluster_assignments_from_frozen_development_model(test_rows):
    bundle = joblib.load(MODELS / "clustering_k4.joblib")
    pre, km, mapping = bundle["preprocessor"], bundle["kmeans"], bundle["label_map"]
    assert int(pre.named_steps["scale"].n_samples_seen_) == 3539
    dev = get_partition(load_dataset(), load_split(), "train")
    dev_labels = [mapping[c] for c in km.predict(pre.transform(CL.clustering_matrix(dev)).to_numpy())]
    phase6 = pd.read_csv(PROJECT_ROOT / "outputs" / "metrics" / "phase6" / "cluster_assignments_dev.csv")
    assert dev_labels == phase6["cluster"].tolist()
    test_labels = [mapping[c] for c in km.predict(pre.transform(CL.clustering_matrix(test_rows)).to_numpy())]
    saved = pd.read_csv(OUT / "test_cluster_assignments.csv")
    assert saved[ROW_ID].tolist() == test_rows[ROW_ID].tolist() and saved["cluster"].tolist() == test_labels


@evaluated
def test_rerun_guard_refuses_second_evaluation():
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_phase7_final_evaluation.py")],
                            cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and "already performed" in result.stderr
    verification = json.loads((OUT / "verification_rerun.json").read_text())
    assert verification["all_identical"] is True
