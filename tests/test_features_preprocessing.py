"""Phase 2 tests: feature configurations, academic missingness, engineered features and pipelines."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src import preprocessing as P
from src.data_dictionary import load_data_dictionary
from src.data_loader import PROJECT_ROOT, RAW_DIR, RAW_FILENAME, load_dataset, sha256_of
from src.splits import SPLIT_FILE, get_partition, load_split

DICTIONARY = load_data_dictionary()
CONFIGS = F.primary_configs(DICTIONARY)
SENSITIVITY = F.sensitivity_configs(DICTIONARY)
needs_data = pytest.mark.skipif(not ((RAW_DIR / RAW_FILENAME).exists() and SPLIT_FILE.exists()),
                                reason="dataset or frozen split missing")


@pytest.fixture(scope="module")
def train():
    return get_partition(load_dataset(), load_split(), "train")


def academic_row(**overrides) -> dict:
    """A consistent student record: 6 units enrolled and evaluated, 5 approved, grade 13."""
    row = {}
    for s in F.SEMESTERS:
        row.update({F.cu(s, "credited"): 0, F.cu(s, "enrolled"): 6, F.cu(s, "evaluations"): 6,
                    F.cu(s, "approved"): 5, F.cu(s, "grade"): 13.0, F.cu(s, "without evaluations"): 0})
    row.update(overrides)
    return row


def build(rows: list[dict], missingness="aware") -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    builder = F.AcademicFeatureBuilder(tuple(F.ACADEMIC_COLUMNS), academic=True, engineered=True,
                                       missingness=missingness)
    return builder.fit(frame).transform(frame)


# --- Configurations and manifest -----------------------------------------------------------------

def test_candidate_counts_match_review_decision():
    assert {k: len(v) for k, v in F.candidate_feature_sets(DICTIONARY).items()} == {"A": 32, "B": 31, "C": 18}


@pytest.mark.parametrize("cfg", list(CONFIGS.values()) + list(SENSITIVITY.values()), ids=lambda c: c.name)
def test_target_and_outcome_never_included(cfg):
    assert "Debtor" not in cfg.output_columns and "Target" not in cfg.output_columns


def test_a_and_b_differ_only_by_tuition():
    a, b = CONFIGS["A"], CONFIGS["B"]
    assert [c for c in a.output_columns if c != F.TUITION] == b.output_columns
    assert (a.academic, a.engineered, a.missingness) == (b.academic, b.engineered, b.missingness)


def test_configuration_c_has_only_enrollment_time_features():
    c = CONFIGS["C"]
    availability = dict(zip(DICTIONARY["feature"], DICTIONARY["availability"]))
    assert not c.academic and not c.engineered
    assert all(availability[f] == "enrollment" for f in c.output_columns)
    forbidden = set(F.ACADEMIC_COLUMNS) | set(F.INDICATORS) | set(F.ENGINEERED) | set(F.MACRO) | {F.TUITION, F.SCHOLARSHIP}
    assert forbidden.isdisjoint(c.output_columns)


def test_redundant_and_macro_features_excluded_from_primary_configs():
    for cfg in CONFIGS.values():
        assert F.ATTENDANCE not in cfg.output_columns and F.NATIONALITY not in cfg.output_columns
        assert set(F.MACRO).isdisjoint(cfg.output_columns)
    assert set(F.MACRO) <= set(SENSITIVITY["S1_B_with_macro"].output_columns)


def test_manifest_is_complete_and_justified():
    manifest = F.feature_manifest(DICTIONARY)
    assert set(DICTIONARY["feature"]) | set(F.INDICATORS) | set(F.ENGINEERED) <= set(manifest["feature"])
    for name, cfg in CONFIGS.items():
        assert set(manifest.loc[manifest[f"in_{name}"], "feature"]) == set(cfg.output_columns)
    raw = manifest[manifest["origin"] == "raw"]
    excluded_somewhere = raw[~(raw["in_A"] & raw["in_B"] & raw["in_C"])]
    assert (excluded_somewhere["exclusion_reason"].str.len() > 0).all()
    derived = manifest[manifest["origin"] == "derived"]
    assert (derived["depends_on"].str.len() > 0).all()


def test_persisted_manifest_matches_code():
    persisted = pd.read_csv(PROJECT_ROOT / "configs" / "feature_manifest.csv", keep_default_na=False)
    current = F.feature_manifest(DICTIONARY).astype(str)
    assert persisted.astype(str).equals(current)


# --- Academic missingness and engineered features ------------------------------------------------

def test_all_zero_record_becomes_missing_with_indicator():
    zero = {c: 0 for c in F.ACADEMIC_COLUMNS}
    out = build([academic_row(), zero])
    assert out.loc[1, F.ACADEMIC_COLUMNS].isna().all()
    assert out.loc[1, F.RECORD_MISSING] == 1 and out.loc[0, F.RECORD_MISSING] == 0
    assert out.loc[1, F.ENGINEERED].isna().all()


def test_original_mode_keeps_raw_zeros_and_adds_no_indicators():
    zero = {c: 0 for c in F.ACADEMIC_COLUMNS}
    out = build([zero], missingness="original")
    assert (out[F.ACADEMIC_COLUMNS] == 0).all(axis=None)
    assert set(F.INDICATORS).isdisjoint(out.columns)


def test_legitimate_zeros_preserved():
    row = academic_row(**{F.cu("2nd", "approved"): 0, F.cu("2nd", "grade"): 0.0,
                          F.cu("1st", "credited"): 0})
    out = build([row]).iloc[0]
    assert out[F.cu("2nd", "approved")] == 0 and out[F.cu("1st", "credited")] == 0
    assert out[F.COMPLETION_RATE["2nd"]] == 0.0
    assert out[F.RECORD_MISSING] == 0


def test_undefined_grade_is_missing_with_indicator():
    row = academic_row(**{F.cu("2nd", "approved"): 0, F.cu("2nd", "grade"): 0.0})
    out = build([row]).iloc[0]
    assert np.isnan(out[F.cu("2nd", "grade")]) and out[F.GRADE_DEFINED["2nd"]] == 0
    assert out[F.cu("1st", "grade")] == 13.0 and out[F.GRADE_DEFINED["1st"]] == 1
    assert np.isnan(out[F.GRADE_CHANGE])


def test_zero_denominator_gives_nan_not_inf():
    row = academic_row(**{F.cu("2nd", "enrolled"): 0, F.cu("2nd", "approved"): 0, F.cu("2nd", "evaluations"): 0,
                          F.cu("2nd", "grade"): 0.0, F.cu("2nd", "credited"): 3})
    out = build([row]).iloc[0]
    assert np.isnan(out[F.COMPLETION_RATE["2nd"]]) and np.isnan(out[F.COMPLETION_CHANGE])
    assert not np.isinf(out[F.ENGINEERED].astype(float)).any()


def test_inconsistent_semester_marks_ratio_undefined():
    row = academic_row(**{F.cu("2nd", "without evaluations"): 8, F.cu("2nd", "enrolled"): 5,
                          F.cu("2nd", "approved"): 0, F.cu("2nd", "grade"): 0.0})
    out = build([row]).iloc[0]
    assert np.isnan(out[F.COMPLETION_RATE["2nd"]])
    assert out[F.cu("2nd", "without evaluations")] == 8  # observation preserved


def test_completion_rate_and_changes_values():
    row = academic_row(**{F.cu("1st", "approved"): 3, F.cu("1st", "grade"): 11.0})
    out = build([row]).iloc[0]
    assert out[F.COMPLETION_RATE["1st"]] == pytest.approx(0.5)
    assert out[F.COMPLETION_RATE["2nd"]] == pytest.approx(5 / 6)
    assert out[F.COMPLETION_CHANGE] == pytest.approx(5 / 6 - 0.5)
    assert out[F.GRADE_CHANGE] == pytest.approx(2.0)


def test_builder_does_not_mutate_input():
    frame = pd.DataFrame([{c: 0 for c in F.ACADEMIC_COLUMNS}])
    before = frame.copy()
    F.AcademicFeatureBuilder(tuple(F.ACADEMIC_COLUMNS)).fit(frame).transform(frame)
    pd.testing.assert_frame_equal(frame, before)


# --- Pipelines on real training data -------------------------------------------------------------

@needs_data
def test_missingness_rule_on_real_data_uses_academic_fields_only(train):
    mask = F.academic_record_missing_mask(train)
    assert mask.sum() == 156 and set(train.loc[mask, "Course"]) == {171}


@needs_data
@pytest.mark.parametrize("name", list(CONFIGS) + list(SENSITIVITY))
def test_no_nan_or_inf_after_preprocessing(train, name):
    cfg = {**CONFIGS, **SENSITIVITY}[name]
    X = P.build_preprocessor(cfg, DICTIONARY).fit(train).transform(train)
    values = X.to_numpy(dtype=float)
    assert not np.isnan(values).any() and not np.isinf(values).any()


@needs_data
def test_feature_names_are_deterministic_and_match_persisted(train):
    first = P.build_preprocessor(CONFIGS["B"], DICTIONARY).fit(train).get_feature_names_out()
    second = P.build_preprocessor(CONFIGS["B"], DICTIONARY).fit(train).get_feature_names_out()
    assert list(first) == list(second)
    persisted = (PROJECT_ROOT / "outputs/metrics/phase2/transformed_feature_names_B.txt").read_text().split("\n")
    assert list(first) == [n for n in persisted if n]


@needs_data
def test_dimensions_consistent_across_row_subsets(train):
    pipe = P.build_preprocessor(CONFIGS["A"], DICTIONARY).fit(train)
    assert pipe.transform(train.head(5)).shape[1] == pipe.transform(train.tail(50)).shape[1] == 106


@needs_data
def test_unknown_categories_are_handled(train):
    pipe = P.build_preprocessor(CONFIGS["C"], DICTIONARY).fit(train)
    odd = train.head(2).copy()
    odd["Course"] = 99999
    odd["Application mode"] = 777
    X = pipe.transform(odd)
    course_cols = [c for c in X.columns if c.startswith("Course_")]
    assert X.shape[1] == pipe.transform(train.head(2)).shape[1]
    assert (X[course_cols].sum(axis=1) <= 1).all()


@needs_data
def test_preprocessor_fitted_on_training_rows_only(train):
    pipe = P.build_preprocessor(CONFIGS["B"], DICTIONARY).fit(train)
    scaler = pipe.named_steps["columns"].named_transformers_["numeric"].named_steps["scale"]
    assert int(scaler.n_samples_seen_ if np.ndim(scaler.n_samples_seen_) == 0 else scaler.n_samples_seen_[0]) == len(train)


def test_no_code_unseals_the_test_partition():
    """Only the protocol-guarded Phase 7 runner may open the test partition (exactly once)."""
    allowed = {"splits.py", "run_phase7_final_evaluation.py"}
    offenders = []
    for folder in ("src", "scripts"):
        for path in (PROJECT_ROOT / folder).glob("*.py"):
            if path.name not in allowed and "confirm_test_access=True" in path.read_text():
                offenders.append(path.name)
    assert offenders == []
    runner = (PROJECT_ROOT / "scripts" / "run_phase7_final_evaluation.py").read_text()
    assert runner.count("confirm_test_access=True") == 1
    assert runner.index("FE.verify_inputs(") < runner.index("confirm_test_access=True")


@needs_data
def test_frozen_split_checksum_matches_raw_file():
    assert load_split()["dataset_sha256"] == sha256_of(RAW_DIR / RAW_FILENAME)


@needs_data
def test_smotenc_stages_are_consistent(train):
    pre, categorical, post = P.build_smotenc_stages(CONFIGS["B"], DICTIONARY)
    Z = pre.fit(train).transform(train)
    groups = P.column_groups(CONFIGS["B"], DICTIONARY)
    assert list(Z.columns[: len(categorical)]) == categorical == groups["nominal"] + groups["binary"]
    nominal_codes = Z[groups["nominal"]].to_numpy()
    assert np.equal(nominal_codes, np.round(nominal_codes)).all()  # integer codes, not dummies
    full = P.build_preprocessor(CONFIGS["B"], DICTIONARY).fit(train).transform(train)
    assert post.fit(Z).transform(Z).shape == full.shape


@needs_data
def test_clustering_features(train):
    frame = F.clustering_frame(train)
    assert list(frame.columns) == F.CLUSTERING_FEATURES
    assert {"Debtor", "Target", F.TUITION, F.SCHOLARSHIP}.isdisjoint(frame.columns)
    X = P.build_clustering_preprocessor().fit(frame).transform(frame)
    assert not X.isna().any(axis=None)
    assert np.allclose(X.mean(), 0, atol=1e-9) and np.allclose(X.std(ddof=0), 1, atol=1e-9)
