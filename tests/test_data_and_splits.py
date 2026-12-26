"""Integrity tests for the dataset, data dictionary and frozen split.

Tests that need the downloaded dataset are skipped if it is absent; run
``python scripts/run_phase1_eda.py`` first.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_dictionary import MEASUREMENT_TYPES, load_data_dictionary, proposed_feature_sets
from src.data_loader import RAW_DIR, RAW_FILENAME, ROW_ID, TARGET, load_dataset, verify_checksum
from src.data_validation import duplicate_summary
from src.splits import SPLIT_FILE, create_frozen_split, get_partition, load_split, train_fold_ids, verify_split

needs_data = pytest.mark.skipif(not (RAW_DIR / RAW_FILENAME).exists(), reason="dataset not downloaded")
needs_split = pytest.mark.skipif(not SPLIT_FILE.exists(), reason="frozen split not created")


@pytest.fixture(scope="module")
def df():
    return load_dataset()


@pytest.fixture(scope="module")
def split():
    return load_split()


def test_checksum_mismatch_raises(tmp_path):
    bogus = tmp_path / "data.csv"
    bogus.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_checksum(bogus)


@needs_data
def test_dataset_shape_and_row_id(df):
    assert df.shape == (4424, 38)
    assert df[ROW_ID].tolist() == list(range(4424))
    assert set(df[TARGET].unique()) == {0, 1}


@needs_data
def test_no_identical_rows(df):
    assert duplicate_summary(df) == {
        "identical_all_columns": 0,
        "identical_excluding_outcome": 0,
        "identical_excluding_outcome_and_target": 0,
    }


def test_data_dictionary_is_well_formed():
    d = load_data_dictionary()
    assert d["feature"].is_unique
    assert set(d["measurement_type"]) <= MEASUREMENT_TYPES
    assert d.loc[d["feature"] == "Debtor", "role"].item() == "target"
    assert d.loc[d["feature"] == "Target", "role"].item() == "excluded_outcome"
    assert d["sensitivity"].notna().all() and d["availability"].notna().all()


@needs_data
def test_data_dictionary_covers_every_column(df):
    assert set(load_data_dictionary()["feature"]) == set(df.columns) - {ROW_ID}


def test_proposed_configurations_respect_leakage_rules():
    d = load_data_dictionary().set_index("feature")
    configs = proposed_feature_sets(d.reset_index())
    a, b, c = (set(configs[k]) for k in ("A_diagnostic", "B_leakage_reduced", "C_enrollment_time"))
    assert c < b < a
    for cols in (a, b, c):
        assert "Debtor" not in cols and "Target" not in cols
    assert "Tuition fees up to date" in a and "Tuition fees up to date" not in b
    assert not any(col.startswith("Curricular units") for col in c)
    assert d.loc[list(c), "availability"].isin({"enrollment", "enrollment_cohort"}).all()


@needs_data
@needs_split
def test_persisted_split_integrity(df, split):
    checks = verify_split(split, df)
    assert all(checks.values())
    assert len(split["train_row_ids"]) == 3539 and len(split["test_row_ids"]) == 885


@needs_data
@needs_split
def test_split_is_reproducible_from_seed(df, split):
    recreated = create_frozen_split(df)
    assert recreated["train_row_ids"] == split["train_row_ids"]
    assert recreated["test_row_ids"] == split["test_row_ids"]
    assert recreated["train_fold_assignment"] == split["train_fold_assignment"]


@needs_data
@needs_split
def test_stratification_preserves_prevalence(split):
    dist = split["class_distribution"]
    full = dist["full"]["positive_rate"]
    for part in [dist["train"], dist["test"], *dist["folds"].values()]:
        assert abs(part["positive_rate"] - full) < 0.005


@needs_split
def test_folds_partition_training_rows_only(split):
    folds = train_fold_ids(split)
    assert set(folds.index).isdisjoint(split["test_row_ids"])
    sizes = folds.value_counts()
    assert sizes.max() - sizes.min() <= 1


@needs_data
@needs_split
def test_test_partition_is_sealed(df, split):
    with pytest.raises(PermissionError):
        get_partition(df, split, "test")
    train = get_partition(df, split, "train")
    assert train[ROW_ID].tolist() == split["train_row_ids"]
