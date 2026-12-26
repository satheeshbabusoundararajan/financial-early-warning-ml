"""Frozen, persisted train/test partition and cross-validation fold assignments.

The split is created once, saved to ``outputs/splits/`` and loaded from there for every later
experiment. Loading re-verifies the dataset checksum and row count so the partition cannot be
silently applied to a different file.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data_loader import EXPECTED_SHA256, PROJECT_ROOT, ROW_ID, TARGET

SPLIT_FILE = PROJECT_ROOT / "outputs" / "splits" / "frozen_split_seed42.json"


def _class_distribution(y: pd.Series) -> dict:
    counts = y.value_counts().sort_index()
    return {
        "n": int(len(y)),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "positive_rate": float(y.mean()),
    }


def create_frozen_split(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.20,
    n_folds: int = 5,
    dataset_sha256: str = EXPECTED_SHA256,
) -> dict:
    """Stratified hold-out split on ``Debtor`` plus stratified K-fold assignments for training rows."""
    y = df[TARGET]
    train_ids, test_ids = train_test_split(
        df[ROW_ID].to_numpy(), test_size=test_size, stratify=y, random_state=seed
    )
    train_ids, test_ids = np.sort(train_ids), np.sort(test_ids)

    train = df.set_index(ROW_ID).loc[train_ids]
    folds = np.empty(len(train_ids), dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(skf.split(train, train[TARGET])):
        folds[val_idx] = fold

    fold_distributions = {str(k): _class_distribution(train[TARGET][folds == k]) for k in range(n_folds)}
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_sha256": dataset_sha256,
        "n_rows": int(len(df)),
        "row_id_definition": "0-based row position in the official data.csv",
        "stratify_on": TARGET,
        "seed": seed,
        "test_size": test_size,
        "n_folds": n_folds,
        "class_distribution": {
            "full": _class_distribution(y),
            "train": _class_distribution(train[TARGET]),
            "test": _class_distribution(df.set_index(ROW_ID).loc[test_ids, TARGET]),
            "folds": fold_distributions,
        },
        "train_row_ids": train_ids.tolist(),
        "test_row_ids": test_ids.tolist(),
        "train_fold_assignment": folds.tolist(),
    }


def save_split(split: dict, path: Path = SPLIT_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1))
    return path


def load_split(path: Path = SPLIT_FILE) -> dict:
    return json.loads(path.read_text())


def verify_split(split: dict, df: pd.DataFrame) -> dict:
    """Raise on any integrity violation; return a summary of the checks performed."""
    train, test = set(split["train_row_ids"]), set(split["test_row_ids"])
    all_ids = set(df[ROW_ID])
    checks = {
        "checksum_matches_expected": split["dataset_sha256"] == EXPECTED_SHA256,
        "row_count_matches": split["n_rows"] == len(df),
        "train_test_disjoint": train.isdisjoint(test),
        "train_test_cover_all_rows": (train | test) == all_ids,
        "fold_assignment_length_matches_train": len(split["train_fold_assignment"]) == len(train),
        "every_fold_non_empty": set(split["train_fold_assignment"]) == set(range(split["n_folds"])),
    }
    if not all(checks.values()):
        failed = [k for k, ok in checks.items() if not ok]
        raise ValueError(f"Frozen split integrity check failed: {failed}")
    return checks


def get_partition(df: pd.DataFrame, split: dict, partition: str, confirm_test_access: bool = False) -> pd.DataFrame:
    """Return the train or test rows, in persisted order.

    Test access requires ``confirm_test_access=True`` so the held-out set cannot be opened by
    accident before model-development decisions are final.
    """
    if partition == "test" and not confirm_test_access:
        raise PermissionError(
            "The test partition is sealed until all model-development decisions are final. "
            "Pass confirm_test_access=True only for the single final evaluation."
        )
    ids = split[f"{partition}_row_ids"]
    return df.set_index(ROW_ID).loc[ids].reset_index()


def train_fold_ids(split: dict) -> pd.Series:
    """Fold number for every training row, indexed by row_id."""
    return pd.Series(split["train_fold_assignment"], index=split["train_row_ids"], name="fold")
