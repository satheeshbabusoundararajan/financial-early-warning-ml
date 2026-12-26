"""Acquire and load the UCI 'Predict Students' Dropout and Academic Success' dataset (id 697)."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

UCI_ID = 697
DATA_URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
API_URL = "https://archive.ics.uci.edu/api/dataset?id=697"
RAW_FILENAME = "uci_697_data.csv"
METADATA_FILENAME = "uci_697_metadata.json"

# SHA-256 of data.csv as downloaded on 2026-12-10. A mismatch means the upstream file changed and
# every downstream result (including the frozen split) must be re-validated.
EXPECTED_SHA256 = "a1b1a6531bbb93a5c7fdf0093b47172776652a4ffb12342fb79655c85b74801b"
EXPECTED_SHAPE = (4424, 37)

TARGET = "Debtor"
ORIGINAL_OUTCOME = "Target"
ROW_ID = "row_id"

DOWNLOAD_TIMEOUT_SECONDS = 60


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, timeout: int = DOWNLOAD_TIMEOUT_SECONDS) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "fews-research/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_dataset(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download data.csv and the official metadata/variable table; return the CSV path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / RAW_FILENAME
    meta_path = raw_dir / METADATA_FILENAME

    if force or not csv_path.exists():
        csv_path.write_bytes(_fetch(DATA_URL))

    if force or not meta_path.exists():
        api = json.loads(_fetch(API_URL))
        meta_path.write_text(
            json.dumps(
                {
                    "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "data_url": DATA_URL,
                    "api_url": API_URL,
                    "sha256": sha256_of(csv_path),
                    "api_response": api,
                },
                indent=2,
            )
        )
    return csv_path


def verify_checksum(csv_path: Path, expected: str = EXPECTED_SHA256) -> str:
    actual = sha256_of(csv_path)
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {csv_path.name}: expected {expected}, got {actual}. "
            "The upstream dataset may have changed; re-validate before continuing."
        )
    return actual


def load_dataset(csv_path: Path | None = None, verify: bool = True) -> pd.DataFrame:
    """Load the raw dataset with an explicit, persistent row identifier.

    ``row_id`` is the 0-based row position in the official file. It is the key used by the frozen
    train/test split, so the original row ordering is part of the reproducibility contract.
    """
    csv_path = csv_path or RAW_DIR / RAW_FILENAME
    if verify:
        verify_checksum(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected shape {df.shape}; expected {EXPECTED_SHAPE}")
    df.insert(0, ROW_ID, range(len(df)))
    return df


def load_official_variables(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return the official UCI variable table (name, role, type, description, ...)."""
    meta = json.loads((raw_dir / METADATA_FILENAME).read_text())
    return pd.DataFrame(meta["api_response"]["data"]["variables"])
