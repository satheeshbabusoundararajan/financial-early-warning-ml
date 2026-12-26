"""Publication redaction for small held-out subgroups.

The frozen research run retained full aggregate counts. The public portfolio keeps sample sizes
and flags, but suppresses detailed performance metrics when a held-out subgroup is too small for
stable interpretation or raises privacy concerns.
"""

from __future__ import annotations

import pandas as pd

SUPPRESSED_FLAG = "publication_suppressed"
SMALL_HELD_OUT_N = 30


def flags_text(value) -> str:
    if pd.isna(value):
        return "none"
    return str(value)


def is_suppressed_flags(value) -> bool:
    text = flags_text(value)
    return "small_n" in text.split(";") or SUPPRESSED_FLAG in text.split(";")


def held_out_small_mask(sub: pd.DataFrame, n_col: str = "n") -> pd.Series:
    flags = sub["flags"].map(is_suppressed_flags) if "flags" in sub.columns else False
    small_n = sub[n_col] < SMALL_HELD_OUT_N
    return flags | small_n


def published_subgroup_rows(sub: pd.DataFrame) -> pd.DataFrame:
    """Rows whose detailed held-out metrics remain published."""
    return sub.loc[~held_out_small_mask(sub)].copy()
