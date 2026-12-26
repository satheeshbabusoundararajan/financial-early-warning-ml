"""Schema, code-validity, duplicate, consistency and outlier checks.

Everything here is label-agnostic schema validation and descriptive inspection, which the review
decisions permit on the full dataset. Nothing in this module relates features to ``Debtor``.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.data_loader import ORIGINAL_OUTCOME, ROW_ID, TARGET

DOCUMENTED_RANGES = {
    "Previous qualification (grade)": (0, 200),
    "Admission grade": (0, 200),
    "Curricular units 1st sem (grade)": (0, 20),
    "Curricular units 2nd sem (grade)": (0, 20),
    "Application order": (0, 9),
}

SEMESTERS = ("1st", "2nd")


def _cu(sem: str, field: str) -> str:
    return f"Curricular units {sem} sem ({field})"


def documented_codes(variables: pd.DataFrame, min_codes: int = 2) -> dict[str, set[int]]:
    """Parse '<code> - <label>' pairs from the official UCI variable descriptions."""
    codes: dict[str, set[int]] = {}
    for _, row in variables.iterrows():
        found = {int(c) for c in re.findall(r"(?:^|\s)(\d+)\s*[-–]\s", row["description"] or "")}
        if len(found) >= min_codes:
            codes[row["name"]] = found
    return codes


def check_codes(df: pd.DataFrame, codes: dict[str, set[int]]) -> pd.DataFrame:
    rows = []
    for col, valid in codes.items():
        observed = set(df[col].unique())
        rows.append(
            {
                "feature": col,
                "documented_levels": len(valid),
                "observed_levels": len(observed),
                "undocumented_values": sorted(int(v) for v in observed - valid),
                "unused_documented_levels": len(valid - observed),
            }
        )
    return pd.DataFrame(rows)


def check_ranges(df: pd.DataFrame, ranges: dict[str, tuple[float, float]] = DOCUMENTED_RANGES) -> pd.DataFrame:
    rows = []
    for col, (low, high) in ranges.items():
        rows.append(
            {
                "feature": col,
                "documented_min": low,
                "documented_max": high,
                "observed_min": df[col].min(),
                "observed_max": df[col].max(),
                "n_out_of_range": int(((df[col] < low) | (df[col] > high)).sum()),
            }
        )
    return pd.DataFrame(rows)


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.isna().sum()
    return pd.DataFrame({"n_missing": counts, "pct_missing": counts / len(df) * 100}).rename_axis("feature")


def duplicate_summary(df: pd.DataFrame) -> dict[str, int]:
    """Count identical rows under progressively weaker definitions of 'identical'."""
    features = df.drop(columns=[ROW_ID])
    return {
        "identical_all_columns": int(features.duplicated(keep=False).sum()),
        "identical_excluding_outcome": int(features.drop(columns=[ORIGINAL_OUTCOME]).duplicated(keep=False).sum()),
        "identical_excluding_outcome_and_target": int(
            features.drop(columns=[ORIGINAL_OUTCOME, TARGET]).duplicated(keep=False).sum()
        ),
    }


def consistency_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Logical rules implied by the variable definitions. Violations are flagged, not removed."""
    rules: list[tuple[str, pd.Series, str]] = []
    for sem in SEMESTERS:
        enrolled, approved = df[_cu(sem, "enrolled")], df[_cu(sem, "approved")]
        grade, evaluations = df[_cu(sem, "grade")], df[_cu(sem, "evaluations")]
        without_eval, credited = df[_cu(sem, "without evaluations")], df[_cu(sem, "credited")]
        rules += [
            (f"{sem}: approved > enrolled", approved > enrolled, "Passed more units than enrolled"),
            (f"{sem}: without evaluations > enrolled", without_eval > enrolled, "More unevaluated units than enrolled"),
            (f"{sem}: approved > 0 but grade == 0", (approved > 0) & (grade == 0), "Passed units without a grade average"),
            (f"{sem}: approved == 0 but grade > 0", (approved == 0) & (grade > 0), "Grade average without any passed unit"),
            (f"{sem}: enrolled == 0 but evaluations > 0", (enrolled == 0) & (evaluations > 0), "Evaluations with no enrolment"),
            (f"{sem}: enrolled == 0 and credited == 0", (enrolled == 0) & (credited == 0), "No academic activity recorded (informational)"),
        ]
    rules += [
        (
            "International == 1 but nationality Portuguese",
            (df["International"] == 1) & (df["Nacionality"] == 1),
            "International flag contradicts nationality",
        ),
        (
            "International == 0 but nationality not Portuguese",
            (df["International"] == 0) & (df["Nacionality"] != 1),
            "Non-Portuguese nationality not flagged international",
        ),
        (
            "Application mode 'Over 23' but age at enrollment < 23",
            (df["Application mode"] == 39) & (df["Age at enrollment"] < 23),
            "Admission route implies age >= 23",
        ),
        (
            "Both semesters: zero units enrolled and credited",
            (df[_cu("1st", "enrolled")] == 0) & (df[_cu("2nd", "enrolled")] == 0)
            & (df[_cu("1st", "credited")] == 0) & (df[_cu("2nd", "credited")] == 0),
            "No recorded academic activity in year 1 (informational)",
        ),
    ]
    out = []
    for name, mask, meaning in rules:
        out.append(
            {
                "rule": name,
                "meaning": meaning,
                "n_rows": int(mask.sum()),
                "pct_rows": round(100 * mask.mean(), 2),
            }
        )
    return pd.DataFrame(out)


def zero_academic_record_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per-course count of students whose twelve curricular-unit fields are all zero.

    Used to decide whether all-zero records represent genuine inactivity or missing records.
    """
    cu_cols = [c for c in df.columns if c.startswith("Curricular units")]
    all_zero = (df[cu_cols] == 0).all(axis=1)
    by_course = df.groupby("Course").agg(n_students=(ROW_ID, "size"))
    by_course["n_all_zero_records"] = df[all_zero].groupby("Course").size().reindex(by_course.index, fill_value=0)
    by_course["pct_all_zero"] = 100 * by_course["n_all_zero_records"] / by_course["n_students"]
    outcomes = pd.crosstab(df.loc[all_zero, "Course"], df.loc[all_zero, ORIGINAL_OUTCOME])
    return by_course.join(outcomes.add_prefix("all_zero_outcome_"), how="left").fillna(0).reset_index()


def outlier_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Tukey fences: 1.5×IQR ('mild') and 3×IQR ('extreme'). Flags only; nothing is removed."""
    rows = []
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        mild = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        extreme = (df[col] < q1 - 3 * iqr) | (df[col] > q3 + 3 * iqr)
        rows.append(
            {
                "feature": col,
                "q1": q1,
                "median": df[col].median(),
                "q3": q3,
                "min": df[col].min(),
                "max": df[col].max(),
                "n_beyond_1.5_iqr": int(mild.sum()),
                "n_beyond_3_iqr": int(extreme.sum()),
                "n_exact_zero": int((df[col] == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def descriptive_statistics(df: pd.DataFrame, dictionary: pd.DataFrame) -> pd.DataFrame:
    """Type-appropriate univariate summary for every column in the data dictionary."""
    rows = []
    for _, spec in dictionary.iterrows():
        col, kind = spec["feature"], spec["measurement_type"]
        s = df[col]
        row = {"feature": col, "measurement_type": kind, "n_unique": int(s.nunique())}
        if kind in {"continuous", "count", "ordinal"}:
            row.update(
                mean=s.mean(), std=s.std(), min=s.min(), median=s.median(), max=s.max(),
                skewness=s.skew(),
            )
        counts = s.value_counts()
        row.update(
            mode=counts.index[0],
            mode_share_pct=round(100 * counts.iloc[0] / len(s), 2),
            rarest_level_count=int(counts.iloc[-1]) if kind in {"nominal", "binary"} else np.nan,
            n_levels_under_1pct=int((counts / len(s) < 0.01).sum()) if kind == "nominal" else np.nan,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def validate_schema(df: pd.DataFrame, variables: pd.DataFrame) -> dict:
    official = list(variables["name"])
    observed = [c for c in df.columns if c != ROW_ID]
    return {
        "n_rows": int(len(df)),
        "n_columns_excluding_row_id": len(observed),
        "n_features_excluding_outcome": len(observed) - 1,
        "columns_match_official_order": observed == official,
        "missing_from_file": sorted(set(official) - set(observed)),
        "unexpected_in_file": sorted(set(observed) - set(official)),
        "numeric_columns": int(df[observed].select_dtypes("number").shape[1]),
        "non_numeric_columns": df[observed].select_dtypes(exclude="number").columns.tolist(),
        "total_missing_cells": int(df[observed].isna().sum().sum()),
    }
