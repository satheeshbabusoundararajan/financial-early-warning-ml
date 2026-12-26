"""Feature configurations, academic missingness handling and engineered academic features.

Raw data are never modified. ``AcademicFeatureBuilder`` is a stateless scikit-learn transformer:
it learns nothing from data, so applying it inside or outside a CV fold gives identical results.
Anything that *is* learned (imputation, encoding, scaling) lives in ``src/preprocessing.py`` and
is fitted on training folds only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data_dictionary import ENROLLMENT_AVAILABILITY

SEMESTERS = ("1st", "2nd")
CU_FIELDS = ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")


def cu(sem: str, field_name: str) -> str:
    return f"Curricular units {sem} sem ({field_name})"


ACADEMIC_COLUMNS = [cu(s, f) for s in SEMESTERS for f in CU_FIELDS]
TUITION = "Tuition fees up to date"
SCHOLARSHIP = "Scholarship holder"
ATTENDANCE = "Daytime/evening attendance"
NATIONALITY = "Nacionality"
MACRO = ["Unemployment rate", "Inflation rate", "GDP"]

RECORD_MISSING = "academic_record_missing"
GRADE_DEFINED = {s: f"grade_defined_{s}_sem" for s in SEMESTERS}
COMPLETION_RATE = {s: f"completion_rate_{s}_sem" for s in SEMESTERS}
COMPLETION_CHANGE = "completion_rate_change"
GRADE_CHANGE = "grade_change"
INDICATORS = [RECORD_MISSING, GRADE_DEFINED["1st"], GRADE_DEFINED["2nd"]]
ENGINEERED = [COMPLETION_RATE["1st"], COMPLETION_RATE["2nd"], COMPLETION_CHANGE, GRADE_CHANGE]

DERIVED_DEPENDENCIES = {
    RECORD_MISSING: ACADEMIC_COLUMNS,
    GRADE_DEFINED["1st"]: [cu("1st", "approved")],
    GRADE_DEFINED["2nd"]: [cu("2nd", "approved")],
    COMPLETION_RATE["1st"]: [cu("1st", "approved"), cu("1st", "enrolled"), cu("1st", "without evaluations")],
    COMPLETION_RATE["2nd"]: [cu("2nd", "approved"), cu("2nd", "enrolled"), cu("2nd", "without evaluations")],
    COMPLETION_CHANGE: [COMPLETION_RATE["1st"], COMPLETION_RATE["2nd"]],
    GRADE_CHANGE: [cu("1st", "grade"), cu("2nd", "grade"), cu("1st", "approved"), cu("2nd", "approved")],
}

REDUNDANCY_EXCLUSIONS = {
    ATTENDANCE: "Deterministic function of Course (codes 8014 and 9991 are the evening programmes); Course retained",
    NATIONALITY: "International retained instead (association 0.997; 97.5% one level; 21 sparse codes). "
                 "Loses distinctions between non-Portuguese nationalities; relevant to fairness analysis",
}

# Candidates for the optional C-S sensitivity experiment (S2).
SENSITIVE_DEMOGRAPHICS = ["Gender", "Age at enrollment", "International", "Marital Status", "Educational special needs"]

# Parent qualification codes denoting higher-education attendance or a higher-education qualification,
# taken from the official UCI code labels (bachelor, degree, master, doctorate, frequency of higher
# education, degree 1st cycle, specialised higher studies, professional higher technical course,
# master 2nd cycle, doctorate 3rd cycle).
HIGHER_EDUCATION_CODES = {2, 3, 4, 5, 6, 40, 41, 42, 43, 44}


def academic_record_missing_mask(df: pd.DataFrame) -> pd.Series:
    """Deterministic rule: every one of the 12 curricular-unit fields equals zero.

    Uses only the source academic features (never Target, Debtor or Course). In this dataset the
    rule selects exactly the 180 Course 171 records; treating them as missing is a research
    assumption, not documented fact.
    """
    return (df[ACADEMIC_COLUMNS] == 0).all(axis=1)


class AcademicFeatureBuilder(BaseEstimator, TransformerMixin):
    """Select configuration columns and build academic indicators and engineered features.

    missingness="aware":   all-zero academic records -> NaN + ``academic_record_missing``;
                           grade averages with zero approved units -> NaN + ``grade_defined_*``.
    missingness="original": academic values passed through unchanged (no indicators).
    Engineered ratios are NaN whenever undefined (zero denominator, missing record, or an
    inconsistent semester record) in both modes; nothing is fabricated.
    """

    def __init__(self, features: tuple[str, ...] = (), academic: bool = True, engineered: bool = True,
                 missingness: str = "aware"):
        self.features = features
        self.academic = academic
        self.engineered = engineered
        self.missingness = missingness

    def fit(self, X: pd.DataFrame, y=None):
        if self.missingness not in {"aware", "original"}:
            raise ValueError(f"missingness must be 'aware' or 'original', got {self.missingness!r}")
        missing = set(self.features) - set(X.columns)
        if missing:
            raise KeyError(f"Columns not found: {sorted(missing)}")
        self.feature_names_out_ = np.array(self._output_columns(), dtype=object)
        return self

    def _output_columns(self) -> list[str]:
        cols = list(self.features)
        if self.academic and self.missingness == "aware":
            cols += INDICATORS
        if self.academic and self.engineered:
            cols += ENGINEERED
        return cols

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = X
        out = X[list(self.features)].copy()
        if not self.academic:
            return out
        academic_in_config = [c for c in ACADEMIC_COLUMNS if c in out.columns]
        out[academic_in_config] = out[academic_in_config].astype(float)

        record_missing = academic_record_missing_mask(raw)
        approved = {s: raw[cu(s, "approved")] for s in SEMESTERS}

        if self.missingness == "aware":
            out.loc[record_missing, academic_in_config] = np.nan
            for s in SEMESTERS:
                grade_col = cu(s, "grade")
                if grade_col in out.columns:
                    out.loc[approved[s] == 0, grade_col] = np.nan
            out[RECORD_MISSING] = record_missing.astype(float)
            for s in SEMESTERS:
                # approved > 0 already implies the record is not all-zero
                out[GRADE_DEFINED[s]] = (approved[s] > 0).astype(float)

        if self.engineered:
            exclude_missing = record_missing if self.missingness == "aware" else pd.Series(False, index=raw.index)
            for s in SEMESTERS:
                enrolled = raw[cu(s, "enrolled")]
                valid = (
                    (enrolled > 0)
                    & (approved[s] <= enrolled)
                    & (raw[cu(s, "without evaluations")] <= enrolled)
                    & ~exclude_missing
                )
                out[COMPLETION_RATE[s]] = np.where(valid, approved[s] / enrolled.where(enrolled > 0), np.nan)
            out[COMPLETION_CHANGE] = out[COMPLETION_RATE["2nd"]] - out[COMPLETION_RATE["1st"]]
            both_grades = (approved["1st"] > 0) & (approved["2nd"] > 0) & ~exclude_missing
            out[GRADE_CHANGE] = np.where(both_grades, raw[cu("2nd", "grade")] - raw[cu("1st", "grade")], np.nan)
        return out[self._output_columns()]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


@dataclass(frozen=True)
class FeatureConfig:
    name: str
    raw_features: tuple[str, ...]
    academic: bool
    engineered: bool = True
    missingness: str = "aware"
    notes: tuple[str, ...] = field(default_factory=tuple)

    def builder(self) -> AcademicFeatureBuilder:
        return AcademicFeatureBuilder(self.raw_features, self.academic, self.engineered, self.missingness)

    @property
    def output_columns(self) -> list[str]:
        return self.builder()._output_columns()


def candidate_feature_sets(dictionary: pd.DataFrame) -> dict[str, list[str]]:
    """Candidate predictors before redundancy removal and engineering (expected 32 / 31 / 18)."""
    predictors = dictionary[(dictionary["role"] == "predictor") & ~dictionary["feature"].isin(MACRO)]
    a = predictors["feature"].tolist()
    b = [f for f in a if f != TUITION]
    c = predictors.loc[
        predictors["availability"].isin(ENROLLMENT_AVAILABILITY) & (predictors["leakage_risk"] != "high"), "feature"
    ].tolist()
    return {"A": a, "B": b, "C": c}


def make_config(name: str, dictionary: pd.DataFrame, *, engineered: bool = True, missingness: str = "aware",
                include_macro: bool = False, drop: tuple[str, ...] = (), add: tuple[str, ...] = ()) -> FeatureConfig:
    """Primary configuration ``name`` in {"A", "B", "C"}, optionally modified for a sensitivity run."""
    if name not in {"A", "B", "C"}:
        raise ValueError(f"Unknown configuration {name!r}")
    raw = [f for f in candidate_feature_sets(dictionary)[name] if f not in REDUNDANCY_EXCLUSIONS]
    if include_macro:
        raw += MACRO
    raw = [f for f in raw if f not in drop] + [f for f in add if f not in raw]
    academic = name in {"A", "B"}
    notes = []
    if include_macro:
        notes.append("S1: includes macroeconomic cohort proxies")
    if drop:
        notes.append(f"drops {list(drop)}")
    return FeatureConfig(name=name, raw_features=tuple(raw), academic=academic,
                         engineered=engineered and academic, missingness=missingness, notes=tuple(notes))


def primary_configs(dictionary: pd.DataFrame) -> dict[str, FeatureConfig]:
    return {name: make_config(name, dictionary) for name in ("A", "B", "C")}


def sensitivity_configs(dictionary: pd.DataFrame) -> dict[str, FeatureConfig]:
    """Planned controlled comparisons S1-S5 (definitions only; nothing is trained in Phase 2)."""
    return {
        "S1_B_with_macro": make_config("B", dictionary, include_macro=True),
        "S1_C_with_macro": make_config("C", dictionary, include_macro=True),
        "S2_C_without_sensitive": make_config("C", dictionary, drop=tuple(SENSITIVE_DEMOGRAPHICS)),
        "S3_B_original_zeros": make_config("B", dictionary, missingness="original"),
        "S4_B_no_engineered": make_config("B", dictionary, engineered=False),
        "S5_B_without_scholarship": make_config("B", dictionary, drop=(SCHOLARSHIP,)),
    }


def feature_measurement_types(config: FeatureConfig, dictionary: pd.DataFrame) -> dict[str, str]:
    """Measurement type for every column produced by the configuration's builder."""
    types = dict(zip(dictionary["feature"], dictionary["measurement_type"]))
    out = {}
    for col in config.output_columns:
        if col in INDICATORS:
            out[col] = "binary"
        elif col in ENGINEERED:
            out[col] = "continuous"
        else:
            out[col] = types[col]
    return out


def feature_manifest(dictionary: pd.DataFrame) -> pd.DataFrame:
    """One row per original or derived feature with inclusion and exclusion reasoning."""
    configs = primary_configs(dictionary)
    included = {name: set(cfg.output_columns) for name, cfg in configs.items()}
    clustering = set(CLUSTERING_FEATURES)
    rows = []
    for _, spec in dictionary.iterrows():
        f = spec["feature"]
        if spec["role"] == "target":
            reason = "Prediction target"
        elif spec["role"] == "excluded_outcome":
            reason = "Original dropout outcome, observed years after enrollment"
        elif f in REDUNDANCY_EXCLUSIONS:
            reason = "Redundant: " + REDUNDANCY_EXCLUSIONS[f]
        elif f in MACRO:
            reason = "Macroeconomic cohort proxy (author decision P7); sensitivity run S1 only"
        else:
            parts = []
            if f not in included["B"] and f in included["A"]:
                parts.append("B/C: probable contemporaneous proxy of the target")
            if f not in included["C"] and f in included["B"]:
                parts.append("C: " + ("undocumented reference date" if spec["availability"].startswith("status")
                                      else f"not available at enrollment ({spec['availability']})"))
            reason = "; ".join(parts)
        rows.append({
            "feature": f, "origin": "raw", "measurement_type": spec["measurement_type"],
            "availability": spec["availability"], "leakage_risk": spec["leakage_risk"],
            "sensitivity": spec["sensitivity"],
            "in_A": f in included["A"], "in_B": f in included["B"], "in_C": f in included["C"],
            "in_clustering": f in clustering, "exclusion_reason": reason, "depends_on": "",
        })
    for f in INDICATORS + ENGINEERED:
        rows.append({
            "feature": f, "origin": "derived",
            "measurement_type": "binary" if f in INDICATORS else "continuous",
            "availability": "end_sem2" if ("2nd" in f or "change" in f or f in INDICATORS[:1]) else "end_sem1",
            "leakage_risk": "medium", "sensitivity": "none",
            "in_A": f in included["A"], "in_B": f in included["B"], "in_C": f in included["C"],
            "in_clustering": f in clustering,
            "exclusion_reason": "C: derived from later-observed semester records",
            "depends_on": "; ".join(dict.fromkeys(DERIVED_DEPENDENCIES[f])),
        })
    for f in CLUSTERING_ONLY:
        rows.append({
            "feature": f, "origin": "derived", "measurement_type": "binary", "availability": "enrollment",
            "leakage_risk": "low", "sensitivity": "sensitive_socioeconomic",
            "in_A": False, "in_B": False, "in_C": False, "in_clustering": True,
            "exclusion_reason": "Clustering only (compact socioeconomic summary)",
            "depends_on": CLUSTERING_ONLY[f],
        })
    return pd.DataFrame(rows)


# --- Clustering feature configuration -----------------------------------------------------------
CLUSTERING_ONLY = {
    "mother_higher_education": "Mother's qualification",
    "father_higher_education": "Father's qualification",
}
CLUSTERING_FEATURES = [
    COMPLETION_RATE["1st"], COMPLETION_RATE["2nd"],
    "Admission grade", "Previous qualification (grade)", "Age at enrollment",
    "Displaced", ATTENDANCE, *CLUSTERING_ONLY,
]
CLUSTERING_EXCLUSIONS = {
    "Debtor": "Profiled after clustering only",
    "Target": "Outcome; profiled after clustering only",
    TUITION: "Direct financial-status proxy",
    SCHOLARSHIP: "Financial-status variable; profiled after clustering",
    "Macro indicators": "Cohort identifiers, not student characteristics",
    "High-cardinality nominals (Course, occupations, application mode, ...)": "One-hot expansion would dominate Euclidean distance",
    "Gender, nationality, marital status, special needs": "Protected attributes; profiled after clustering, not used to form groups",
    "Semester grade averages": "Undefined for students with no approved units; completion rates carry the academic signal",
}


def clustering_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Compact, interpretable segmentation features (rows with missing academic records get NaN)."""
    built = AcademicFeatureBuilder(
        ("Admission grade", "Previous qualification (grade)", "Age at enrollment", "Displaced", ATTENDANCE),
        academic=True, engineered=True, missingness="aware",
    ).fit(df).transform(df)
    out = built[["Admission grade", "Previous qualification (grade)", "Age at enrollment", "Displaced", ATTENDANCE,
                 COMPLETION_RATE["1st"], COMPLETION_RATE["2nd"]]].copy()
    for new, source in CLUSTERING_ONLY.items():
        out[new] = df[source].isin(HIGHER_EDUCATION_CODES).astype(float)
    return out[CLUSTERING_FEATURES]
