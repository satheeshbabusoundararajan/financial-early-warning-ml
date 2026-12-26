"""Machine-readable data dictionary and rule-based proposed feature configurations."""

from __future__ import annotations

import pandas as pd

from src.data_loader import PROJECT_ROOT

DICTIONARY_FILE = PROJECT_ROOT / "configs" / "data_dictionary.csv"

MEASUREMENT_TYPES = {"binary", "nominal", "ordinal", "count", "continuous"}
ENROLLMENT_AVAILABILITY = {"enrollment", "enrollment_cohort"}


def load_data_dictionary() -> pd.DataFrame:
    return pd.read_csv(DICTIONARY_FILE)


def measurement_types(dictionary: pd.DataFrame, role: str = "predictor") -> dict[str, str]:
    subset = dictionary[dictionary["role"] == role]
    return dict(zip(subset["feature"], subset["measurement_type"]))


def proposed_feature_sets(dictionary: pd.DataFrame) -> dict[str, list[str]]:
    """Phase 1 proposal for configurations A, B and C (finalised in Phase 2).

    A: every predictor (target and original outcome already excluded by role).
    B: A without predictors whose leakage risk is 'high' (direct target proxies).
    C: B restricted to variables documented as available at enrollment, which removes semester
       records and time-varying statuses whose reference date is undocumented.
    """
    predictors = dictionary[dictionary["role"] == "predictor"]
    config_a = predictors["feature"].tolist()
    config_b = predictors.loc[predictors["leakage_risk"] != "high", "feature"].tolist()
    config_c = predictors.loc[
        (predictors["leakage_risk"] != "high") & predictors["availability"].isin(ENROLLMENT_AVAILABILITY),
        "feature",
    ].tolist()
    return {"A_diagnostic": config_a, "B_leakage_reduced": config_b, "C_enrollment_time": config_c}
