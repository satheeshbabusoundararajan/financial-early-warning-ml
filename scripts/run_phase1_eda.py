"""Phase 1: dataset acquisition, validation, frozen split and exploratory data analysis.

Usage:  .venv/bin/python scripts/run_phase1_eda.py

Writes:
  outputs/splits/frozen_split_seed42.json   (created once; re-verified on later runs)
  outputs/metrics/phase1/*.csv|json
  outputs/figures/phase1/*.png

Feature-target analyses use the training partition only. The test partition is never loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import associations as assoc  # noqa: E402
from src import data_validation as dv  # noqa: E402
from src import visualization as viz  # noqa: E402
from src.data_dictionary import load_data_dictionary, measurement_types, proposed_feature_sets  # noqa: E402
from src.data_loader import (  # noqa: E402
    ORIGINAL_OUTCOME, PROJECT_ROOT, ROW_ID, TARGET, download_dataset, load_dataset, load_official_variables,
    sha256_of,
)
from src.splits import SPLIT_FILE, create_frozen_split, get_partition, load_split, save_split, verify_split  # noqa: E402

METRICS = PROJECT_ROOT / "outputs" / "metrics" / "phase1"
FIGURES = PROJECT_ROOT / "outputs" / "figures" / "phase1"
MACRO = ["Unemployment rate", "Inflation rate", "GDP"]
TUITION = "Tuition fees up to date"
SCHOLARSHIP = "Scholarship holder"


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def to_json(obj, name: str) -> None:
    (METRICS / name).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def macro_cohort_labels(df: pd.DataFrame) -> pd.Series:
    """Label each distinct (unemployment, inflation, GDP) triple. Calendar years are not documented."""
    triples = df[MACRO].drop_duplicates().sort_values(MACRO).reset_index(drop=True)
    triples["macro_profile"] = [
        f"M{i + 1:02d} (U={u}, I={inf}, G={g})" for i, (u, inf, g) in enumerate(triples[MACRO].to_numpy())
    ]
    return df[MACRO].merge(triples, on=MACRO, how="left")["macro_profile"].set_axis(df.index)


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Acquisition and provenance ------------------------------------------------------------
    csv_path = download_dataset()
    df = load_dataset(csv_path)
    variables = load_official_variables()
    dictionary = load_data_dictionary()
    types = measurement_types(dictionary)
    assert set(dictionary["feature"]) == set(df.columns) - {ROW_ID}, "Data dictionary does not cover every column"

    # 2. Full-dataset schema validation and descriptive statistics (label-agnostic) -------------
    schema = dv.validate_schema(df, variables)
    schema["sha256"] = sha256_of(csv_path)
    to_json(schema, "schema_validation.json")
    dv.check_codes(df, dv.documented_codes(variables)).to_csv(METRICS / "code_validity.csv", index=False)
    dv.check_ranges(df).to_csv(METRICS / "range_checks.csv", index=False)
    dv.missing_summary(df.drop(columns=[ROW_ID])).to_csv(METRICS / "missing_values.csv")
    to_json(dv.duplicate_summary(df), "duplicates.json")
    dv.consistency_checks(df).to_csv(METRICS / "consistency_checks.csv", index=False)
    dv.zero_academic_record_profile(df).to_csv(METRICS / "zero_academic_records_by_course.csv", index=False)
    df["Application order"].value_counts().sort_index().rename_axis("value").rename("n").to_csv(
        METRICS / "application_order_counts.csv")
    pd.crosstab(df["Course"], df["Daytime/evening attendance"]).to_csv(METRICS / "course_vs_attendance.csv")
    numeric_cols = [f for f, t in types.items() if t in {"continuous", "count", "ordinal"}]
    dv.outlier_summary(df, numeric_cols).to_csv(METRICS / "outlier_summary.csv", index=False)
    dv.descriptive_statistics(df, dictionary).to_csv(METRICS / "descriptive_statistics.csv", index=False)

    df["macro_profile"] = macro_cohort_labels(df)
    profile_sizes = df["macro_profile"].value_counts().sort_index().rename("n_students").rename_axis("macro_profile")
    profile_sizes.to_csv(METRICS / "macro_profiles_full.csv")
    outcome_full = df[ORIGINAL_OUTCOME].value_counts()
    to_json(
        {
            "debtor_full_dataset": {
                "counts": df[TARGET].value_counts().sort_index().to_dict(),
                "prevalence": float(df[TARGET].mean()),
            },
            "original_outcome_full_dataset": outcome_full.to_dict(),
            "macro_distinct_values": {m: int(df[m].nunique()) for m in MACRO},
            "macro_distinct_triples": int(df[MACRO].drop_duplicates().shape[0]),
        },
        "full_dataset_summary.json",
    )

    save_fig(viz.class_distribution(df[TARGET], "Debtor class distribution (full dataset, n = 4,424)"),
             "fig01_class_distribution.png")
    save_fig(viz.numeric_distributions(df, numeric_cols, "Ordinal, count and continuous variables (full dataset)"),
             "fig07_numeric_distributions.png")
    categorical_cols = [f for f, t in types.items() if t == "nominal"] + [
        f for f, t in types.items() if t == "binary"
    ]
    save_fig(viz.categorical_distributions(df, categorical_cols, "Nominal and binary variables (full dataset)"),
             "fig08_categorical_distributions.png")

    # 3. Frozen split ---------------------------------------------------------------------------
    if SPLIT_FILE.exists():
        split = load_split()
    else:
        split = create_frozen_split(df.drop(columns=["macro_profile"]))
        save_split(split)
    checks = verify_split(split, df)
    to_json({"integrity_checks": checks, "class_distribution": split["class_distribution"],
             "seed": split["seed"], "test_size": split["test_size"], "n_folds": split["n_folds"],
             "dataset_sha256": split["dataset_sha256"]}, "split_summary.json")

    train = get_partition(df, split, "train")

    # 4. Feature-target association analysis (TRAINING DATA ONLY) -------------------------------
    target_assoc = assoc.target_associations(train, dictionary, TARGET)
    target_assoc.to_csv(METRICS / "target_associations_train.csv", index=False)
    save_fig(viz.feature_associations(target_assoc, "Univariate association with Debtor (training data, n = 3,539)"),
             "fig02_feature_associations.png")

    rate_tables = []
    for feature in [f for f, t in types.items() if t in {"binary", "nominal"}]:
        rates = assoc.rate_by_level(train, feature, TARGET).rename(columns={feature: "level"})
        rates.insert(0, "feature", feature)
        rate_tables.append(rates)
    pd.concat(rate_tables).to_csv(METRICS / "debtor_rate_by_level_train.csv", index=False)

    save_fig(viz.rate_by_binary(train, SCHOLARSHIP, TARGET, {0: "No scholarship", 1: "Scholarship holder"},
                                "Debtor rate by scholarship status (training data)"),
             "fig03_scholarship_debtor_rate.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    viz.rate_by_numeric_bins(train, "Curricular units 1st sem (approved)", TARGET, [0, 1, 3, 5, 7, 30], axes[0],
                             "Debtor rate by 1st-semester units approved")
    viz.rate_by_numeric_bins(train, "Curricular units 2nd sem (approved)", TARGET, [0, 1, 3, 5, 7, 30], axes[1],
                             "Debtor rate by 2nd-semester units approved")
    fig.suptitle("Observed debtor rate by academic progress (training data)")
    fig.tight_layout()
    save_fig(fig, "fig04b_debtor_rate_by_units_approved.png")
    save_fig(viz.academic_vs_target(train, TARGET, "Academic performance by debtor status (training data)"),
             "fig04_academic_vs_debtor.png")

    # 5. Leakage investigation (TRAINING DATA ONLY) ---------------------------------------------
    tuition_xtab = assoc.annotated_crosstab(train, TUITION, TARGET)
    tuition_xtab.to_csv(METRICS / "crosstab_tuition_vs_debtor_train.csv", index=False)
    save_fig(viz.annotated_crosstab_heatmap(
        tuition_xtab, TUITION, TARGET,
        {0: "Tuition NOT up to date", 1: "Tuition up to date"}, {0: "Non-debtor", 1: "Debtor"},
        "Tuition fees up to date × Debtor (training data, n = 3,539)"), "fig05_tuition_debtor_crosstab.png")

    outcome_xtab = assoc.annotated_crosstab(train, ORIGINAL_OUTCOME, TARGET)
    outcome_xtab.to_csv(METRICS / "crosstab_outcome_vs_debtor_train.csv", index=False)
    outcome_rates = assoc.rate_by_level(train, ORIGINAL_OUTCOME, TARGET)
    save_fig(viz.rate_by_category(outcome_rates, ORIGINAL_OUTCOME, train[TARGET].mean(),
                                  "Debtor rate by original academic outcome (training data)", "Original Target",
                                  figsize=(6, 4)), "fig10_debtor_by_outcome.png")

    proxy_checks = {
        "tuition_vs_debtor": assoc.cramers_v(train[TUITION], train[TARGET]),
        "outcome_vs_debtor": assoc.cramers_v(train[ORIGINAL_OUTCOME], train[TARGET]),
        "tuition_vs_outcome": assoc.cramers_v(train[TUITION], train[ORIGINAL_OUTCOME]),
        "scholarship_vs_tuition": assoc.cramers_v(train[SCHOLARSHIP], train[TUITION]),
        "scholarship_vs_debtor": assoc.cramers_v(train[SCHOLARSHIP], train[TARGET]),
    }
    no_activity = (train["Curricular units 2nd sem (enrolled)"] == 0)
    proxy_checks["debtor_rate_if_no_2nd_sem_enrolment"] = {
        "n": int(no_activity.sum()), "rate": float(train.loc[no_activity, TARGET].mean()),
        "rate_otherwise": float(train.loc[~no_activity, TARGET].mean()),
    }
    to_json(proxy_checks, "leakage_checks_train.json")

    # 6. Macroeconomic cohort-proxy investigation -----------------------------------------------
    cohort_rates = assoc.rate_by_level(train, "macro_profile", TARGET)
    cohort_rates.to_csv(METRICS / "macro_profile_debtor_rate_train.csv", index=False)
    cohort_assoc = {
        "macro_profile_vs_debtor": assoc.cramers_v(train["macro_profile"], train[TARGET]),
        "macro_profile_vs_course": assoc.cramers_v(train["macro_profile"], train["Course"]),
        "macro_profile_vs_application_mode": assoc.cramers_v(train["macro_profile"], train["Application mode"]),
        "macro_profile_vs_original_outcome": assoc.cramers_v(train["macro_profile"], train[ORIGINAL_OUTCOME]),
        "each_macro_variable_determines_profile": {
            m: bool(train.groupby(m)["macro_profile"].nunique().max() == 1) for m in MACRO
        },
    }
    to_json(cohort_assoc, "macro_cohort_checks_train.json")
    save_fig(viz.rate_by_category(cohort_rates, "macro_profile", train[TARGET].mean(),
                                  "Debtor rate by macroeconomic profile (training data)",
                                  "Distinct (unemployment, inflation, GDP) triple", figsize=(12, 4.5)),
             "fig06_macro_profile_debtor_rate.png")

    # 7. Sensitive attributes (TRAINING DATA ONLY) ----------------------------------------------
    sensitive = dictionary[dictionary["sensitivity"].isin(["protected_demographic", "sensitive_socioeconomic"])]
    train_age = train.assign(**{"Age band": pd.cut(train["Age at enrollment"], [0, 20, 25, 35, 100],
                                                   right=False, labels=["<20", "20-24", "25-34", "35+"])})
    sensitive_rows = []
    for feature in ["Gender", "Age band", "International", "Educational special needs", "Displaced", "Marital Status"]:
        r = assoc.rate_by_level(train_age, feature, TARGET).rename(columns={feature: "level"})
        r.insert(0, "feature", feature)
        sensitive_rows.append(r)
    pd.concat(sensitive_rows).to_csv(METRICS / "sensitive_attribute_debtor_rates_train.csv", index=False)
    sensitive[["feature", "sensitivity", "measurement_type"]].to_csv(METRICS / "sensitive_attribute_inventory.csv",
                                                                       index=False)

    # 8. Predictor-predictor associations (training data) ---------------------------------------
    matrix = assoc.mixed_association_matrix(train, types)
    matrix.to_csv(METRICS / "predictor_association_matrix_train.csv")
    pairs = (matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), k=1)).stack().rename("association")
             .reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
             .sort_values("association", ascending=False))
    pairs.head(30).to_csv(METRICS / "top_predictor_pairs_train.csv", index=False)
    save_fig(viz.association_heatmap(matrix, "Predictor-predictor association (training data; "
                                             "Spearman |ρ|, Cramér's V, or η by type pair)"),
             "fig09_predictor_association_heatmap.png")

    # 9. Proposed feature configurations ----------------------------------------------------------
    configs = proposed_feature_sets(dictionary)
    to_json({name: {"n_features": len(cols), "features": cols} for name, cols in configs.items()},
            "proposed_feature_configurations.json")

    print(json.dumps({
        "rows": schema["n_rows"], "features": schema["n_features_excluding_outcome"],
        "debtor_prevalence_full": round(float(df[TARGET].mean()), 4),
        "train": split["class_distribution"]["train"], "test": split["class_distribution"]["test"],
        "split_checks_pass": all(checks.values()),
        "config_sizes": {k: len(v) for k, v in configs.items()},
    }, indent=1))


if __name__ == "__main__":
    main()
