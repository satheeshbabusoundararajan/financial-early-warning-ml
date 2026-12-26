"""Phase 2: feature configurations, manifest and preprocessing dimensions.

Usage:  .venv/bin/python scripts/run_phase2_preprocessing.py

Uses the cached, checksum-verified raw file (no network access) and the frozen split. Fits
preprocessing on the training partition only and reports dimensions. No classifier, resampler
or clustering model is fitted. Individual student rows are not written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import features as F  # noqa: E402
from src import preprocessing as P  # noqa: E402
from src.data_dictionary import load_data_dictionary  # noqa: E402
from src.data_loader import PROJECT_ROOT, load_dataset  # noqa: E402
from src.splits import get_partition, load_split, verify_split  # noqa: E402

METRICS = PROJECT_ROOT / "outputs" / "metrics" / "phase2"
MANIFEST_FILE = PROJECT_ROOT / "configs" / "feature_manifest.csv"
EXPECTED_CANDIDATES = {"A": 32, "B": 31, "C": 18}


def to_json(obj, name: str) -> None:
    (METRICS / name).write_text(json.dumps(obj, indent=2, default=str))


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    dictionary = load_data_dictionary()
    df = load_dataset()                      # cached file, checksum verified
    split = load_split()
    split_checks = verify_split(split, df)
    train = get_partition(df, split, "train")

    # 1. Candidate counts (RD13) and configurations ----------------------------------------------
    candidates = F.candidate_feature_sets(dictionary)
    counts = {k: len(v) for k, v in candidates.items()}
    assert counts == EXPECTED_CANDIDATES, f"Candidate counts {counts} != expected {EXPECTED_CANDIDATES}"
    configs = F.primary_configs(dictionary)
    sensitivity = F.sensitivity_configs(dictionary)

    manifest = F.feature_manifest(dictionary)
    manifest.to_csv(MANIFEST_FILE, index=False)

    # 2. Dimensions before/after encoding (fitted on the training partition only) ---------------
    dim_rows = []
    for name, cfg in {**configs, **sensitivity}.items():
        groups = P.column_groups(cfg, dictionary)
        pipe = P.build_preprocessor(cfg, dictionary).fit(train)
        X = pipe.transform(train)
        pre, cats, post = P.build_smotenc_stages(cfg, dictionary)
        Z = pre.fit(train).transform(train)
        dim_rows.append({
            "configuration": name,
            "candidate_raw": counts.get(name),
            "raw_after_redundancy_removal": len(cfg.raw_features),
            "indicators": sum(c in F.INDICATORS for c in cfg.output_columns),
            "engineered": sum(c in F.ENGINEERED for c in cfg.output_columns),
            "columns_before_encoding": len(cfg.output_columns),
            "nominal": len(groups["nominal"]), "binary": len(groups["binary"]), "numeric": len(groups["numeric"]),
            "columns_after_encoding": X.shape[1],
            "smotenc_input_columns": Z.shape[1], "smotenc_categorical_columns": len(cats),
            "nan_after_transform": int(X.isna().sum().sum()),
            "inf_after_transform": int(np.isinf(X.to_numpy()).sum()),
        })
    dims = pd.DataFrame(dim_rows)
    dims.to_csv(METRICS / "feature_dimensions.csv", index=False)

    lists = {name: {"raw_features": list(cfg.raw_features), "output_columns": cfg.output_columns,
                    "academic": cfg.academic, "engineered": cfg.engineered, "missingness": cfg.missingness,
                    "notes": list(cfg.notes)}
             for name, cfg in {**configs, **sensitivity}.items()}
    to_json(lists, "feature_configurations.json")

    b_pipe = P.build_preprocessor(configs["B"], dictionary).fit(train)
    (METRICS / "transformed_feature_names_B.txt").write_text("\n".join(b_pipe.get_feature_names_out()) + "\n")
    a_pipe = P.build_preprocessor(configs["A"], dictionary).fit(train)
    (METRICS / "transformed_feature_names_A.txt").write_text("\n".join(a_pipe.get_feature_names_out()) + "\n")
    c_pipe = P.build_preprocessor(configs["C"], dictionary).fit(train)
    (METRICS / "transformed_feature_names_C.txt").write_text("\n".join(c_pipe.get_feature_names_out()) + "\n")

    # 3. Rare-category analysis (training data) --------------------------------------------------
    nominal_all = P.column_groups(configs["A"], dictionary)["nominal"]
    P.rare_level_summary(train, nominal_all).to_csv(METRICS / "rare_category_analysis.csv", index=False)

    # 4. Missingness and derived-feature definedness (training data) -----------------------------
    built = configs["B"].builder().fit(train).transform(train)
    missing = F.academic_record_missing_mask(train)
    non_grade = [c for c in F.ACADEMIC_COLUMNS if "(grade)" not in c]
    raw_zeros = (train.loc[~missing, non_grade] == 0)
    kept_zeros = (built.loc[~missing.to_numpy(), non_grade] == 0)
    to_json({
        "train_rows": int(len(train)),
        "academic_record_missing": int(missing.sum()),
        "academic_record_missing_by_course": train.loc[missing, "Course"].value_counts().to_dict(),
        "course_171_in_train": int((train["Course"] == 171).sum()),
        "grade_undefined_1st_excl_missing": int(((train[F.cu("1st", "approved")] == 0) & ~missing).sum()),
        "grade_undefined_2nd_excl_missing": int(((train[F.cu("2nd", "approved")] == 0) & ~missing).sum()),
        "nan_counts_after_builder_B": {c: int(v) for c, v in built.isna().sum().items() if v},
        "legitimate_zero_cells_raw_non_grade": int(raw_zeros.to_numpy().sum()),
        "legitimate_zero_cells_after_builder": int(kept_zeros.to_numpy().sum()),
        "legitimate_zeros_all_preserved": bool((raw_zeros.to_numpy() == kept_zeros.to_numpy()).all()),
        "split_integrity": split_checks,
    }, "missingness_summary.json")

    clustering = F.clustering_frame(train)
    to_json({
        "features": F.CLUSTERING_FEATURES,
        "n_features": len(F.CLUSTERING_FEATURES),
        "nan_counts_train": {c: int(v) for c, v in clustering.isna().sum().items() if v},
        "exclusions": F.CLUSTERING_EXCLUSIONS,
        "higher_education_codes": sorted(F.HIGHER_EDUCATION_CODES),
        "train_means": clustering.mean().round(4).to_dict(),
    }, "clustering_features.json")

    # 5. Training-only illustrative transformations are not written to the public tree.
    # Individual student rows and row identifiers are excluded from published artefacts.
    print(dims[["configuration", "candidate_raw", "raw_after_redundancy_removal", "columns_before_encoding",
                "columns_after_encoding", "nan_after_transform"]].to_string(index=False))


if __name__ == "__main__":
    main()
