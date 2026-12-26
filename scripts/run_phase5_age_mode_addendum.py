"""Phase 5 addendum: grouped permutation of Age at enrollment and Application mode (development only).

Usage:  .venv/bin/python scripts/run_phase5_age_mode_addendum.py

Phase 5 found that C Gradient Boosting uses Age where C Logistic Regression uses Application mode.
This permutes each alone and both jointly (same row permutation) on the validation folds of the
Phase 5 fold models, to measure their combined predictive information. Same settings as Phase 5
(AP, 10 repeats, seed 42); singles are re-estimated here, so they differ slightly from Phase 5.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import explainability as X  # noqa: E402
from src import features as F  # noqa: E402
from src.classification import positive_class_scores  # noqa: E402
from src.data_dictionary import load_data_dictionary  # noqa: E402
from src.data_loader import PROJECT_ROOT, TARGET, load_dataset  # noqa: E402
from src.splits import get_partition, load_split, train_fold_ids  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "metrics" / "phase5_addendum"
CFG = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment.yaml").read_text())["phase5"]
GROUPS = {"Age at enrollment": ["Age at enrollment"], "Application mode": ["Application mode"],
          "Age + Application mode (joint)": ["Age at enrollment", "Application mode"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dictionary, split = load_data_dictionary(), load_split()
    dev, folds = get_partition(load_dataset(), split, "train"), train_fold_ids(split)
    configs = F.primary_configs(dictionary)
    tuning = pd.read_csv(PROJECT_ROOT / "outputs" / "metrics" / "phase4" / "tuning_summary.csv").set_index("experiment_id")
    rows = []
    for block in (CFG["primary_models"], CFG["comparison_models"]):
        for cfg_name, spec in block.items():
            params = {f"model__{k}": v for k, v in spec["params"].items()}
            assert params == __import__("json").loads(tuning.loc[spec["experiment_id"], "selected_params"])
            fitted = X.fit_fold_models(X.tuned_template(spec["model"], configs[cfg_name], dictionary, params), dev, folds)
            for fold, fm in fitted.items():
                drops = X.permutation_drops(lambda Z, p=fm["pipe"]: positive_class_scores(p, Z), fm["val"], fm["val"][TARGET],
                                            GROUPS, CFG["permutation_importance"]["n_repeats"],
                                            CFG["permutation_importance"]["seed"], fold)
                rows.append(drops.assign(experiment_id=spec["experiment_id"]))
    drops = pd.concat(rows, ignore_index=True)
    drops.to_csv(OUT / "age_application_mode_repeats.csv", index=False)
    per_fold = drops.groupby(["experiment_id", "group", "fold"])["ap_drop"].mean().reset_index()
    summary = per_fold.groupby(["experiment_id", "group"])["ap_drop"].agg(["mean", "std", "min", "max"]).reset_index()
    wide = summary.pivot(index="experiment_id", columns="group", values="mean")
    wide["joint_minus_sum_of_singles"] = (wide["Age + Application mode (joint)"] - wide["Age at enrollment"]
                                          - wide["Application mode"])
    summary.to_csv(OUT / "age_application_mode_summary.csv", index=False)
    wide.reset_index().to_csv(OUT / "age_application_mode_comparison.csv", index=False)
    print(wide.round(4).to_string())


if __name__ == "__main__":
    main()
