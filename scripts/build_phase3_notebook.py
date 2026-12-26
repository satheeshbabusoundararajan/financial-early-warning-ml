"""Write notebooks/02_baseline_classification.ipynb (then execute it with nbconvert).

Usage:
    .venv/bin/python scripts/build_phase3_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline_classification.ipynb
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md("""# Phase 3 — Baseline classification (retrospective debtor classification)

Results are produced by `scripts/run_phase3_baselines.py`; this notebook reads its saved outputs and
re-runs one cheap experiment live to demonstrate fold-isolated preprocessing. Development
(training) partition only — the test partition stays sealed. All numbers are **model-selection CV
scores**, not final test performance. Model outputs are **risk scores**, not calibrated probabilities."""),
    code("""import json, sys, warnings
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=UserWarning)
M, FIG = ROOT / "outputs/metrics/phase3", ROOT / "outputs/figures/phase3"
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)"""),
    md("## 1. Pre-experiment verification"),
    code("""v = json.loads((M / "pre_experiment_verification.json").read_text())
{k: v[k] for k in ["test_partition_sealed", "a_minus_tuition_equals_b", "a_b_symmetric_difference",
                   "c_all_enrollment_time", "training_rows_per_fold", "split_integrity"]}"""),
    code("""u = v["unseen_category_behaviour"]
print("Unseen code -> infrequent column when the group exists:", u["case1_unseen_to_infrequent"])
print("Unseen code -> all zeros when no infrequent group exists:", u["case2_unseen_all_zeros"])
pd.DataFrame(v["course_pooling_by_fold_config_C"]).T"""),
    md("## 2. Fold-isolated preprocessing: one live re-run (Logistic Regression, configuration C)"),
    code("""from src import classification as C, features as F
from src.data_dictionary import load_data_dictionary
from src.data_loader import load_dataset
from src.splits import get_partition, load_split, train_fold_ids
d = load_data_dictionary(); split = load_split(); df = load_dataset()
dev, folds = get_partition(df, split, "train"), train_fold_ids(split)
oof, records = C.cross_validate_oof("logistic_regression", F.primary_configs(d)["C"], d, dev, folds)
pd.DataFrame(records)[["fold", "train_rows", "val_rows", "preprocess_fit_rows", "scaler_n_samples_seen",
                       "imputer_medians_match_fold", "onehot_categories_match_fold", "n_features_transformed"]]"""),
    code("""saved = pd.read_csv(ROOT / "outputs/predictions/phase3_oof_predictions.csv")
saved_lr_c = saved.query("configuration == 'C' and model == 'logistic_regression'").reset_index(drop=True)
print("Live re-run reproduces saved OOF scores:", bool((abs(saved_lr_c["score"] - oof["score"]) < 1e-12).all()))"""),
    md("## 3. Model-selection CV results (mean ± SD over the 5 persisted folds)"),
    code("""s = pd.read_csv(M / "cv_summary.csv")
cols = ["average_precision", "roc_auc", "recall", "precision", "balanced_accuracy", "accuracy", "prop_flagged"]
table = s[["configuration", "model"]].copy()
for c in cols:
    table[c] = s[f"{c}_mean"].map("{:.3f}".format) + " ± " + s[f"{c}_std"].map("{:.3f}".format)
table"""),
    code("""display(Image(FIG / "fig01_ap_by_configuration.png"))"""),
    md("## 4. Paired fold differences in AP (descriptive; folds share training rows, so they are not independent)"),
    code("""p = pd.read_csv(M / "paired_fold_differences_ap.csv")
p[["comparison", "mean_diff", "std_diff", "folds_positive", "n_folds"]].round(3)"""),
    md("## 5. Default threshold (score > 0.5), pooled OOF"),
    code("""o = pd.read_csv(M / "oof_pooled_default_threshold.csv")
o[["configuration", "model", "recall", "precision", "accuracy", "tp", "fp", "fn", "n_flagged"]].round(3)"""),
    code("""display(Image(FIG / "fig05_confusion_matrices_leading_B_C.png"))"""),
    md("## 6. Precision-recall and ROC curves (pooled OOF)"),
    code("""for f in ["fig02_pr_curves_B.png", "fig03_pr_curves_C.png", "fig04_roc_curves_B_C.png"]:
    display(Image(FIG / f))"""),
    md("## 7. Illustrative outreach capacities (hypothetical 10% / 20%)"),
    code("""t = pd.read_csv(M / "oof_pooled_capacity.csv")
t[["configuration", "model", "capacity", "k", "precision_at_k", "recall_at_k", "lift", "n_tied_at_cutoff"]].round(3)"""),
    code("""display(Image(FIG / "fig06_capacity_precision_recall.png"))"""),
    md("## 8. Candidates for Phase 4 (configurations B and C only)"),
    code("""json.loads((M / "phase4_candidates.json").read_text())"""),
]

if __name__ == "__main__":
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    path = Path(__file__).resolve().parents[1] / "notebooks" / "02_baseline_classification.ipynb"
    nbf.write(nb, path)
    print(f"Wrote {path}")
