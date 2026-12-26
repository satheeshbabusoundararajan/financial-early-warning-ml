"""Write notebooks/03_advanced_analytics.ipynb (then execute it with nbconvert).

Usage:
    .venv/bin/python scripts/build_phase4_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/03_advanced_analytics.ipynb
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md("""# Phase 4 — Imbalance handling, tuning, sensitivity and operating points

Results come from `scripts/run_phase4_advanced.py`; this notebook reads the saved outputs and re-runs
one cheap comparison live. Development partition only (3,539 students); the 885 test rows stay
sealed. All numbers are **development CV estimates**; those involving selection (tuning, thresholds)
are optimistic. The task is retrospective debtor classification; outputs are risk scores."""),
    code("""import json, sys, warnings
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=UserWarning)
M, FIG = ROOT / "outputs/metrics/phase4", ROOT / "outputs/figures/phase4"
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)
json.loads((M / "verification.json").read_text())"""),
    md("## 1. Imbalance strategies (ranking vs operating point)"),
    code("""imb = pd.read_csv(M / "imbalance_comparison.csv")
imb[["configuration", "model", "strategy", "average_precision_mean", "average_precision_std", "mean_diff",
     "folds_positive", "recall_mean", "precision_mean", "prop_flagged_mean", "precision_at_10_mean"]].round(3)"""),
    code("""display(Image(FIG / "fig01_imbalance_strategies_ap.png")); display(Image(FIG / "fig09_ranking_vs_default_recall.png"))"""),
    md("### Live check: class weighting changes scores and the default operating point, not the ranking"),
    code("""from src import classification as C, features as F, imbalance as I, evaluation as E
from src.data_dictionary import load_data_dictionary
from src.data_loader import load_dataset
from src.splits import get_partition, load_split, train_fold_ids
d = load_data_dictionary(); split = load_split(); df = load_dataset()
dev, folds = get_partition(df, split, "train"), train_fold_ids(split)
cfg = F.primary_configs(d)["C"]
rows = []
for strategy in ["none", "class_weight"]:
    oof, _ = C.cross_validate_pipeline(I.build_strategy_pipeline("logistic_regression", cfg, d, strategy), cfg,
                                       "logistic_regression", dev, folds, strategy)
    m = E.threshold_metrics(oof["y_true"], oof["score"])
    rows.append({"strategy": strategy, "pooled_AP": m["average_precision"], "mean_score": oof["score"].mean(),
                 "recall_at_0.5": m["recall"], "flagged_at_0.5": m["n_flagged"]})
pd.DataFrame(rows).round(3)"""),
    md("## 2. SMOTENC synthetic-data integrity (fold-0 training rows)"),
    code("""audit = json.loads((M / "smotenc_integrity_audit.json").read_text())
pd.DataFrame([{"configuration": a["configuration"], "ratio": a["ratio"], "check": k, **v}
              for cfg in audit.values() for a in cfg for k, v in a["checks"].items()]).round(3)"""),
    md("## 3. Bounded hyperparameter search"),
    code("""pd.read_csv(M / "tuning_summary.csv").drop(columns=["search_space"]).round(4)"""),
    code("""display(Image(FIG / "fig02_baseline_vs_improved_ap.png"))
pd.read_csv(M / "alternative_fold_check.csv").round(4)"""),
    md("## 4. Feature and preprocessing sensitivity (one factor at a time)"),
    code("""sens = pd.read_csv(M / "sensitivity_results.csv")
sens[["configuration", "model", "average_precision_mean", "average_precision_std", "mean_diff", "std_diff", "folds_positive"]].round(4)"""),
    code("""display(Image(FIG / "fig03_sensitivity_paired_ap.png"))
pd.read_csv(M / "s3_course171_breakdown.csv").round(4)"""),
    md("## 5. Selection (predeclared rule) and operating points"),
    code("""sel = json.loads((M / "selection.json").read_text())
{c: {k: sel[c][k] for k in ["best_by_mean_ap", "best_mean_ap", "eligibility_floor", "preferred", "preferred_mean_ap", "preferred_params"]} for c in sel}"""),
    code("""ops = pd.read_csv(M / "operating_points.csv")
ops[["label", "policy", "evaluation", "threshold", "precision", "recall", "f1", "n_flagged", "fn", "lift"]].round(3)"""),
    code("""for f in ["fig04_pr_curves_leading_candidates.png", "fig05_precision_recall_vs_threshold.png",
          "fig06_f1_flagged_vs_threshold.png", "fig07_capacity_comparison.png",
          "fig08_confusion_matrices_operating_points.png"]:
    display(Image(FIG / f))"""),
    code("""json.loads((M / "proposed_operating_policy.json").read_text())"""),
]

if __name__ == "__main__":
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    path = Path(__file__).resolve().parents[1] / "notebooks" / "03_advanced_analytics.ipynb"
    nbf.write(nb, path)
    print(f"Wrote {path}")
