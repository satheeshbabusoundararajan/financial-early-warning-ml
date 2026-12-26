"""Write notebooks/04_explainability.ipynb (then execute it with nbconvert).

Usage:
    .venv/bin/python scripts/build_phase5_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/04_explainability.ipynb
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md("""# Phase 5 — Explainability of the selected models

Results come from `scripts/run_phase5_explainability.py`; this notebook reads the saved outputs and
re-derives one case explanation live. Development partition only; the 885 test rows stay sealed.
Explanations describe how the **fitted models** use their inputs (association in this dataset),
not causes of debt. Scores are risk scores, not calibrated probabilities."""),
    code("""import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=UserWarning)
M, FIG = ROOT / "outputs/metrics/phase5", ROOT / "outputs/figures/phase5"
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
run = json.loads((M / "run_summary.json").read_text())
pd.DataFrame(run["models"])[["label", "experiment_id", "max_abs_diff_vs_phase4_oof", "permutation_seconds"]]"""),
    md("## 1. Logistic Regression coefficients and contrasts"),
    code("""cols = ["column", "unit", "effect_mean", "effect_sd", "folds_same_sign", "odds_multiplier", "training_sd_original_units"]
for cfg in "BC":
    s = pd.read_csv(M / f"lr_coefficient_summary_{cfg}.csv")
    print(f"Configuration {cfg}: numeric and binary inputs")
    display(s[s.kind != "nominal"].sort_values("effect_mean")[cols].round(3))"""),
    code("""for cfg in "BC":
    s = pd.read_csv(M / f"lr_coefficient_summary_{cfg}.csv")
    n = s[(s.kind == "nominal") & ~s.is_reference_any_fold & (s.folds_present == 5)]
    print(f"Configuration {cfg}: largest within-variable contrasts (vs modal level)")
    display(n.reindex(n.effect_mean.abs().sort_values(ascending=False).index).head(10)[cols[:-1] + ["share_of_training_rows"]].round(3))
    print("Variable-level magnitude: SD of each feature's log-odds contribution")
    display(pd.read_csv(M / f"lr_contribution_spread_{cfg}.csv").head(10).round(3))"""),
    code("""display(Image(FIG / "fig03a_lr_odds_multipliers.png")); display(Image(FIG / "fig03b_lr_category_contrasts.png"))"""),
    md("## 2. Grouped permutation importance (validation folds, AP)"),
    code("""s = pd.read_csv(M / "permutation_raw_summary.csv")
for eid, g in s.groupby("experiment_id", sort=False):
    print(eid)
    display(g[["group", "ap_drop_mean", "ap_drop_fold_sd", "ap_drop_repeat_sd", "folds_negative", "rank",
               "best_fold_rank", "worst_fold_rank"]].head(10).round(4))"""),
    code("""for f in ["fig01_permutation_importance_B.png", "fig02_permutation_importance_C.png",
          "fig04_lr_vs_tree_importance.png", "fig05_importance_rank_stability.png", "fig07_model_input_importance_B.png"]:
    display(Image(FIG / f))
print(json.dumps(json.loads((M / "model_family_comparison.json").read_text()), indent=1))"""),
    md("## 3. Correlated features and redundancy"),
    code("""print(json.loads((M / "course171_vs_missing_indicator.json").read_text()))
display(pd.read_csv(M / "redundancy_associations.csv").round(3))
display(pd.read_csv(M / "semester_importance_split.csv").round(4))"""),
    md("## 4. Sensitive attributes (observational; for Phase 8)"),
    code("""display(pd.read_csv(M / "sensitive_permutation_dependence.csv").round(4))
display(pd.read_csv(M / "sensitive_proxy_associations.csv").round(3))
display(pd.read_csv(M / "sensitive_group_top20_selection_dev.csv").round(3))"""),
    md("## 5. Development case explanations (log-odds decomposition)"),
    code("""cases = pd.read_csv(M / "case_summaries_dev.csv")
display(cases.drop(columns=["experiment_id"]).round(4))
display(Image(FIG / "fig06_development_case_explanations.png"))"""),
    md("### Live check: re-derive case B-1 from its fold model"),
    code("""from src import explainability as X, features as F
from src.data_dictionary import load_data_dictionary
from src.data_loader import load_dataset
from src.splits import get_partition, load_split, train_fold_ids
d = load_data_dictionary(); split = load_split()
dev, folds = get_partition(load_dataset(), split, "train"), train_fold_ids(split)
case = cases.set_index("case_id").loc["B-1"]
template = X.tuned_template("logistic_regression", F.primary_configs(d)["B"], d,
                            {"model__C": 0.1, "model__class_weight": "balanced"})
fm = X.fit_fold_models(template, dev, folds)[int(case["fold"])]
row = fm["val"][fm["val"]["row_id"] == case["row_id"]]
expl = X.explain_row(fm["pipe"], row)
logit = expl["contribution"].sum()
print(f"sum of contributions {logit:.6f}; decision_function {fm['pipe'].decision_function(row)[0]:.6f}; "
      f"sigmoid {1 / (1 + np.exp(-logit)):.6f}; persisted OOF score {case['score']:.6f}")"""),
]

if __name__ == "__main__":
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    path = Path(__file__).resolve().parents[1] / "notebooks" / "04_explainability.ipynb"
    nbf.write(nb, path)
    print(f"Wrote {path}")
