"""Write notebooks/05_clustering.ipynb (then execute it with nbconvert).

Usage:
    .venv/bin/python scripts/build_phase6_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/05_clustering.ipynb
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md("""# Phase 6 — K-Means segmentation of development students

Results come from `scripts/run_phase6_clustering.py`; this notebook reads the saved outputs and
re-fits the selected clustering live to confirm the assignments. Development partition only; the
885 test rows stay sealed. Clusters are built without debtor status, outcomes, tuition, scholarship,
classifier scores, macro indicators or protected demographics; debtor rates are computed only after
K was fixed."""),
    code("""import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=UserWarning)
M, FIG = ROOT / "outputs/metrics/phase6", ROOT / "outputs/figures/phase6"
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)"""),
    md("## 1. Feature configuration and distance influence"),
    code("""display(pd.read_csv(M / "distance_influence.csv").round(3))
display(pd.read_csv(M / "distance_influence_by_group.csv"))
display(pd.read_csv(M / "clustering_feature_correlations.csv", index_col=0).round(2))"""),
    md("## 2. K selection (internal metrics and stability only)"),
    code("""display(pd.read_csv(M / "k_selection_metrics.csv").round(3))
json.loads((M / "k_selection.json").read_text())"""),
    code("""for f in ["fig01_silhouette_db_vs_k.png", "fig02_inertia_vs_k.png", "fig04_stability_vs_k.png"]:
    display(Image(FIG / f))"""),
    md("### Live check: re-fit the selected clustering and compare with the saved assignments"),
    code("""from src import clustering as CL
from src.data_loader import load_dataset
from src.splits import get_partition, load_split
from sklearn.metrics import adjusted_rand_score
dev = get_partition(load_dataset(), load_split(), "train")
_, Z = CL.fit_matrix(CL.clustering_matrix(dev))
k = json.loads((M / "k_selection.json").read_text())["selected_k"]
labels = CL.relabel_by_size(CL.fit_kmeans(Z, k, 42).labels_)
saved = pd.read_csv(M / "cluster_assignments_dev.csv")
print("identical assignments:", bool((saved["cluster"].to_numpy() == labels).all()),
      "| ARI", adjusted_rand_score(saved["cluster"], labels))"""),
    md("## 3. Cluster structure and missing records"),
    code("""display(pd.read_csv(M / "centroids_original_units.csv").round(2))
display(pd.read_csv(M / "feature_separation.csv").round(3))
display(pd.read_csv(M / "cluster_vs_missing_record.csv"))
for f in ["fig03_cluster_sizes.png", "fig06_cluster_profile_heatmap.png", "fig08_feature_separation.png",
          "fig05_pca_projection.png"]:
    display(Image(FIG / f))"""),
    md("## 4. Post-selection profiles and observed debtor rates"),
    code("""p = pd.read_csv(M / "cluster_profiles.csv")
display(p.set_index("name").T)
display(Image(FIG / "fig07_debtor_rate_by_cluster.png"))
display(pd.read_csv(M / "oof_scores_by_cluster.csv").round(3))"""),
    md("## 5. Sensitivity runs (with age; fitted without the 156 suspected missing records)"),
    code("""display(pd.read_csv(M / "sensitivity_runs.csv").round(3))
s = pd.read_csv(M / "sensitivity_profiles.csv")
display(s[["run", "cluster", "n", "median_completion_rate_2nd_sem", "median_Age at enrollment",
           "pct_evening_attendance", "pct_mother_higher_education", "debtors", "debtor_rate"]].round(3))"""),
]

if __name__ == "__main__":
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    path = Path(__file__).resolve().parents[1] / "notebooks" / "05_clustering.ipynb"
    nbf.write(nb, path)
    print(f"Wrote {path}")
