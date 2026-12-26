"""Write notebooks/06_responsible_ai.ipynb (then execute it with nbconvert).

Usage:
    .venv/bin/python scripts/build_phase8_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/06_responsible_ai.ipynb
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md("""# Phase 8 — Responsible AI: subgroup behaviour of the frozen top-20% policy

Results come from `scripts/run_phase8_responsible_ai.py`, which reads only saved Phase 5-7 artefacts.
No model is refitted and the held-out data are not reopened: held-out subgroup numbers are the
counts frozen in `outputs/final_evaluation/subgroup_metrics_top20.csv`. Differences are descriptive
(one policy, one sample of 885 students). They are not evidence of discrimination and not causal
effects."""),
    code("""import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
M, FIG = ROOT / "outputs/metrics/phase8", ROOT / "outputs/figures/phase8"
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
summary = json.loads((M / "run_summary.json").read_text())
print("reference levels:", summary["reference_levels"])
print("held-out data reopened:", summary["held_out_data_reopened"], "| models refitted:", summary["models_refitted"])"""),
    md("""## 1. Interval methods, checked on a published example

Differences use Newcombe's hybrid score interval (built from the Wilson intervals of the two rates).
Ratios use the Katz log interval, which is undefined when a count is zero."""),
    code("""from src import fairness as F
print("Newcombe 56/70 vs 48/80:", [round(v, 4) for v in F.newcombe_difference(56, 70, 48, 80)], "(published: 0.2, 0.0524, 0.3339)")
print("Katz 20/100 vs 10/100:", [round(v, 3) for v in F.katz_ratio(20, 100, 10, 100)])"""),
    md("## 2. Selection rates and debtor prevalence (demographic parity, base rates)"),
    code("""d = pd.read_csv(M / "fairness_disparities.csv")
cols = ["model", "attribute", "level", "reference_level", "level_numerator", "level_denominator",
        "reference_numerator", "reference_denominator", "difference", "difference_ci_low", "difference_ci_high",
        "ratio", "ratio_ci_low", "ratio_ci_high", "flags"]
display(d[(d.metric == "prevalence") & (d.model == "B_LR")][cols].round(3))
display(d[d.metric == "selection_rate"][cols].round(3))
print("Phase 8 subgroup figures that displayed small-sample held-out metrics are not published.")"""),
    md("## 3. Error rates (equal opportunity, equalized odds) and precision (predictive parity)"),
    code("""for m in ["recall_tpr", "false_positive_rate", "precision"]:
    print(m); display(d[d.metric == m][cols].round(3))
print("Small-sample held-out error-rate figures are omitted from the public copy.")"""),
    md("## 4. Range across levels per attribute"),
    code("""s = pd.read_csv(M / "fairness_attribute_summary.csv")
display(s[s.metric.isin(["selection_rate", "recall_tpr", "false_positive_rate", "precision"])]
        [["model", "attribute", "metric", "min_level", "max_level", "min_value", "max_value", "range",
          "min_max_ratio", "equalized_odds_max_range", "any_flagged_level"]].round(3))"""),
    md("""## 5. C vs C-S: does removing explicit sensitive attributes reduce disparities?

C-S is configuration C without Gender, Age, International, Marital status and Educational special
needs (Displaced is retained). The selection overlap comes from the saved held-out predictions."""),
    code("""display(pd.read_csv(M / "selection_overlap.csv").round(3))
c = pd.read_csv(M / "c_vs_cs_disparity_change.csv")
display(c[c.metric.isin(["selection_rate", "recall_tpr", "false_positive_rate"])].drop(columns="criterion").round(3))
print("The C vs C-S disparity figure is omitted because it displayed small-sample contrasts.")"""),
    md("## 6. Proxy evidence (development data, Phase 5)"),
    code("""display(pd.read_csv(M / "proxy_evidence.csv").round(4))
display(Image(FIG / "fig06_proxy_relationships.png"))"""),
    md("## 7. Development vs held-out subgroup selection rates"),
    code("""display(pd.read_csv(M / "dev_vs_test_selection.csv").round(3))
print("The development-versus-held-out selection figure is omitted because it displayed flagged small groups.")"""),
    md("""## 8. Interpretation

See `docs/methodology.md` and `docs/final_project_summary.md` for fairness definitions, limitations and the supportive-use constraint. Phase 8 reproduction requires excluded row-level prediction files; published fairness numbers are in `outputs/metrics/phase8/`."""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = Path(__file__).resolve().parents[1] / "notebooks" / "06_responsible_ai.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
