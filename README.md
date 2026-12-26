# Financial Early Warning System (FEWS)

A leakage-aware machine learning study of recorded student debtor status.

Originally developed as an individual graduate research project at Purdue University. This
repository contains a curated portfolio implementation. Course materials, assessment documents
and submitted academic reports are not included. Purdue University is named only to identify
academic origin. This is a personal professional portfolio, not an official university release
or institutional endorsement.

**Case study:** [satheeshbabu.dev/work/financial-early-warning-system](https://satheeshbabu.dev/work/financial-early-warning-system/)

> This is a retrospective ranking study on a public research dataset. It is not a deployed
> product, a validated intervention system, or a Purdue-endorsed operational solution.

---

## Overview

Institutions often learn about student financial difficulty only after obligations are overdue.
This project asks a narrower, testable question: **can routinely recorded academic,
socioeconomic and demographic attributes rank students by recorded debtor status well enough to
prioritise a hypothetical supportive outreach list?**

The work has two tasks:

1. **Binary ranking / classification** of `Debtor = 1`. Model outputs are ranking scores, not
   calibrated probabilities.
2. **Unsupervised segmentation** of student profiles. Debtor rates are inspected only after
   clusters are formed; the label is never a clustering input.

Official documentation does not establish when `Debtor` was recorded. Results are therefore
interpreted as **retrospective classification of recorded status**, not prediction of future
delinquency, production deployment, or demonstrated business outcomes.

---

## Business problem and motivation

Financial hardship can threaten retention, while outreach capacity is limited. A ranking model
could, in principle, help staff prioritise voluntary counselling or assistance. The operational
question is ranking quality under a fixed capacity, not automated financial decision-making.

Any later use would need human review. The intended action is supportive. Punitive holds, service
denial or enrollment restriction are out of scope.

---

## Research objectives

- Compare classifiers on an imbalanced educational dataset.
- Measure how performance changes when potentially leaky or later-observed features are removed.
- Test whether class weighting, oversampling or threshold changes improve ranking quality.
- Evaluate a fixed-capacity outreach policy on a sealed held-out set.
- Describe student segments and subgroup ranking patterns without causal or fairness claims.

---

## Dataset and attribution

- **Dataset:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
  *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository.
  [https://doi.org/10.24432/C5MC89](https://doi.org/10.24432/C5MC89)
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Source page:** [UCI #697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
- **Size:** 4,424 student records; 503 with recorded debtor status (11.37%).
- **Held-out evaluation population:** 885 records, including 101 recorded debtors.

Raw data are not redistributed here. Phase 1 downloads the official CSV and verifies a pinned
SHA-256. See `docs/dataset_documentation.md` and `NOTICE.md`.

The public extract comes from one Portuguese polytechnic and covers academic years 2008/09–2018/19.
It is not a general institutional decision system.

---

## Technical architecture and ML workflow

```mermaid
flowchart LR
  A[UCI dataset] --> B[Schema validation]
  B --> C[Stratified 80/20 split]
  C --> D[Training-only EDA]
  D --> E[Leakage-aware features A/B/C]
  E --> F[Fold-local preprocessing]
  F --> G[5-fold CV model comparison]
  G --> H[Imbalance and selection]
  H --> I[Frozen protocol]
  I --> J[Single held-out evaluation]
  J --> K[Explainability / clustering / fairness]
```

Development used a frozen stratified split and 5-fold cross-validation. Preprocessing, imputation,
encoding and any resampling were fitted inside training folds. After development decisions were
recorded, the held-out set was evaluated once.

Reusable logic lives in `src/`. Phase runners live in `scripts/`. Aggregate results live in
`outputs/`.

---

## Technology stack

| Layer | Tools |
|-------|--------|
| Language | Python 3.12 |
| Data | pandas, NumPy |
| Modelling | scikit-learn, imbalanced-learn |
| Evaluation | Average Precision, ROC-AUC, Precision/Recall@Top-K, lift, bootstrap intervals |
| Plots | matplotlib, seaborn |
| Testing | pytest |
| Environment | `uv` + `requirements-lock.txt` |

The original held-out evaluation was recorded with Python 3.12.14 and scikit-learn 1.7.2.

---

## Data leakage prevention

Three feature configurations isolate information timing and leakage risk:

| Config | Role | Contents |
|--------|------|----------|
| **A** | Diagnostic only | Leakage-reduced set **plus** tuition-fee status |
| **B** | Primary leakage-reduced | Enrollment features, scholarship, first-year semester fields, missingness indicators, engineered academic features |
| **C** | Enrollment-time | Features plausibly known at enrollment |

Configuration A is never treated as deployable. Development CV showed a large A−B Average
Precision gap when tuition status was included. That pattern is consistent with a leaky or
contemporaneous payment field; temporal leakage is suspected, not proven.

The original academic outcome (`Target`) is always excluded. Macroeconomic fields are treated as
cohort proxies and excluded from A/B/C.

---

## Model comparison and selection

Compared algorithms: Dummy baseline, Logistic Regression, Decision Tree, Random Forest and
Gradient Boosting.

Average Precision was the primary selection metric because the positive class is uncommon.
Accuracy is not informative here: a constant non-debtor baseline already scores highly.

After development comparison:

- Preferred primary model: **B Logistic Regression** (`C=0.1`, balanced weights)
- Enrollment-time counterpart: **C Logistic Regression** (`C=0.3`)
- Comparison models: B Random Forest and C Gradient Boosting

Class weighting and oversampling changed default operating points but did not improve Average
Precision. SMOTENC was rejected for configuration B after synthetic records failed integrity
checks. When ranking quality was comparable, the simpler Logistic Regression models were preferred.

---

## Verified experimental results

Held-out numbers below are read from saved aggregate artefacts in `outputs/final_evaluation/`.

**Primary model: B Logistic Regression**

| Quantity | Value |
|----------|------:|
| Student records analysed | 4,424 |
| Held-out records | 885 |
| Recorded debtors in the held-out population | 101 |
| Average Precision | 0.280 |
| ROC-AUC | 0.751 |
| Top-20% capacity | 177 records |
| Recorded debtors identified | **49 of 101** |
| Recall at 20% outreach capacity | 48.5% |
| Precision at 20% capacity | 0.277 |
| Lift over random selection | **2.43×** |
| Random selection expectation | approximately **20.2** |

The primary ranking placed about 29 more recorded debtors in the outreach list than random
selection of the same size would be expected to capture.

Enrollment-time C Logistic Regression identified 45 of 101 at the same capacity (AP 0.252).
Diagnostic A, which includes tuition status, is reported only to quantify leakage risk (AP 0.458).

![Held-out recorded debtors identified at 20% capacity](docs/figures/heldout_top20_debtors.png)

![Held-out Average Precision by model](docs/figures/heldout_average_precision.png)

![Held-out precision-recall curves](docs/figures/heldout_precision_recall.png)

![Held-out precision and recall at fixed capacity](docs/figures/heldout_capacity_curves.png)

The paired B−C Average Precision difference is +0.028 with a bootstrap interval that includes
zero. These figures describe retrospective ranking quality on one held-out extract.

---

## Operational interpretation of fixed-capacity outreach

The predeclared primary policy selects the top 20% of held-out records (177 of 885). Top 10% is a
secondary check.

At 20% capacity, the primary model recovered 48.5% of recorded debtors, with precision 0.277.
About three in four selected records were not recorded debtors. That false-positive volume is
expected under this prevalence and capacity. It is one reason any later use would need human
review.

The Dummy baseline's observed top-20% precision under a deterministic tie rule is 0.158. The
random-selection expectation used above is the prevalence benchmark, 0.114, or about 20.2 debtors.

No actual outreach, retention improvement or prevented default was measured.

---

## Responsible AI, fairness and interpretability

For the primary model, development-fold grouped permutation importance was largest for the
second-semester record, followed by course, previous qualification and application mode. These
are associations with ranking scores, not causal effects.

Held-out subgroup summaries showed selection, true-positive and false-positive gaps by age,
gender and related attributes that exceeded the corresponding base-rate gaps. Removing explicit
sensitive attributes from the enrollment-time model left 166 of 177 top-20% selections unchanged,
which is consistent with proxy dependence. Clear precision disparities were not established.

Held-out international students (n = 23) and special-needs records (n = 8) are too small for
published performance metrics. Those rows keep sample size and limitation flags only. Fairness
intervals for the remaining groups are approximate sample estimates.

K-Means selected K = 4 by a predeclared rule. Structure is weak (silhouette ≈ 0.328). A
low first-year completion cluster had a higher observed debtor rate, but clustering provided
complementary description only; no incremental predictive value was demonstrated.

The analysis does not claim fairness, causality, regulatory compliance or deployment readiness.

---

## Limitations

- No prospective or temporal validation. Label timing is undocumented.
- No evidence of intervention benefit, retention gain or workload reduction.
- Single institution and a random split.
- Scores are uncalibrated ranking scores.
- Discrimination is modest.
- Fairness findings are descriptive sample estimates.
- Not ready for institutional deployment.

---

## Installation and reproducibility

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
source .venv/bin/activate
python scripts/run_phase1_eda.py
```

Three different activities should not be confused:

1. **Locally reproducible workflows.** After the UCI file is downloaded, Phases 1–6 can be rerun
   on a local development split. Those reruns are optional and do not replace the frozen published
   numbers.
2. **Saved aggregate results.** Headline held-out and fairness numbers should be quoted from
   `outputs/final_evaluation/` and `outputs/metrics/phase8/`.
3. **Workflows that need excluded artefacts.** Phase 7, Phase 8, and some notebook cells require
   row-level predictions, split indices, case files or model binaries. Those files are intentionally
   omitted, so those workflows cannot be re-executed from the public tree alone.

See `docs/reproducibility.md`.

---

## Repository structure

```text
LICENSE      MIT license for original project code and documentation
NOTICE.md    Dataset attribution and third-party license notes
configs/     Experiment settings, data dictionary, feature manifest, evaluation protocol
docs/        Methodology, dataset notes, reproducibility, AI usage, figures
src/         Data, features, models, evaluation, clustering and fairness code
scripts/     End-to-end phase runners
notebooks/   Narrative notebooks; outputs cleared; some cells need local artefacts
tests/       pytest suite, with explicit skips for excluded research artefacts
outputs/     Aggregate metrics and figures from the frozen research run
data/        Placeholders only; raw data are downloaded locally
```

---

## Testing

```bash
pytest -q
```

On a fresh clone, data-dependent tests skip until the dataset and local split exist. Tests that
need intentionally excluded artefacts also skip, with an explicit reason. A skip is not treated
as successful validation of those artefacts.

---

## AI-assisted development

AI assistance was extensive.

- **Cursor’s AI coding agent** helped with the project code. I guided it to execute tests and
  scenarios, ran the experiments, debugged failures, generated the figures and tables, drafted
  phase reviews, interpretations and documentation, and drafted the original project report.
- **ChatGPT (OpenAI)** independently reviewed the plan and later phases and specified
  methodological requirements and corrections.
- An earlier idea draft used **Google Gemini** and **Microsoft Copilot**. None of those draft
  results are used here.

**My role.** I chose the problem and dataset, wrote the project specification, made the
phase-gate decisions, relayed independent reviews and approved their incorporation, and reviewed
the results. I take responsibility for the content. See `docs/ai_usage_log.md`.

---

## License

Original project code and documentation are licensed under the [MIT License](LICENSE).
The UCI dataset remains under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and is
not relicensed here. Third-party packages keep their own licenses. See `NOTICE.md`.
Naming Purdue University identifies academic origin only. It is not university approval of this
code release and does not authorize relicensing of third-party materials.

---

## Citation

If you reuse this work, cite the UCI dataset (CC BY 4.0) and:

Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting Student Dropout and
Academic Success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
