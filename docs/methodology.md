# Methodology

This note records the research design, evaluation protocol and modelling decisions used in the
Financial Early Warning System (FEWS) study. Aggregate results live under `outputs/`.

## Problem and framing

The study asks whether routinely recorded academic, socioeconomic and demographic attributes can
**rank** students by recorded debtor status (`Debtor = 1`) for a hypothetical, supportive outreach
list. A secondary task clusters student profiles; debtor rates are examined only after clusters are
formed, and the label is never a clustering input.

Official documentation does not establish when `Debtor` was recorded. Results are therefore
**retrospective classification of recorded status**, not prediction of future delinquency.

## Dataset and partitions

- Source: UCI Machine Learning Repository #697, CC BY 4.0.
- 4,424 records; 503 with `Debtor = 1` (11.37%).
- Stratified 80/20 split, seed 42: 3,539 development / 885 held-out records.
- Stratified 5-fold cross-validation on the development partition.
- The held-out partition was opened once, after the evaluation protocol was frozen.

Raw data, split indices and row-level predictions are not published in this repository. Phase 1
re-downloads the official CSV and can recreate a local split for development work.

## Leakage-aware feature configurations

| Config | Role | Contents |
|--------|------|----------|
| A | Diagnostic only | Leakage-reduced set plus `Tuition fees up to date` |
| B | Primary leakage-reduced | Enrollment features, scholarship, first-year semester fields, missingness indicators, engineered academic features |
| C | Enrollment-time | Features plausibly known at enrollment; no semester, tuition, scholarship or macro fields |
| C-S | Fairness sensitivity | C minus selected sensitive demographic attributes |

Always excluded: `Debtor` as a feature, original `Target`, redundant attendance (determined by
course), and nationality when `International` is kept. Macroeconomic indicators are treated as
cohort proxies and excluded from A/B/C.

Preprocessing, imputation, encoding and any resampling are fitted inside training folds only.
Nominal codes are not treated as continuous variables.

## Models and selection

Compared algorithms: Dummy (class prior), Logistic Regression, Decision Tree, Random Forest and
Gradient Boosting.

Primary model-selection metric: **Average Precision (AP)**. The constant-score AP baseline equals
positive-class prevalence. Operational metrics additionally include Precision@Top-K, Recall@Top-K
and lift at illustrative 10% and 20% capacities.

Imbalance strategies (class weighting, random oversampling, SMOTENC) were evaluated on development
data only. None improved AP. SMOTENC was rejected for configuration B after an integrity audit of
synthetic academic records.

Preferred models, chosen on development data with a simplicity heuristic when ranking quality was
comparable:

- B Logistic Regression (`C=0.1`, balanced class weights)
- C Logistic Regression (`C=0.3`)

Comparison models: B Random Forest and C Gradient Boosting.

## Operating policy

The predeclared primary hypothetical policy is **fixed top-20% capacity** (177 of 885 held-out
records). Top 10% is secondary. Individual ties are broken by a deterministic, label-independent
rule. Scores are ranking scores, not calibrated probabilities.

## Held-out evaluation

Held-out evaluation used frozen models and a pre-committed protocol. Test results were not used to
tune, replace or re-select models, thresholds, clusters or subgroups.

Primary held-out results (B Logistic Regression):

- AP 0.280 (95% bootstrap CI 0.211–0.375) versus prevalence baseline 0.114
- ROC-AUC 0.751
- Top 20%: 49 of 101 recorded debtors among 177 selected; precision 0.277; recall 0.485; lift 2.43
- Random selection expectation at the same capacity: approximately 20.2

## Explainability, clustering and fairness

- Grouped permutation importance and logistic coefficients are the primary explanation methods.
  SHAP was deferred.
- K-Means used eight non-label features. A predeclared rule selected K = 4 (silhouette ≈ 0.328,
  weak structure). Clustering is descriptive and showed no incremental predictive value for ranking.
- Fairness analysis used saved subgroup counts. Selection / TPR / FPR gaps by age, gender and
  related attributes exceeded base-rate gaps. Removing explicit sensitive attributes left most
  selections unchanged, consistent with proxy dependence. These are descriptive findings, not
  claims of discrimination, causality or deployment readiness.
- Held-out international students (n = 23) and special-needs records (n = 8) are retained only as
  sample sizes and limitation flags. Detailed held-out performance metrics for those groups are
  suppressed because the samples are too small for stable interpretation and raise privacy
  concerns. Development model-selection rates for special-needs records (n = 43) are omitted.
  Training-partition debtor rates are omitted for any subgroup with n < 30.

## Constraints retained in this portfolio

- No prospective validation and no measured intervention benefit.
- Supportive use only (counselling / assistance), never punitive action.
- Not a deployed product and not a Purdue-endorsed operational system.
- Naming Purdue University identifies academic origin only. It is not university approval of this
  portfolio release.
