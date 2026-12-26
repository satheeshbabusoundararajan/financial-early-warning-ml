# Final Evaluation Protocol (Phase 7) — frozen before the test partition is opened

Date frozen: 2026-12-11. Machine-readable version: `configs/final_evaluation_protocol.yaml`
(authoritative where the two differ in detail). Both files, `src/final_evaluation.py` and
`scripts/run_phase7_final_evaluation.py` are committed **before** the 885-row test partition is
opened. The runner records the commit hash (`git HEAD`) in `outputs/final_evaluation/evaluation_manifest.json`.
It refuses to run if any of these files differs from the committed version, if earlier phase
outputs are modified, or if the evaluation has already been performed.

Nothing in this protocol may be changed in response to held-out results. Test outcomes are never
used to tune, replace or re-select models, thresholds, subgroups, clusters or case-selection rules.

## 1. Data, partition and code

| Item | Frozen value |
|---|---|
| Raw dataset | `data/raw/uci_697_data.csv`, SHA-256 `a1b1a653…74801b` (4,424 rows) |
| Split file | `outputs/splits/frozen_split_seed42.json`, SHA-256 `3b5a3d87…73e7cc` (seed 42, stratified on `Debtor`) |
| Development rows | 3,539 (402 debtors); SHA-256 of sorted ids `551614cd…1d82c3` |
| Test rows | 885 (101 debtors); SHA-256 of sorted ids `212ed476…dd687c` |
| Feature manifest | `configs/feature_manifest.csv`, SHA-256 `dfd5bc50…d6e7dd` |
| Base commit | `63384ea` (all Phase 0–6 work); protocol commit recorded at run time |
| Positive class | `Debtor = 1`; outputs are risk scores, not calibrated probabilities |

## 2. Models (no further tuning)

All are built as `build_strategy_pipeline(model, config, dictionary, "none")` with the parameters
below, and fitted once on all 3,539 development rows. Before test access, fold refits on the persisted
folds must reproduce the Phase 3/4 OOF scores (max |difference| ≤ 1e-9). This was checked in
rehearsal: ≤ 1.7e-16 for all six models with a persisted reference.

| Id | Role | Config | Model | Parameters |
|---|---|---|---|---|
| B_LR | primary | B | Logistic Regression | C 0.1, balanced class weights; l2, lbfgs, max_iter 5000, seed 42 |
| C_LR | primary | C | Logistic Regression | C 0.3, no weighting; l2, lbfgs, max_iter 5000, seed 42 |
| B_RF | comparison | B | Random Forest | 500 trees, max_depth 10, min_samples_leaf 5, max_features sqrt, no weighting, seed 42 |
| C_GB | comparison | C | Gradient Boosting | lr 0.03, 300 trees, max_depth 2, min_samples_leaf 1, subsample 1.0, no weighting, seed 42 |
| A_LR | diagnostic (uses tuition; not deployable) | A | Logistic Regression (Phase 3) | C 1.0, no weighting |
| Dummy | baseline | — | DummyClassifier (prior) | constant score = development prevalence |
| CS_LR | responsible-AI sensitivity (not a replacement) | C-S | Logistic Regression | C 0.3, no weighting |

**C-S** is C minus the five Phase 4 S2 attributes: Gender, Age at enrollment, International, Marital
Status, Educational special needs. That leaves 11 raw features. Phase 4's S2 run used an untuned
Logistic Regression (C 1.0), so C-S at C 0.3 gets its development CV reference computed by the
runner on the persisted folds before the test set is opened.

**Preprocessing** (unchanged, `src/preprocessing.build_preprocessor`): academic builder
(Course 171 zero records set to missing, plus indicators and engineered features, A/B only) → one-hot
(min_frequency 0.01, infrequent_if_exist) / binary mode imputation / numeric median imputation
(+ StandardScaler for Logistic Regression). All fitted on development rows only.

**Artefacts:** `outputs/models/final/*.joblib`, git-ignored by project convention and regenerable
deterministically. Their SHA-256 values are recorded in the manifest.

## 3. Metrics

- **Ranking:** Average Precision (step-wise) and ROC-AUC.
- **Default threshold (score > 0.5), secondary diagnostic only:** accuracy, balanced accuracy,
  precision, recall, F1, specificity, false-positive rate, false-negative rate, confusion matrix,
  and the number and proportion flagged. Precision is NaN when nobody is flagged, never 0.

## 4. Outreach policies

- **Ranking:** score descending, ties broken by ascending `row_id` (label-independent;
  `top_k_selection`). K = floor(capacity × n).
- **Primary:** top 20% = **177** of 885. **Secondary:** top 10% = **88**.
- **Reported:** TP, FP, FN, TN; Precision@K and Recall@K with Wilson 95% intervals;
  F1 = 2TP/(K + positives); lift = Precision@K / observed held-out prevalence; boundary score and
  the number of ties at the boundary.
- **Counts:** the deterministic integer counts are primary. Tie-averaged expected counts are
  reported separately and labelled. The test boundary score may differ from development because
  the policy is capacity-based.

## 5. Uncertainty

- **Bootstrap.** 2,000 resamples of the 885 test rows with replacement (seed 42, not stratified).
  Percentile 95% intervals. Conditional on the frozen fitted models, so training variability is not
  included.
- **Metrics:** AP, ROC-AUC, and precision, recall and lift at 10% and 20%. For the policy metrics,
  the ranking and K are **recomputed in every resample**.
- **Paired differences** on the same resamples, for AP, ROC-AUC and precision@20%:
  - B_LR − C_LR
  - B_RF − B_LR
  - C_GB − C_LR
  - C_LR − CS_LR
  - A_LR − B_LR
  - B_LR − Dummy
  - C_LR − Dummy
- **Wilson 95% intervals** for observed precision@K, recall@K and every subgroup proportion.
- **Interpretation.** Intervals are descriptive, with no multiplicity adjustment and roughly 101
  positives. No statistical superiority is claimed from point estimates.

## 6. Subgroups (data for Phase 8; frozen now)

- **Models:** B_LR, C_LR and CS_LR. **Policy:** the same global top-20% selection; no group
  thresholds, and sensitive attributes never alter selection.
- **Attributes:**
  - Gender;
  - age band (Phase 5 development bands 17–19, 20–22, 23–29, 30+);
  - International;
  - marital status (code 1 single vs other codes pooled);
  - Educational special needs;
  - Displaced.
- **Per level:** n, positives, negatives, prevalence, number and proportion selected, TP/FP/FN/TN,
  precision, recall (true-positive rate), false-positive rate, false-negative rate, and Wilson
  intervals.
- **Flags:** n < 30; positives < 10; negatives < 10; selected < 10; undefined metrics (NaN plus a
  flag, never 0).

## 7. Held-out clustering

- **Model:** Phase 6 primary clustering (8 features, development-fitted median imputation and
  scaling, K-Means K = 4, n_init 20, seed 42, ids relabelled by development size).
- **Reproduction check:** the refit must reproduce the saved development assignments exactly.
- **Test assignment:** development-fitted preprocessing + `predict`. No refit on test rows, no PCA
  refit, names unchanged.
- **Reported:**
  - test cluster sizes;
  - silhouette of test rows in the development-fitted space (descriptive);
  - debtor counts and rates with Wilson intervals;
  - development vs test profiles;
  - top-20% selection rates by cluster for B_LR and C_LR.

## 8. Case studies

- **Models:** B_LR and C_LR.
- **Categories** under the top-20% policy:
  - TP: selected debtor;
  - FN: missed debtor;
  - FP: selected non-debtor.
- **Eligibility (data quality).** All of the following must hold, otherwise the row goes to the
  error-analysis log:
  - the academic record is present;
  - approved ≤ enrolled in both semesters;
  - credited ≤ approved in both semesters;
  - grade > 0 whenever approved > 0.
- **Selection:** among eligible rows, sort by score ascending then `row_id`, and take position
  (m − 1)//2 (the lower median). An empty category is reported as empty.
- **Reported:**
  - case id;
  - label, score and rank;
  - whether selected;
  - non-sensitive attributes;
  - the exact log-odds decomposition by builder column (must equal `decision_function` = logit(score));
  - cluster.
- **Withheld:** values (not contributions) of attributes whose data-dictionary sensitivity is not
  "none".

## 9. Development vs test

- **Development, labelled "model-selection CV score":** fold-mean AP and ROC-AUC (5 persisted folds).
- **Development, pooled out-of-fold:** ROC-AUC, plus precision, recall and lift at 10% and 20%.
- **Test, labelled "final independent test performance":** the same quantities on the 885 test rows.

## 10. Rehearsal and changes before freezing

The full runner was rehearsed with `--rehearsal`: models fitted on development folds 1–4 and
evaluated on development fold 0 (708 rows), with no test access. The rehearsal results are
development information and were used only to debug code.

Changes made after the rehearsal and before this freeze:

- figure layout (legend position, label wrapping);
- writing "none" for empty subgroup flags;
- building model parameters via `set_params`, identical to Phase 5's `tuned_template`.

No model, metric, policy or subgroup definition was changed.

## 11. Execution

```bash
python scripts/run_phase7_final_evaluation.py          # once; refuses a second run
python scripts/run_phase7_final_evaluation.py --verify # recompute in memory and compare; never overwrites
```

Outputs: `outputs/final_evaluation/`, `outputs/figures/phase7/`, `outputs/models/final/`.
