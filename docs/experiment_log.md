# Experiment Log

This public log keeps the technical record of the frozen research run: commands, settings,
validation checks and aggregate findings. Individual row identifiers, internal review documents
and original-workspace commit hashes have been omitted. Reported numbers are unchanged.

Append one dated entry per run that produces results. Include the phase, command, configuration,
outputs written and key observations. If a published number later needs a wording correction, add
a dated correction entry rather than silently rewriting the earlier finding.

---

## 2026-12-10 — Phase 0: Project initialisation

- **Command:** environment setup only; no data downloaded, no models trained.
- **Environment:** Python 3.12.14 (`uv`), packages pinned in `requirements-lock.txt`
  (numpy 2.5.5, pandas 2.3.3, scikit-learn 1.7.2, imbalanced-learn 0.14.2, shap 0.54.1,
  matplotlib 3.11.2, seaborn 0.13.2).
- **Validation:** `pytest -q` environment smoke tests.
- **Reference review:** official UCI documentation and the dataset paper. Earlier unvalidated draft metrics were not carried forward.
- **Outputs:** none.

---

## 2026-12-10 — Phase 1: Dataset acquisition and EDA

- **Command:** `.venv/bin/python scripts/run_phase1_eda.py`; notebook executed with
  `jupyter nbconvert --execute --inplace notebooks/01_exploratory_data_analysis.ipynb`.
- **Data:** UCI #697 `data.csv`, SHA-256 `a1b1a653…b74801b`, 4,424 × 37, CC BY 4.0,
  DOI 10.24432/C5MC89. Retrieved via HTTPS with 60 s timeouts.
- **Split:** created once with seed 42 (stratified on `Debtor`, test 20%, 5 stratified folds) →
  `outputs/splits/frozen_split_seed42.json`. Train 3,539 (402 debtors, 11.36%); test 885
  (101, 11.41%; sealed, not opened). All integrity checks pass.
- **Key results:** prevalence 11.37%; no missing values; no identical rows; all codes documented;
  180 all-zero academic records, all in Course 171; Tuition × Debtor (train) V = 0.40 with 53% of
  debtors up to date on tuition; macro indicators form 10 cohort profiles with debtor rate
  7.2–24.2%; strongest enrollment-time association: age (r_rb = 0.236, AUC 0.618).
- **Debtor timing:** undocumented → retrospective classification framing.
- **Models trained:** none.
- **Validation:** `pytest -q` → 29 passed. Pipeline rerun produced byte-identical outputs
  (20 metric tables + split file).
- **Outputs:** `outputs/metrics/phase1/` (CSV/JSON), `outputs/figures/phase1/` (11 PNG),
  `configs/data_dictionary.csv`, `docs/dataset_documentation.md`.

---

## 2026-12-10 — Phase 2: Preprocessing and feature engineering

- **Command:** `.venv/bin/python scripts/run_phase2_preprocessing.py` (deterministic; rerun-safe).
- **Data used:** training partition only (3,539 rows). Test partition not opened.
- **Configurations:** candidate raw counts A/B/C = 32/31/18; after removing redundant
  `Daytime/evening attendance` and `Nacionality`: 30/29/16. Columns before encoding (raw +
  indicators + engineered): 37/36/16. After one-hot (min_frequency 0.01): **106/105/85**.
  Sensitivity configs S1–S5 defined (77–108 columns), not run.
- **Missingness (train):** 156 all-zero academic records, all Course 171 (of 178 Course 171
  students in train). Undefined grades (approved = 0, record present): 411 (1st sem), 535 (2nd).
  One inconsistent training record (8 units without evaluation > 5 enrolled) → 2nd-sem
  completion rate NaN. Individual row identifiers are not published. Legitimate zeros preserved:
  13,474 of 13,474 cells.
- **Rare categories:** one-hot width of the 8 nominal features falls from 195 levels (no pooling) to
  77 at min_frequency 0.01 (`rare_category_analysis.csv`).
- **Validation:** 0 NaN and 0 inf in every transformed matrix; `pytest -q` → 70 passed.
- **Models trained / resampling / clustering:** none.
- **Outputs:** `configs/feature_manifest.csv`, `outputs/metrics/phase2/` (dimensions, configuration
  JSON, transformed feature names, rare-category analysis, missingness summary, clustering features,
  training-only missingness and clustering summaries). Individual transformation examples are
  not published.

---

## 2026-12-11 — Phase 3: Baseline classification (A/B/C × 5 algorithms)

- **Command:** `.venv/bin/python scripts/run_phase3_baselines.py` (~20 s); notebook built with
  `scripts/build_phase3_notebook.py` and executed with nbconvert.
- **Data:** development partition only (3,539 rows, 402 debtors); persisted 5 folds (training
  2,831/2,832 rows, validation 707/708). Test partition sealed (verified: `PermissionError`).
- **Pre-experiment verification:** checksum, split integrity, A − tuition = B, C enrollment-time
  only, per-fold preprocessing isolation (imputer medians and one-hot categories equal values
  recomputed from each fold's training rows; scaler saw 2,831/2,832 rows), unseen-code handling
  in both cases (with/without an infrequent group). `pre_experiment_verification.json`.
- **Models (untuned, seed 42, no class weights/resampling/threshold tuning):** Dummy (prior); LR
  (L2, C=1, lbfgs, max_iter 5000, scaled inputs); Decision Tree (depth 6, min leaf 20); Random
  Forest (500 trees, sqrt features); Gradient Boosting (100 trees, lr 0.1, depth 3).
- **Key results (fold-mean AP ± SD; prevalence 0.114):**
  A: LR 0.423 ± 0.031, RF 0.405, GB 0.397, DT 0.371.
  B: RF 0.256 ± 0.026, LR 0.252 ± 0.018, GB 0.247 ± 0.015, DT 0.209 ± 0.043.
  C: GB 0.222 ± 0.011, LR 0.221 ± 0.013, RF 0.213 ± 0.016, DT 0.166 ± 0.016.
  A − B: +0.15 to +0.17 for every model, positive in 5/5 folds. B − C: +0.025 to +0.044,
  positive in 18 of 20 model-fold pairs.
  Default threshold (score > 0.5): B and C recall ≤ 0.06; B Random Forest flagged 3 students, none
  debtors. Accuracy ≈ 0.88 everywhere, Dummy 0.886.
  Top 10% (K = 353, pooled OOF): precision B 0.26–0.32, C 0.23–0.28 (random 0.114).
- **Validation:** OOF coverage complete and unique for all 15 experiments; rerun byte-identical
  except fit times; `pytest -q` → 89 passed.
- **Correction to the Phase 2 entry:** Course 33 is pooled as infrequent at min_frequency
  0.01. An earlier note said all 17 courses were kept. Fold-fitted widths: A 106–108, B 105–107,
  C 85–87.
- **Outputs:** `outputs/metrics/phase3/`, `outputs/figures/phase3/fig01–fig06`. Out-of-fold
  prediction tables were written locally and are not published.

---

## 2026-12-11 — Correction to the Phase 3 entry (reporting only; no numbers changed)

"A − B: +0.15 to +0.17 for every model" refers to the **mean** paired
difference for the four non-Dummy models (0.149–0.171); individual fold differences range from
0.070 (Decision Tree, fold 0) to 0.254 (Decision Tree, fold 1), all 20 positive. The Dummy is
excluded from the tuition claim. Tuition is described as potentially leaky with undocumented
timing. Pooled vs fold-averaged metrics are labelled. The public methodology note records the
corrected tuition comparison.

---

## 2026-12-11 — Phase 4: Imbalance handling, tuning, sensitivity and operating points

- **Command:** `.venv/bin/python scripts/run_phase4_advanced.py` (~4 min); notebook
  `scripts/build_phase4_notebook.py` + nbconvert → `notebooks/03_advanced_analytics.ipynb`.
- **Settings:** predeclared in `configs/experiment.yaml` → `phase4` before any run.
- **Data:** development partition only, persisted folds; test partition sealed (verified).
  Phase 3 baselines reproduced (max |Δscore| ≤ 1e-16).
- **Experiments (36, IDs in `experiment_registry.csv`):** 20 imbalance (B RF, B LR, C GB, C LR ×
  none / class_weight / ROS 0.5 / ROS 1.0; C also SMOTENC 0.5 / 1.0), 4 tuned, 12 sensitivity
  (S1–S5).
- **Key results (fold-mean AP):** no imbalance strategy improved AP (class weight −0.002 to +0.002;
  ROS LR −0.010 to −0.013; SMOTENC C −0.026 to −0.044, 0/5 folds). Class weighting raised default
  recall (B LR 0.057 → 0.602). SMOTENC B omitted: 99.2% synthetic rows with fractional counts,
  ~5% completion-rate inconsistencies. Tuned: B RF 0.274 (+0.018; alternative folds +0.003),
  B LR 0.255, C GB 0.231 (alternative folds +0.022), C LR 0.224. Preferred (predeclared rule):
  tuned LR for B (C 0.1, balanced) and C (C 0.3). S3 +0.002/+0.003, S4 +0.001/+0.005 (no benefit
  from Phase 2 treatments); S1 B +0.006/+0.015; S2 C GB −0.016. Top 20% (pooled OOF): B LR tuned
  precision 0.245, recall 0.430, lift 2.15; C LR tuned 0.233 / 0.410 / 2.05; random 0.114.
  Proposed policy: fixed 20% capacity (not tested on held-out data).
- **Validation:** OOF coverage complete for all 36 experiments; tuned settings reproduce grid fold
  APs; second full run byte-identical metrics (OOF scores ≤ 1.1e-16); `pytest -q` → 102 passed.
- **Outputs:** `outputs/metrics/phase4/`, `outputs/figures/phase4/fig01–fig09`. Out-of-fold
  prediction tables were written locally and are not published.

---

## 2026-12-11 — Phase 5: Explainability of the selected models

- **Command:** `.venv/bin/python scripts/run_phase5_explainability.py` (~2.5 min); notebook
  `scripts/build_phase5_notebook.py` + nbconvert → `notebooks/04_explainability.ipynb`.
- **Design:** predeclared in `configs/experiment.yaml` → `phase5`; approved operating policy in
  `approved_operating_policy`.
- **Data:** development partition only; test partition sealed (verified); Phase 3/4 outputs
  unchanged vs git.
- **Models:** B LR (C 0.1, balanced), C LR (C 0.3) primary; B tuned RF, C tuned GB comparison.
  Fold models refitted on persisted folds reproduce Phase 4 OOF scores (max |Δ| ≤ 1.7e-16).
  No hyperparameter search.
- **Methods:** per-fold LR coefficients, contrasts vs modal level, contribution spread; permutation
  importance on validation folds (AP, 10 repeats, seed 42) at original-input level (semester fields
  as whole-semester blocks; derivatives recomputed) and model-input level; redundancy diagnostics;
  sensitive-attribute dependence, proxies and descriptive top-20% selection rates; log-odds
  decompositions of six median-score development cases (not published). SHAP deferred.
- **Key results:** original-input AP drop — B LR: 2nd-semester record 0.072, Course 0.019,
  Previous qualification 0.017, Application mode 0.016, 1st-semester record 0.013 (both semesters
  0.080); B RF: 2nd-semester 0.078, 1st-semester 0.021 (both 0.111); C LR: Course 0.032, Previous
  qualification 0.028, Application mode 0.022; C GB: Course 0.035, Age 0.034, Previous
  qualification 0.021. LR vs tree importance Spearman: B 0.81, C 0.48. Fold-ranking agreement
  (mean pairwise Spearman) 0.39–0.47. Age vs Application mode correlation ratio 0.75; Course 171
  vs missing indicator Cramér's V 0.93. Top-20% (dev, B LR) selection: age 30+ 40.4% vs 17–19 8.8%;
  male 27.9% vs female 15.8%.
- **Validation:** decompositions reconstruct every case's decision score and OOF score; second run
  byte-identical CSVs; `pytest -q` → 111 passed.
- **Outputs:** `outputs/metrics/phase5/`, `outputs/figures/phase5/` (aggregate figures only),
  `docs/methodology.md`. Case-level tables and figures are not published.

---

## 2026-12-11 — Phase 5 addendum: grouped permutation of Age and Application mode

- **Command:** `.venv/bin/python scripts/run_phase5_age_mode_addendum.py`.
- **Method:** reuses the Phase 5 fold models and `permutation_drops` (AP, 10 repeats, seed 42);
  development data only.
- **Key results (mean AP drop; Age / Application mode / joint):** B LR −0.003 / 0.016 / 0.011;
  B RF 0.002 / 0.008 / 0.011; C GB 0.034 / 0.005 / 0.042; C LR −0.000 / 0.022 / 0.023. Joint minus
  sum of singles within ±0.0025 (fold SDs 0.01–0.02): roughly additive; each model relies mainly on
  one member of the pair.
- **Outputs:** `outputs/metrics/phase5_addendum/`.

---

## 2026-12-11 — Phase 6: K-Means segmentation of development students

- **Command:** `.venv/bin/python scripts/run_phase6_clustering.py` (~50 s); notebook
  `scripts/build_phase6_notebook.py` + nbconvert → `notebooks/05_clustering.ipynb`.
- **Design:** predeclared in `configs/experiment.yaml` → `phase6`; cluster names added after
  selection.
- **Data:** development partition only (3,539); test partition sealed (verified); Phase 3/4/5
  outputs unchanged vs git.
- **Method:** 8 features (Phase 2 clustering set minus Age); median imputation + StandardScaler fitted
  on development rows; K-Means (n_init 20, lloyd, seed 42) for K = 2–10; initialisation,
  single-start and 80%-subsample ARI; predeclared rule; selection saved before profiling.
- **Key results:** eligible K 2–4; selected K = 4 (silhouette 0.328, DB 1.34; init ARI 0.9999,
  subsample ARI 0.952, min 0.779). Sizes 2,017/598/542/382. Separation R²: attendance 0.97, mother
  higher education 0.69, completion 0.60/0.59, admission grade 0.03. Debtor rates (after selection):
  8.7% (175/2,017), 22.2% (133/598, CI 19.1–25.7%), 9.2% (50/542), 11.5% (44/382). Missing
  records: 108 in cluster 0, 48 in cluster 2; present-only refit ARI 0.998. With-age ARI 0.942.
  B LR top-20% selects 58.5% of the low-completion cluster.
- **Validation:** second run byte-identical except K = 10 inertia (1.8e-12); notebook re-fit
  identical assignments; `pytest -q` → 122 passed.
- **Outputs:** `outputs/metrics/phase6/` (aggregate tables), `outputs/figures/phase6/fig01–fig08`,
  `docs/methodology.md`. Per-row cluster assignments are not published.

---

## 2026-12-11 — Phase 7: protocol freeze, rehearsal and single held-out evaluation

- **Protocol:** `configs/final_evaluation_protocol.yaml` + `docs/final_evaluation_protocol.md`, with
  `src/final_evaluation.py`, `scripts/run_phase7_final_evaluation.py` and tests, frozen before
  test access. The evaluation manifest records the original protocol commit.
- **Rehearsal (development only):** `--rehearsal` (fit on folds 1–4, evaluate on fold 0, 708 rows);
  used to debug code only; output git-ignored. C-S development CV (persisted folds): fold-mean AP
  0.226 (SD 0.010). All six protocol pipelines reproduce Phase 3/4 OOF scores (≤ 1.7e-16).
- **Final evaluation:** `.venv/bin/python scripts/run_phase7_final_evaluation.py` (23 s); test opened
  2026-12-11 20:33:05 UTC; fitted on 3,539 development rows; evaluated on 885 (101 debtors).
- **Key results (test):** AP — B LR 0.280 (bootstrap CI 0.211–0.375), C LR 0.252 (0.188–0.344),
  B RF 0.249, C GB 0.267, A LR 0.458, C-S LR 0.240, Dummy 0.114. ROC-AUC — B LR 0.751, C LR 0.696.
  Top 20% (177): B LR TP 49 / FP 128 / FN 52, precision 0.277, recall 0.485, lift 2.43; C LR 45,
  0.254, 0.446, 2.23. Top 10% (88): B LR precision 0.307, C LR 0.352. Paired B − C: AP +0.028
  (−0.017, 0.075), ROC-AUC +0.056 (0.014, 0.097). Clusters (frozen development model): test
  silhouette 0.327; low-completion cluster 37/172 = 21.5% (dev 22.2%).
- **Validation:** `--verify` rerun: all tables identical; `pytest -q` → 137 passed; a second final
  run is refused.
- **Outputs:** `outputs/final_evaluation/` (aggregate tables), `outputs/figures/phase7/fig01–fig07`.
  Model binaries, row-level predictions, case tables and held-out cluster assignments are not
  published.

## 2026-12-11 — Correction to the Phase 7 entry (no outputs changed)

- The Phase 7 entry's paired B − Dummy and C − Dummy precision@20% differences (+0.119, +0.096) are
  relative to the Dummy's deterministic row_id-order selection (28/177 = 0.158). Against random
  outreach (101/885 = 0.114) the point differences are +0.163 and +0.140. AP and ROC-AUC unaffected.
- "Leakage gap" should read tuition-associated performance inflation (temporal leakage suspected);
  final A and B differ in regularisation and weighting (Phase 3 is the controlled comparison).
- The `--verify` rerun and artefact tests re-score test rows as reproducibility checks only; there
  was one authorised evaluation. Corrections recorded in `docs/methodology.md`.

## 2026-12-11 — Phase 8: responsible-AI analysis from saved artefacts

- **Command:** `.venv/bin/python scripts/run_phase8_responsible_ai.py` (~3 s). Inputs: Phase 7
  `subgroup_metrics_top20.csv`, `test_predictions.csv`, `test_policy_metrics.csv`; Phase 5 sensitive
  tables and addendum (SHA-256 in `outputs/metrics/phase8/run_summary.json`). No refits, no data
  loading, held-out data not reopened; earlier outputs verified unchanged via git. The row-level
  prediction table is not published; quote fairness numbers from the aggregate Phase 8 tables.
- **Method:** each level vs the attribute's largest level; differences with Newcombe hybrid score
  intervals, ratios with Katz log intervals; undefined values NaN and flagged; no multiplicity
  adjustment.
- **Key results (held-out, top 20%):** selection male vs female B 92/329 vs 85/556 (+0.127,
  0.071–0.185), C 100/329 vs 77/556 (+0.165); age 23–29 vs 17–19 C 61/135 vs 23/364 (+0.389, ratio
  7.15; prevalence ratio 2.49). C recall 17–19 5/26 vs 23–29 18/24. Precision differences: no
  unflagged interval excludes zero. C vs C-S: gender selection identical, age differences −0.016 /
  −0.027, overlap 166/177 (Jaccard 0.88). B smaller disparities than C on 16/18 unflagged comparisons.
- **Validation:** `tests/test_fairness.py` (11 tests; Newcombe published example reproduced);
  notebook `notebooks/06_responsible_ai.ipynb` executed.
- **Outputs:** `outputs/metrics/phase8/` (8 CSV + run_summary.json), `outputs/figures/phase8/`.
  Public copies later suppressed detailed metrics for held-out international (n = 23) and
  special-needs (n = 8) groups and omitted the Phase 8 figures that displayed those groups.
