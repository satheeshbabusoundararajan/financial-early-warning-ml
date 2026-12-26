# Dataset Documentation — UCI #697

Verified on 2026-12-10 against the official sources listed below. The machine-readable data
dictionary is `configs/data_dictionary.csv`; generated statistics are in `outputs/metrics/phase1/`.

## 1. Identity and provenance

| Item | Value | Source |
|------|-------|--------|
| Name | Predict Students' Dropout and Academic Success | UCI page / API |
| Repository ID | 697 | UCI API |
| Landing page | https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success | — |
| Data file | https://archive.ics.uci.edu/static/public/697/data.csv | UCI API `data_url` |
| Dataset DOI | 10.24432/C5MC89 | UCI API `dataset_doi` |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) | UCI landing page; also stated in Realinho et al. (2022) |
| Creators | Valentim Realinho, Mónica Vieira Martins, Jorge Machado, Luís Baptista | UCI API |
| Year created / last updated | 2021 / 26 Feb 2024 | UCI API |
| Earlier deposit | Zenodo, DOI 10.5281/zenodo.5777339 | Realinho et al. (2022) |
| Institution | Polytechnic Institute of Portalegre, Portugal | Realinho et al. (2022) |
| Enrollment period | Academic years 2008/2009 to 2018/2019 | Realinho et al. (2022) |
| Funding | SATDAP – Capacitação da Administração Pública, grant POCI-05-5762-FSE-000191 | UCI API |
| Unit of observation | "Each instance is a student" | UCI API |
| Recommended split | 80% train / 20% test (as used by the creators) | UCI API |

### Files and checksum

| File | SHA-256 | Notes |
|------|---------|-------|
| `data.csv` (used) | `a1b1a6531bbb93a5c7fdf0093b47172776652a4ffb12342fb79655c85b74801b` | Comma-separated, UTF-8 with BOM, 495,642 bytes |
| Archive `.zip` (`data.csv`, semicolon-separated, dated 2023-05-23) | `e90e55fd65ec462ae283ebeb2cca409319e3460ed898d8754f62fb35cc83a65d` | Same 4,424 × 37 values; two header spellings differ (`Marital status`, trailing tab in `Daytime/evening attendance`); semester grades differ by < 5×10⁻⁹ (float formatting) |

The checksum is pinned in `src/data_loader.py`. Raw files and the official metadata/variable table
(`uci_697_metadata.json`, with retrieval timestamp) are stored in `data/raw/` (git-ignored) and are
re-downloaded by `scripts/run_phase1_eda.py`.

### Citations

Dataset:
> Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout
> and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89

Data descriptor (primary documentation used for timing):
> Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting Student Dropout and
> Academic Success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146

Paper requested by the creators on the UCI page:
> Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021). Early
> prediction of student's performance in higher education: a case study. *Trends and Applications
> in Information Systems and Technologies*, vol. 1, Advances in Intelligent Systems and Computing.
> Springer. https://doi.org/10.1007/978-3-030-72657-7_16

## 2. Verified structure

- 4,424 rows; 36 features + `Target`; all numeric except `Target` (Dropout / Enrolled / Graduate).
- Column names and order match the official variable table exactly.
- No missing cells (consistent with the UCI statement "has_missing_values: no").
- No identical rows, even when ignoring `Target` and `Debtor`.
- Every coded value of every categorical variable appears in the official code list.
- `Debtor`: 503 positives (11.37%), 3,921 negatives.
- `Target`: Graduate 2,209; Dropout 1,421; Enrolled 794.

## 3. How the dataset was built (Realinho et al., 2022)

1. **National Competition data (CNAES):** yearly admission databases → "Data at Enrollment".
2. **Student records (Academic Management System):** 13,992 rows × 398 columns, filtered (old
   courses, Erasmus) and de-duplicated → **Demographic** and **Socioeconomic** data.
3. **Student evaluations:** → academic data at the end of the 1st and 2nd semesters.
4. **Merge:** macroeconomic data (PORDATA) added; "rigorous data preprocessing to handle anomalies,
   unexplainable outliers, and missing values"; outcome assigned "at the end of the normal duration
   of the course (3 years, except Nursing which has 4 years)".

## 4. Attribute groups and documented timing

| Group (paper Table 1) | Attributes | Documented timing |
|---|---|---|
| Demographic | Marital status, Nationality, Displaced, Gender, Age at enrollment, International | Known at enrollment |
| Socioeconomic | Mother's/Father's qualification and occupation, Educational special needs, **Debtor**, **Tuition fees up to date**, **Scholarship holder** | Described generally as known at enrollment; sourced from the AMS student-records extract; **no reference date** for the status flags |
| Macroeconomic | Unemployment rate, Inflation rate, GDP | Added at merge, one value per cohort |
| Academic at enrollment | Application mode, Application order, Course, Daytime/evening attendance, Previous qualification | At enrollment |
| Not in paper Table 1 | Previous qualification (grade), Admission grade | Pre-enrollment grades per UCI variable table |
| Academic, end of 1st semester | 6 curricular-unit variables | End of semester 1 |
| Academic, end of 2nd semester | 6 curricular-unit variables | End of semester 2 |
| Target | Dropout / Enrolled / Graduate | End of normal programme duration |

### Timing of `Debtor`: conclusion

The documentation does not state when `Debtor` (or `Tuition fees up to date`, or
`Scholarship holder`) was recorded. These are time-varying statuses, each stored as a single flag
per student, extracted from an administrative system for cohorts spanning eleven academic years.
They may describe the situation at enrollment, during the first year, or at the time of extraction.

**The dataset supports retrospective debtor classification only.** No result in this project will
be described as predicting future delinquency.

## 5. Documentation discrepancies found

| # | Discrepancy | Handling |
|---|-------------|----------|
| D1 | UCI lists semester `grade` variables as Integer; values are real-valued averages | Typed as continuous |
| D2 | UCI description of `Curricular units 2nd sem (without evaluations)` says "1st semester" | Treated as a typo; 2nd-semester variable |
| D3 | `Application order` documented as 0 (first choice) – 9 (last); observed values: 0 (1 row), 1 (3,026), 2–6, 9 (1 row) | Likely 1 = first choice; kept as ordinal; rare 0 and 9 noted |
| D4 | Paper reports 35 attributes and omits the two grade variables from Table 1; UCI file has 36 | UCI file and variable table treated as authoritative |
| D5 | Paper Table 2–3 maxima (e.g. Nationality max 21, Father's occupation max 46) equal the *number of levels*, while the UCI file uses the official codes (up to 109 and 195) | Suggests a re-encoding between the paper and the UCI release; codes validated against the UCI table |
| D6 | Spelling `Nacionality` in the official file | Name kept unchanged for traceability |

## 6. Data-quality findings

| Finding | Evidence | Decision |
|---------|----------|----------|
| **All 180 students with every curricular-unit field = 0 are in Course 171** (Animation and Multimedia Design; 180 of 215 students, 84%); 75 of them graduated | `zero_academic_records_by_course.csv` | Interpreted as **missing academic records encoded as zero**. Rows kept; semester features to be treated as missing for these students in Phase 2 |
| Semester grade = 0 exactly when 0 units approved (both semesters) | Consistency checks | Grade 0 is a structural placeholder, not a measured grade |
| 3 rows: 2nd-semester units without evaluation > units enrolled | Consistency checks | Minor inconsistency; kept and documented. Individual row identifiers are not published. |
| Course fully determines Daytime/evening attendance (8014, 9991 are evening variants) | `course_vs_attendance.csv` | Redundant pair; resolve in Phase 2 |
| Nationality ↔ International association 0.997; 97.5% Portuguese, many singleton codes | Association matrix; level counts | Rare-level grouping in Phase 2 |
| Unemployment, inflation, GDP: 10 joint values (cohort identifiers) | `macro_profiles_full.csv` | Treat as cohort proxies; no temporal validation is possible |
| Tukey outliers: mostly structural zeros, ages 44–70 (156 rows), uncommon grades | `outlier_summary.csv` | **No rows removed**; all plausible observations |

## 7. Limitations for this project

- `Debtor` has no documented definition (amount, type, due date) or reference date.
- Single institution in one country; 17 programmes; cohorts 2008/09–2018/19.
- No calendar year column, so no temporal (train-on-past, test-on-future) validation is possible.
- No payment history, amounts or timestamps; longitudinal payment behaviour cannot be studied.
- Creator preprocessing (anomaly/outlier handling) is not fully described and cannot be undone.
