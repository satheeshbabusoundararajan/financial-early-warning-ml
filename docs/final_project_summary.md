# FEWS project summary

**Financial Early Warning in Higher Education: a leakage-aware and responsible data mining study**

Originally developed as an individual graduate research project at Purdue University. This
repository contains a curated portfolio implementation. Course materials, assessment documents
and submitted academic reports are not included. Purdue University is named only to identify
academic origin. This is a personal professional portfolio, not an official university release
or institutional endorsement.

Every number below comes from saved aggregate outputs of executed code.

## Summary

Using the public UCI dataset (4,424 records, 503 with recorded debtor status, 11.37%), the study
tested whether non-financial student records can rank recorded debtor status for hypothetical
supportive outreach. Three feature configurations isolate tuition-status inflation and information
timing. Development used 5-fold cross-validation with preprocessing fitted inside folds. A
held-out set of 885 records was evaluated once under a frozen protocol.

The primary leakage-reduced Logistic Regression reached held-out Average Precision 0.280
(95% CI 0.211–0.375; prevalence baseline 0.114) and ROC-AUC 0.751. At 20% capacity it identified
49 of 101 recorded debtors (precision 0.277, recall 0.485, lift 2.43), versus about 20.2 expected
under random selection. An enrollment-time model identified 45. Resampling did not improve AP.
Simple models matched ensembles. Fairness summaries showed selection-rate gaps by age and gender
larger than base-rate gaps. Removing explicit sensitive attributes left 166 of 177 selections
unchanged.

This is a retrospective ranking study, not a deployed system.

## Headline held-out results

| Model | AP [95% CI] | ROC-AUC | Top-20% debtors | Precision | Recall | Lift |
|---|---|---|---|---|---|---|
| B Logistic Regression | 0.280 [0.211, 0.375] | 0.751 | 49 | 0.277 | 0.485 | 2.43 |
| C Logistic Regression | 0.252 [0.188, 0.344] | 0.696 | 45 | 0.254 | 0.446 | 2.23 |
| A Logistic Regression (diagnostic) | 0.458 | 0.849 | 71 | 0.401 | 0.703 | 3.51 |
| Random expectation | 0.114 | 0.500 | 20.2 | 0.114 | 0.200 | 1.00 |

Paired B − C: AP +0.028 [−0.017, 0.075]; ROC-AUC +0.056 [0.014, 0.097].

## Limitations

- Single institution and a random split; label timing undocumented.
- Scores are uncalibrated; about three in four flagged records were not recorded debtors.
- No external, temporal or prospective validation, and no evidence that outreach changes outcomes.
- Small subgroups: international n = 23; special needs n = 8. Detailed held-out metrics for those
  groups are not published. Fairness intervals for larger groups are approximate.
- Not deployment-ready. Any later use would need human review and supportive action only.

## Where to look

| Item | Location |
|---|---|
| Methodology | `docs/methodology.md` |
| Dataset notes | `docs/dataset_documentation.md` |
| Evaluation protocol | `docs/final_evaluation_protocol.md` |
| Held-out aggregates | `outputs/final_evaluation/` |
| Fairness aggregates | `outputs/metrics/phase8/` |
| Reproducibility | `docs/reproducibility.md` |
| AI usage | `docs/ai_usage_log.md` |
