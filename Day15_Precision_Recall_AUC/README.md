# Day 15: Precision-Recall Curve (PR-AUC) for Imbalanced Screening

## 🎯 Objective
While ROC-AUC can appear overly optimistic when healthy cases outnumber disease cases, the **Precision-Recall Curve** evaluates model performance strictly on the positive (malignant) class.

## 📊 Outcome
- Achieved **`PR-AUC = 0.988`** against a `0.37` baseline prevalence on the test split.
- Highlighted exact precision drop-off points at high sensitivity thresholds.

![Day 15 Precision-Recall Curve](day15_pr_curve.png)
