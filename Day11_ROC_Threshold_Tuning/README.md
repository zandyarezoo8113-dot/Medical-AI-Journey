# Day 11: ROC Curve Analysis & Decision Threshold Tuning

## 🎯 Objective
Following Day 10—where `GridSearchCV` optimized the SVM model for `Recall`—this step explores how adjusting the classification probability threshold impacts the trade-off between **Sensitivity (Recall)** and **False Positive Rate** without retraining the model.

## 🛠️ Technical Implementation
- **Model:** Tuned RBF Support Vector Classifier (`C=10`, `gamma=0.01`) with `probability=True` enabled for Platt scaling.
- **Evaluation:** Computed Receiver Operating Characteristic (ROC) curve and Area Under the Curve (`AUC`).
- **Threshold Comparison:** Evaluated default cutoff (`0.50`) against a lower clinical screening cutoff (`0.35`).

## 📊 Key Results
- **ROC-AUC Score:** `0.994` on the held-out test set.
- **Clinical Takeaway:** Lowering the decision threshold increases sensitivity for malignant cases while providing clear control over false alarms.

![Day 11 ROC Curve](day11_roc_curve.png)
