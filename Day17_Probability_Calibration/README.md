# Day 17: Probability Calibration & Reliability Curves

## 🎯 Clinical Motivation
In clinical risk assessment, predicted probabilities must reflect true event frequencies. High-AUC classifiers like SVMs often produce poorly calibrated probability estimates.

## 🛠️ Technical Implementation
- Applied **`CalibratedClassifierCV`** (5-fold Sigmoid calibration) to align predicted malignancy probabilities with empirical risk.
- Evaluated calibration quality using **Reliability Curves** (`calibration_curve`) and **Brier Score Loss** (`brier_score_loss`).

![Day 17 Calibration Curve](day17_calibration_curve.png)
