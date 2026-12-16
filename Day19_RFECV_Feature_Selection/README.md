# Day 19: Clinical Feature Selection with RFECV

## 🎯 Objective
Identify the minimal subset of original clinical features required to achieve maximum **Recall** using **Recursive Feature Elimination with Cross-Validation (`RFECV`)**, preserving clinical interpretability while reducing measurement overhead.

## 🛠️ Technical Implementation
- Configured `RFECV` with `RandomForestClassifier` and 5-fold `StratifiedKFold` cross-validation scored on `recall`.
- Plotted cross-validated sensitivity across feature counts (`3` to `30`) to pinpoint the optimal feature subset.

![Day 19 RFECV Feature Selection](day19_rfecv_feature_selection.png)
