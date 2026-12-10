# Day 14: Cost-Sensitive Learning with XGBoost ## 
🎯 Clinical Motivation In medical diagnostics,False Negatives (missing a malignant tumor) 
carry a significantly higher clinical cost than False Positives. Standard loss functions treat both errors symmetrically.
## 🛠 Technical Approach - Label Alignment: Inverted default Scikit-Learn target labels so 1 = Malignant (positive class)
and 0 = Benign. - Cost-Sensitive Training:
Configured XGBClassifier with scale_pos_weight=4 to heavily penalize misclassifying malignant instances during gradient boosting.
## 📊 Outcome Compared to the unweighted baseline XGBoost, 
the cost-sensitive model increased Recall and reduced missed malignant cases on the held-out test set.
![Day 14 Cost-Sensitive XGBoost](day14_cost_sensitive_xgboost.png)
