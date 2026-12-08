markdown
# Day 12: Model Interpretability with Random Forest & Feature Importance

## 🎯 Objective
While the tuned RBF-SVM from Days 10–11 achieved strong predictive metrics, clinical AI requires explainability. Today, I trained a RandomForestClassifier on the Breast Cancer dataset to compare performance and extract the most influential diagnostic features.

## 🛠️ Key Observations
- Preprocessing Difference: Tree-based models split features based on thresholds, eliminating the need for StandardScaler required by SVM.
- Top Predictive Features: worst area, worst concave points, and mean radius accounted for the highest Gini importance, aligning with clinical pathology markers.

![Day 12 Feature Importance](day12_feature_importance.png)
Use code with caution.
