# Day 13: Local Model Explainability with SHAP

## 🎯 Objective
Move beyond global feature importance to explain individual patient predictions using **SHAP (SHapley Additive exPlanations)**, ensuring clinical transparency and model auditability.

## 🛠️ Implementation Details
- **Explainer:** `shap.TreeExplainer` applied to the trained `RandomForestClassifier`.
- **Visualization:** Generated a SHAP Waterfall plot for an individual test case (`Patient #0`) to quantify how each cell nucleus measurement shifts the prediction probability from the base value toward a malignant classification.

![Day 13 SHAP Patient Explanation](day13_shap_patient.png)
