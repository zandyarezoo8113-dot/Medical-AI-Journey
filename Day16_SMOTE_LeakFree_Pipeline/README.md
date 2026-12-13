# Day 16: Leak-Free Oversampling with SMOTE & imblearn Pipeline

## 🎯 Objective
Address class imbalance in medical screening data using **SMOTE (Synthetic Minority Over-sampling Technique)** while strictly preventing data leakage into the validation/test sets.

## 🛠️ Technical Implementation
- Encapsulated `StandardScaler`, `SMOTE`, and `LogisticRegression` inside `imblearn.pipeline.Pipeline`.
- Ensured synthetic minority samples are generated solely from the training fold, keeping the test split strictly representative of real clinical prevalence.

![Day 16 SMOTE Pipeline](day16_smote_pipeline.png)
