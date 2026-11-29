# Day 09: K-Fold Cross-Validation & Leakage-Free Pipelines

## Overview
On **Day 9** of my 120-day Medical AI & Computer Vision research journey, I addressed one of the biggest pitfalls in clinical machine learning: **evaluation variance from a single train-test split**. I implemented a leakage-free **Stratified K-Fold Cross-Validation** pipeline using `scikit-learn` to measure both the diagnostic accuracy and stability of our classifiers.

## Key Engineering Highlights
* **Preventing Data Leakage with `Pipeline`:** Combined `StandardScaler` and classifiers (`LogisticRegression`, `KNN`, `SVC`) inside a `scikit-learn` `Pipeline`. This guarantees that normalization statistics (mean and variance) are calculated strictly on the training folds during each split.
* **Stratified K-Fold (`k=5`):** Preserved the exact percentage of malignant and benign cases in every fold to ensure balanced clinical evaluation.
* **Stability Assessment:** Evaluated models using **Mean Accuracy ± Standard Deviation** and **Mean F1-Score** across all 5 folds rather than relying on a single potentially "lucky" split.

## Code Snippet
```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

pipeline = make_pipeline(StandardScaler(), SVC(kernel='rbf', random_state=42))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(pipeline, X, y, cv=skf, scoring='f1')
print(f"Mean F1-Score: {scores.mean():.4f} (+/- {scores.std():.4f})")
```

## Tech Stack
* Python 3
* `scikit-learn` (`Pipeline`, `StratifiedKFold`, `cross_val_score`, `SVC`)
* `NumPy` & `pandas`
