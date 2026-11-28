# Day 08: Support Vector Machines (SVM) & Clinical Model Benchmarking

## Overview
In medical AI research, relying on a single classifier without comparative evaluation can lead to suboptimal diagnostic decisions. On **Day 8** of my 120-day Medical AI & Computer Vision research journey, I implemented a **Support Vector Machine (SVM)** classifier and benchmarked it against **Logistic Regression** and **K-Nearest Neighbors (KNN)** on a real-world clinical dataset.

## Dataset
* **Source:** Wisconsin Breast Cancer Diagnostic Dataset (`scikit-learn`)
* **Samples:** 569 clinical records (Malignant vs. Benign tumors)
* **Features:** 30 real-valued diagnostic features computed from digitized images of fine needle aspirate (FNA) of breast masses.

## Methodology & Pipeline
1. **Train-Test Split:** 80% training set, 20% testing set (`random_state=42`).
2. **Feature Scaling:** Applied `StandardScaler` (fitted strictly on training data to prevent data leakage), which is critical for distance-based and margin-based algorithms like KNN and SVM.
3. **Model Benchmarking:** Trained and evaluated three distinct classifiers under identical experimental conditions:
   * **Logistic Regression** (`max_iter=1000`)
   * **K-Nearest Neighbors (KNN)** (`n_neighbors=5`)
   * **Support Vector Machine (SVM)** (`kernel='rbf'`, maximizing the decision boundary margin in high-dimensional space)
4. **Clinical Evaluation Metrics:** Evaluated models using **Accuracy**, **Recall (Sensitivity)**, and **F1-Score** to balance false positives and false negatives in medical screening.

## Key Takeaways
* **Maximum Margin Classification:** SVM effectively separates high-dimensional clinical data by finding the optimal hyperplane that maximizes the margin between healthy and high-risk classes.
* **Metric Alignment:** In clinical diagnostics, **F1-Score** and **Recall** provide a much more reliable assessment than Accuracy alone.

## Tech Stack
* Python 3
* `scikit-learn` (`SVC`, `LogisticRegression`, `KNeighborsClassifier`, `StandardScaler`)
* `pandas` & `NumPy`
