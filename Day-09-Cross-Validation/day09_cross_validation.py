"""
Day 09: Leakage-Free Stratified K-Fold Cross-Validation Pipeline
Author: Arezo Zandi
Dataset: Wisconsin Breast Cancer Diagnostic Dataset (569 patients, 30 features)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def main():
    # 1. Load the clinical dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    # 2. Define leakage-free pipelines (StandardScaler is fitted strictly inside each fold)
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "KNN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "SVM (RBF Kernel)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", random_state=42)
        ),
    }

    # 3. Configure 5-Fold Stratified Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=== 5-Fold Cross-Validation Clinical Benchmarking (F1-Score) ===\n")
    results = []
    model_names = []

    for name, pipeline in models.items():
        scores = cross_val_score(pipeline, X, y, cv=skf, scoring="f1")
        results.append(scores)
        model_names.append(name)
        print(f"{name:22s} | Mean F1: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # 4. Visualize model stability across folds
    plt.figure(figsize=(8, 5))
    box = plt.boxplot(results, labels=model_names, patch_artist=True)
    colors = ["#4e79a7", "#f28e2b", "#59a14f"]

    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)

    plt.title("5-Fold Cross-Validation Stability (F1-Score)", fontsize=12, fontweight="bold")
    plt.ylabel("F1-Score across 5 Folds", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("day09_cv_stability.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
