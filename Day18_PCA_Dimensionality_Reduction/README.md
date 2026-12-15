# Day 18: Dimensionality Reduction & Cluster Visualization with PCA

## 🎯 Objective
Project the 30-dimensional Breast Cancer feature space into 2 principal components using **PCA** to inspect class separability and variance distribution visually.

## 🛠️ Technical Implementation
- Applied `StandardScaler` prior to `PCA(n_components=2)` to prevent large-scale features (`mean area`) from dominating variance directions.
- Plotted the 2D projection comparing Benign (`0`) vs. Malignant (`1`) patient clusters.

## 📊 Outcome
- **Explained Variance:** `PC1` captured **44.3%** and `PC2` captured **19.0%** (**63.2%** total variance retained in 2D).
- Confirmed clear structural separation between benign and malignant clusters.

![Day 18 PCA Visualization](day18_pca_visualization.png)
