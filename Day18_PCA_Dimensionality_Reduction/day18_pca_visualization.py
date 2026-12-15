import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. بارگذاری داده‌ها (1 = بدخیم/بیمار، 0 = خوش‌خیم/سالم)
data = load_breast_cancer()
y_malignant = 1 - data.target
X = data.data

# 2. مقیاس‌سازی داده‌ها (برای PCA الزامی است)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. کاهش ابعاد از 30 ویژگی به 2 مؤلفه اصلی
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
var_ratio = pca.explained_variance_ratio_ * 100

# 4. رسم نمودار پراکندگی
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8.5, 5.8), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.scatter(
    X_pca[y_malignant == 0, 0], X_pca[y_malignant == 0, 1],
    c='#58a6ff', alpha=0.75, edgecolors='none', s=45, label='Benign (Healthy)'
)
ax.scatter(
    X_pca[y_malignant == 1, 0], X_pca[y_malignant == 1, 1],
    c='#f85149', alpha=0.85, edgecolors='none', s=45, label='Malignant (Cancer)'
)

ax.set_title(
    f'Day 18: PCA Dimensionality Reduction (30 Features -> 2D | {sum(var_ratio):.1f}% Variance)',
    fontsize=11.5, fontweight='bold', color='white', pad=15
)
ax.set_xlabel(f'Principal Component 1 ({var_ratio[0]:.1f}% Explained Variance)', fontsize=10.5, color='#c9d1d9')
ax.set_ylabel(f'Principal Component 2 ({var_ratio[1]:.1f}% Explained Variance)', fontsize=10.5, color='#c9d1d9')
ax.legend(loc='upper right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.2)

fig.text(0.5, 0.01, 'Arezoo Zandi | Visualizing High-Dimensional Clinical Data with PCA', ha='center', fontsize=12, fontweight='bold', color='blue')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day18_pca_visualization.png', dpi=300)
plt.show()
