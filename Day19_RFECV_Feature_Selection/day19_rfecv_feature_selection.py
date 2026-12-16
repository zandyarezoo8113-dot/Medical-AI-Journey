%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFECV

# 1. بارگذاری و مقیاس‌سازی داده‌ها (1 = بدخیم/بیمار، 0 = خوش‌خیم/سالم)
data = load_breast_cancer()
y_malignant = 1 - data.target
X_scaled = StandardScaler().fit_transform(data.data)

# 2. اجرای سریع RFECV (زیر 2 ثانیه)
clf = LogisticRegression(max_iter=1000, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rfecv = RFECV(
    estimator=clf,
    step=1,
    cv=cv,
    scoring='recall',
    min_features_to_select=3
)
rfecv.fit(X_scaled, y_malignant)

optimal_features = rfecv.n_features_
if hasattr(rfecv, 'cv_results_'):
    mean_scores = rfecv.cv_results_['mean_test_score'] * 100
else:
    mean_scores = rfecv.grid_scores_ * 100

n_features_range = range(3, len(mean_scores) + 3)

# 3. رسم نمودار
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.plot(n_features_range, mean_scores, color='#2ea043', lw=2.5, marker='o', markersize=4, label='5-Fold CV Recall')
ax.axvline(optimal_features, color='#58a6ff', linestyle='--', lw=1.8, label=f'Optimal Features: {optimal_features} / 30')

ax.set_title('Day 19: Recursive Feature Elimination with Cross-Validation (RFECV)', fontsize=11.5, fontweight='bold', color='white', pad=15)
ax.set_xlabel('Number of Clinical Features Selected', fontsize=10.5, color='#c9d1d9')
ax.set_ylabel('Cross-Validated Recall (%)', fontsize=10.5, color='#c9d1d9')
ax.legend(loc='lower right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.2)

fig.text(0.5, 0.01, 'Arezoo Zandi | Reducing Clinical Measurement Cost via Feature Selection', ha='center', fontsize=9, fontweight='bold', color='blue')
plt.savefig('day19_rfecv_feature_selection.png', dpi=300)
plt.show()
