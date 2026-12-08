import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

# 1. بارگذاری داده‌ها
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

# 2. آموزش مدل Random Forest (بدون نیاز به Feature Scaling)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
rf_recall = recall_score(y_test, y_pred)

# 3. استخراج ۱۰ ویژگی برتر برای تفسیرپذیری بالینی
importances = rf.feature_importances_
indices = np.argsort(importances)[-10:]

# 4. رسم نمودار تمیز و مهندسی
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

bars = ax.barh(range(len(indices)), importances[indices], color='#58a6ff', height=0.6)
ax.set_yticks(range(len(indices)))
ax.set_yticklabels([data.feature_names[i] for i in indices], fontsize=10, color='#c9d1d9')
ax.set_xlabel('Relative Feature Importance (Gini Impurity)', fontsize=11, color='#c9d1d9')
ax.set_title(f'Day 12: Top 10 Predictive Features in Random Forest (Recall: {rf_recall:.3f})', fontsize=12, fontweight='bold', color='white', pad=15)
ax.grid(axis='x', linestyle='--', alpha=0.2)

for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.003, bar.get_y() + bar.get_height()/2, f'{w:.3f}', va='center', fontsize=9.5, color='white')

fig.text(0.5, 0.01, 'Arezoo Zandi | Model Interpretability in Medical AI (Breast Cancer Dataset)', ha='center', fontsize=9, color='#8b949e')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day12_feature_importance.png', dpi=300)
plt.show()
