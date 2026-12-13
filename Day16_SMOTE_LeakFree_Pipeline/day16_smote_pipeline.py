import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# 1. آماده‌سازی داده‌ها (1 = بدخیم/بیمار، 0 = خوش‌خیم/سالم)
data = load_breast_cancer()
y_malignant = 1 - data.target
X_train, X_test, y_train, y_test = train_test_split(
    data.data, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

# 2. مدل بدون SMOTE (آموزش روی داده نامتوازن)
pipe_base = ImbPipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=42))
])
pipe_base.fit(X_train, y_train)
pred_base = pipe_base.predict(X_test)

# 3. مدل با SMOTE داخل Pipeline (جلوگیری کامل از Data Leakage)
pipe_smote = ImbPipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('clf', LogisticRegression(random_state=42))
])
pipe_smote.fit(X_train, y_train)
pred_smote = pipe_smote.predict(X_test)

# 4. رسم نمودار مقایسه‌ای
metrics = ['Recall (Sensitivity)', 'F1-Score']
base_scores = [recall_score(y_test, pred_base)*100, f1_score(y_test, pred_base)*100]
smote_scores = [recall_score(y_test, pred_smote)*100, f1_score(y_test, pred_smote)*100]

plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

x = np.arange(len(metrics))
w = 0.32
b1 = ax.bar(x - w/2, base_scores, w, label='Imbalanced Baseline', color='#6e7681')
b2 = ax.bar(x + w/2, smote_scores, w, label='Leak-Free SMOTE Pipeline', color='#2ea043')

ax.set_ylim(80, 102)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
ax.set_ylabel('Score (%)', fontsize=10.5, color='#c9d1d9')
ax.set_title('Day 16: Leak-Free SMOTE inside imblearn Pipeline', fontsize=12.5, fontweight='bold', color='white', pad=15)
ax.legend(frameon=False, fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.2)

for bar in b1 + b2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f'{h:.1f}%', ha='center', fontsize=10, fontweight='bold')

fig.text(0.5, 0.01, 'Arezoo Zandi | Handling Class Imbalance Properly in Medical AI', ha='center', fontsize=9, color='#8b949e')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day16_smote_pipeline.png', dpi=300)
plt.show()
