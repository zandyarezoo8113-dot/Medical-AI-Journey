import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score

# 1. آماده‌سازی داده‌ها (1 = بدخیم/بیمار، 0 = خوش‌خیم/سالم)
data = load_breast_cancer()
y_malignant = 1 - data.target
X_train, X_test, y_train, y_test = train_test_split(
    data.data, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

# 2. آموزش مدل و استخراج احتمالات
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_probs = model.predict_proba(X_test)[:, 1]

# 3. محاسبه منحنی Precision-Recall و امتیاز PR-AUC
precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
pr_auc = average_precision_score(y_test, y_probs)
baseline = y_test.mean()  # خط پایه (نسبت بیماران واقعی در داده تست)

# 4. رسم نمودار مهندسی و تیره
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.plot(recall, precision, color='#2ea043', lw=2.5, label=f'Random Forest (PR-AUC = {pr_auc:.3f})')
ax.axhline(baseline, color='#f85149', lw=1.2, linestyle='--', label=f'No-Skill Baseline ({baseline:.2f})')

ax.set_title('Day 15: Precision-Recall Curve for Imbalanced Clinical Screening', fontsize=12, fontweight='bold', color='white', pad=15)
ax.set_xlabel('Recall (Sensitivity - Catching Malignant Cases)', fontsize=10.5, color='#c9d1d9')
ax.set_ylabel('Precision (Positive Predictive Value)', fontsize=10.5, color='#c9d1d9')
ax.set_xlim([0.0, 1.02])
ax.set_ylim([0.3, 1.05])
ax.legend(loc='lower left', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.2)

fig.text(0.5, 0.01, 'Arezoo Zandi | Evaluating Minority Class Performance in Medical AI', ha='center', fontsize=9, color='#8b949e')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day15_pr_curve.png', dpi=300)
plt.show()

