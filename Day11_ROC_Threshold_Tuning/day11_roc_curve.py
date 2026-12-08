import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, auc

# 1. آماده‌سازی داده‌های واقعی سرطان سینه
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. آموزش مدل بهینه‌شده روز دهم با قابلیت محاسبه احتمال (probability=True)
model = SVC(C=10, gamma=0.01, kernel='rbf', probability=True, random_state=42)
model.fit(X_train_scaled, y_train)

# 3. محاسبه احتمالات و رسم منحنی ROC
y_probs = model.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

# 4. طراحی تصویر تمیز و مهندسی برای لینکدین
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.plot(fpr, tpr, color='#2ea043', lw=2.5, label=f'Tuned SVM (AUC = {roc_auc:.3f})')
ax.plot([0, 1], [0, 1], color='#8b949e', lw=1.2, linestyle='--', label='Random Classifier')

# نمایش نقطه آستانه پیش‌فرض (0.5) در مقابل آستانه سخت‌گیرانه‌تر (0.35)
idx_default = (abs(thresholds - 0.50)).argmin()
idx_tuned = (abs(thresholds - 0.35)).argmin()

ax.scatter(fpr[idx_default], tpr[idx_default], color='#f85149', s=80, zorder=5, label='Default Threshold (0.50)')
ax.scatter(fpr[idx_tuned], tpr[idx_tuned], color='#58a6ff', s=80, zorder=5, label='Adjusted Threshold (0.35)')

ax.set_title('Day 11: ROC Curve & Decision Threshold Tuning', fontsize=13, fontweight='bold', color='white', pad=15)
ax.set_xlabel('False Positive Rate (False Alarms)', fontsize=11, color='#c9d1d9')
ax.set_ylabel('True Positive Rate (Recall / Sensitivity)', fontsize=11, color='#c9d1d9')
ax.legend(loc='lower right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.2)

fig.text(0.5, 0.01, 'Arezoo Zandi | Raw Scikit-Learn Output (Breast Cancer Dataset)', ha='center', fontsize=9, color='#8b949e')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day11_roc_curve.png', dpi=300)
plt.show()
