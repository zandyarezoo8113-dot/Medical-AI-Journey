import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

# 1. آماده‌سازی داده‌ها (1 = بدخیم/بیمار، 0 = خوش‌خیم/سالم)
data = load_breast_cancer()
y_malignant = 1 - data.target
X_train, X_test, y_train, y_test = train_test_split(
    data.data, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. مدل خام (بدون کالیبراسیون دقیق احتمالات)
uncalibrated_svm = SVC(C=10, gamma=0.01, kernel='rbf', probability=True, random_state=42)
uncalibrated_svm.fit(X_train_scaled, y_train)
probs_uncal = uncalibrated_svm.predict_proba(X_test_scaled)[:, 1]

# 3. مدل کالیبره‌شده با روش Isotonic / Sigmoid
calibrated_svm = CalibratedClassifierCV(
    estimator=SVC(C=10, gamma=0.01, kernel='rbf', random_state=42),
    method='sigmoid',
    cv=5
)
calibrated_svm.fit(X_train_scaled, y_train)
probs_cal = calibrated_svm.predict_proba(X_test_scaled)[:, 1]

# 4. محاسبه خطای Brier Score (هرچه کمتر، احتمالات قابل اعتمادتر)
brier_uncal = brier_score_loss(y_test, probs_uncal)
brier_cal = brier_score_loss(y_test, probs_cal)

# 5. رسم نمودار Reliability Curve
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.plot([0, 1], [0, 1], linestyle='--', color='#8b949e', lw=1.5, label='Perfectly Calibrated')

fop_uncal, mpv_uncal = calibration_curve(y_test, probs_uncal, n_bins=8)
fop_cal, mpv_cal = calibration_curve(y_test, probs_cal, n_bins=8)

ax.plot(mpv_uncal, fop_uncal, marker='o', lw=2, color='#f85149', label=f'Uncalibrated SVM (Brier: {brier_uncal:.4f})')
ax.plot(mpv_cal, fop_cal, marker='s', lw=2.5, color='#2ea043', label=f'Calibrated SVM (Brier: {brier_cal:.4f})')

ax.set_title('Day 17: Probability Calibration & Reliability Curve', fontsize=12.5, fontweight='bold', color='white', pad=15)
ax.set_xlabel('Mean Predicted Probability (Model Confidence)', fontsize=10.5, color='#c9d1d9')
ax.set_ylabel('Fraction of Positives (Actual Clinical Risk)', fontsize=10.5, color='#c9d1d9')
ax.legend(loc='upper left', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=9.5)
ax.grid(True, linestyle='--', alpha=0.2)

fig.text(0.5, 0.01, 'Arezoo Zandi | Ensuring Trustworthy Risk Scores in Medical AI', ha='center', fontsize=12, fontweight='bold', color='blue')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day17_calibration_curve.png', dpi=300)
plt.show()
