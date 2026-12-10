import matplotlib.pyplot as plt
import numpy as np
from xgboost import XGBClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score, confusion_matrix

# 1. آماده‌سازی داده‌ها (تغییر برچسب: 1 = بدخیم/بیمار، 0 = خوش‌خیم/سالم)
data = load_breast_cancer()
y_malignant = 1 - data.target  # در دیتاست پیش‌فرض 0 بدخیم است؛ اینجا 1 را بیمار می‌گیریم
X_train, X_test, y_train, y_test = train_test_split(
    data.data, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

# 2. آموزش مدل استاندارد XGBoost (وزن برابر برای همه خطاها)
xgb_std = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42, eval_metric='logloss')
xgb_std.fit(X_train, y_train)
pred_std = xgb_std.predict(X_test)

# 3. آموزش مدل حساس به هزینه (افزایش وزن کلاس بدخیم برای جلوگیری از جا ماندن بیمار)
xgb_cost = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, scale_pos_weight=4, random_state=42, eval_metric='logloss')
xgb_cost.fit(X_train, y_train)
pred_cost = xgb_cost.predict(X_test)

# 4. استخراج متریک‌ها
fn_std = confusion_matrix(y_test, pred_std)[1, 0]
fn_cost = confusion_matrix(y_test, pred_cost)[1, 0]
rec_std, rec_cost = recall_score(y_test, pred_std) * 100, recall_score(y_test, pred_cost) * 100
prec_std, prec_cost = precision_score(y_test, pred_std) * 100, precision_score(y_test, pred_cost) * 100

# 5. رسم نمودار مقایسه‌ای تیره و مهندسی
plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=300)
fig.patch.set_facecolor('#0d1117')

# نمودار اول: مقایسه Recall و Precision
metrics = ['Recall (Sensitivity)', 'Precision']
std_vals = [rec_std, prec_std]
cost_vals = [rec_cost, prec_cost]
x = np.arange(len(metrics))
w = 0.35

b1 = ax1.bar(x - w/2, std_vals, w, label='Standard XGBoost', color='#6e7681')
b2 = ax1.bar(x + w/2, cost_vals, w, label='Cost-Sensitive (weight=4)', color='#2ea043')
ax1.set_ylim(75, 102)
ax1.set_xticks(x)
ax1.set_xticklabels(metrics, fontsize=10, fontweight='bold')
ax1.set_ylabel('Percentage (%)', fontsize=10, color='#c9d1d9')
ax1.set_title('Sensitivity vs. Precision Trade-off', fontsize=11, fontweight='bold', color='#58a6ff', pad=12)
ax1.legend(frameon=False, fontsize=9)
ax1.grid(axis='y', linestyle='--', alpha=0.2)
ax1.set_facecolor('#161b22')

for bar in b1 + b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 0.5, f'{h:.1f}%', ha='center', fontsize=9.5, fontweight='bold')

# نمودار دوم: کاهش تعداد بیماران جا مانده (False Negatives)
models = ['Standard XGBoost', 'Cost-Sensitive XGBoost']
fn_counts = [fn_std, fn_cost]
bars_fn = ax2.bar(models, fn_counts, color=['#f85149', '#1f6feb'], width=0.45)
ax2.set_ylim(0, max(fn_counts) + 2)
ax2.set_ylabel('Missed Malignant Cases (FN)', fontsize=10, color='#c9d1d9')
ax2.set_title('Clinical Risk: Missed Patients Count', fontsize=11, fontweight='bold', color='#58a6ff', pad=12)
ax2.grid(axis='y', linestyle='--', alpha=0.2)
ax2.set_facecolor('#161b22')

for bar in bars_fn:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 0.15, f'{int(h)} cases', ha='center', fontsize=10.5, fontweight='bold')

fig.suptitle('Day 14: Cost-Sensitive Learning with XGBoost in Medical Diagnostics', fontsize=13, fontweight='bold', color='white', y=0.98)
fig.text(0.5, 0.01, 'Arezoo Zandi | Penalizing False Negatives in Breast Cancer Classification', ha='center', fontsize=9, color='#8b949e')
plt.tight_layout(rect=[0, 0.04, 1, 0.93])
plt.savefig('day14_cost_sensitive_xgboost.png', dpi=300)
plt.show()
