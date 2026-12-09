import shap
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. بارگذاری داده‌ها و آموزش مدل
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 2. محاسبه مقادیر SHAP برای بیمار شماره 0 در مجموعه تست
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# 3. رسم نمودار Waterfall برای توضیح تصمیم مدل درباره این بیمار
plt.figure(figsize=(9, 5.5), dpi=300)
shap.plots.waterfall(
    shap.Explanation(
        values=shap_values.values[0, :, 0],  # کلاس 0: بدخیم (Malignant)
        base_values=shap_values.base_values[0, 0],
        data=X_test[0],
        feature_names=data.feature_names
    ),
    max_display=8,
    show=False
)

plt.title('Day 13: SHAP Patient-Level Explanation (Why Malignant?)', fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('day13_shap_patient.png', dpi=300, bbox_inches='tight')
plt.show()
