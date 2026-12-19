import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# 1. آماده‌سازی داده‌ها و آموزش پایپ‌لاین نهایی
data = load_breast_cancer()
y_malignant = 1 - data.target
X_train, X_test, y_train, y_test = train_test_split(
    data.data, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

clinical_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(C=10, gamma=0.01, kernel='rbf', probability=True, random_state=42))
])
clinical_pipeline.fit(X_train, y_train)

# 2. بسته‌بندی مدل همراه با متادیتا و آستانه ایمن بالینی (0.35) در یک فایل
artifact = {
    'pipeline': clinical_pipeline,
    'threshold': 0.35,
    'feature_names': list(data.feature_names),
    'version': 'v1.0-clinical-screening'
}
joblib.dump(artifact, 'breast_cancer_model_v1.joblib')

# 3. بارگذاری مجدد فایل و شبیه‌سازی استنتاج برای 50 بیمار جدید (سنجش سرعت پاسخ‌گویی)
loaded_artifact = joblib.load('breast_cancer_model_v1.joblib')
latencies_ms = []

for i in range(50):
    sample = X_test[i].reshape(1, -1)
    start = time.perf_counter()
    prob = loaded_artifact['pipeline'].predict_proba(sample)[0, 1]
    prediction = int(prob >= loaded_artifact['threshold'])
    end = time.perf_counter()
    latencies_ms.append((end - start) * 1000)

avg_latency = np.mean(latencies_ms)

# 4. رسم نمودار سرعت استنتاج (Inference Latency) برای کاربرد بالینی
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.plot(range(1, 51), latencies_ms, color='#58a6ff', lw=2, marker='o', markersize=4, label='Single-Patient Inference')
ax.axhline(avg_latency, color='#2ea043', linestyle='--', lw=2, label=f'Mean Latency: {avg_latency:.2f} ms')

ax.set_title('Day 22: Model Serialization (Joblib) & Clinical Inference Latency', fontsize=11.5, fontweight='bold', color='white', pad=15)
ax.set_xlabel('Simulated Patient Request (#1 to #50)', fontsize=10.5, color='#c9d1d9')
ax.set_ylabel('Inference Time (milliseconds)', fontsize=10.5, color='#c9d1d9')
ax.legend(loc='upper right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.2)

fig.text(0.5, 0.01, 'Arezoo Zandi | Packaging ML Pipelines for Production Deployment', ha='center', fontsize=9, fontweight='bold', color='blue')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day22_model_deployment_latency.png', dpi=300)
plt.show()
