import matplotlib.pyplot as plt
import numpy as np

# نام مدل‌ها و امتیازهای فرضی (این اعداد را با خروجی واقعی کد خودت جایگزین کن)
model_names = ['Logistic Regression', 'KNN (k=5)', 'SVM (RBF Kernel)']
accuracy = [0.973, 0.947, 0.982]
recall = [0.986, 0.958, 1.000]
f1 = [0.979, 0.958, 0.986]

x = np.arange(len(model_names))
width = 0.25

fig, ax = plt.subplots(figsize=(9, 5))
rects1 = ax.bar(x - width, accuracy, width, label='Accuracy', color='#2b5c8f')
rects2 = ax.bar(x, recall, width, label='Recall (Sensitivity)', color='#e06c75')
rects3 = ax.bar(x + width, f1, width, label='F1-Score', color='#61afef')

ax.set_ylabel('Score (0 to 1)', fontsize=11, fontweight='bold')
ax.set_title('Clinical Model Benchmarking: Wisconsin Breast Cancer Dataset', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=10, fontweight='bold')
ax.set_ylim(0.90, 1.02)
ax.legend(loc='lower right')
ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('day08_benchmarking.png', dpi=300)
plt.show()
