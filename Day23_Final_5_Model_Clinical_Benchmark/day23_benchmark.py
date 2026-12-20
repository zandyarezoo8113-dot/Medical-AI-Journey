
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import recall_score, average_precision_score
data = load_breast_cancer()
y = 1 - data.target
X_tr, X_te, y_tr, y_te = train_test_split(data.data, y, test_size=0.2, random_state=42, stratify=y)
models = {
 'LogReg': make_pipeline(StandardScaler(), LogisticRegression(random_state=42)),
 'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
 'RF': RandomForestClassifier(100, random_state=42),
 'GB': GradientBoostingClassifier(random_state=42),
 'Tuned SVM': make_pipeline(StandardScaler(), SVC(C=10, gamma=0.01, probability=True, random_state=42))
}
recalls, prs = [], []
for name, clf in models.items():
 clf.fit(X_tr, y_tr)
 p = clf.predict_proba(X_te)[:, 1]
 th = 0.35 if 'SVM' in name else 0.50
 recalls.append(recall_score(y_te, (p >= th).astype(int))*100)
 prs.append(average_precision_score(y_te, p)*100)
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
x = np.arange(len(models))
ax.bar(x-0.18, recalls, 0.35, label='Recall (%)', color='#2ea043')
ax.bar(x+0.18, prs, 0.35, label='PR-AUC (%)', color='#58a6ff')
ax.set_xticks(x); ax.set_xticklabels(models.keys()); ax.set_ylim(80, 102)
ax.set_title('Day 23: Final 5-Model Benchmark'); ax.legend()
plt.tight_layout();
plt.savefig('day23_benchmark.png', dpi=300)
fig.text(0.5, 0.01, 'Arezoo Zandi | Packaging ML Pipelines for Production Deployment', ha='center', fontsize=9, fontweight='bold', color='blue')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.show()
