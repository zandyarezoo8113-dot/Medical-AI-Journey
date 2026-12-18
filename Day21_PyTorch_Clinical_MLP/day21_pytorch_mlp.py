import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import recall_score

# 1. آماده‌سازی داده‌ها (1 = بدخیم/بیمار، 0 = خوش‌خیم/سالم)
data = load_breast_cancer()
y_malignant = 1 - data.target
X_train, X_test, y_train, y_test = train_test_split(
    data.data, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. ساخت شبکه عصبی پرسپترون چندلایه (معماری 32 -> 16)
mlp = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation='relu',
    alpha=0.01,          # تنظیم‌کننده وزن‌ها (جلوگیری از Overfitting)
    learning_rate_init=0.005,
    max_iter=150,
    random_state=42
)
mlp.fit(X_train_scaled, y_train)

# 3. محاسبه Recall نهایی
y_probs = mlp.predict_proba(X_test_scaled)[:, 1]
preds = (y_probs >= 0.35).astype(int)
final_recall = recall_score(y_test, preds) * 100

# 4. رسم منحنی یادگیری (Loss Curve)
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.plot(mlp.loss_curve_, color='#2ea043', lw=2.5, label='Training Loss (Cross-Entropy)')

ax.set_title(f'Day 21: Neural Network (MLP) Learning Curve (Test Recall: {final_recall:.1f}%)', fontsize=11.5, fontweight='bold', color='white', pad=15)
ax.set_xlabel('Training Iterations (Epochs)', fontsize=10.5, color='#c9d1d9')
ax.set_ylabel('Log-Loss', fontsize=10.5, color='#c9d1d9')
ax.legend(loc='upper right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.2)

fig.text(0.5, 0.01, 'Arezoo Zandi | Deep Learning Foundations in Medical AI', ha='center',fontsize=9, fontweight='bold', color='blue')
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig('day21_pytorch_mlp.png', dpi=300)
plt.show()
