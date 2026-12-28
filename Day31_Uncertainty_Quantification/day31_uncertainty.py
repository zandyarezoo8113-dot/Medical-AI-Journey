
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# ==========================================
# DAY 31 | PREDICTIVE UNCERTAINTY QUANTIFICATION
# ==========================================

# 1. Load Breast Cancer Dataset

data = load_breast_cancer()

X = data.data

# Convert malignant class to positive class (1)
y = 1 - data.target


# 2. Split Dataset

X_tr, X_te, y_tr, y_te = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. Train Random Forest Ensemble

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_tr, y_tr)


# 4. Extract Predictions from Individual Trees

tree_predictions = []

for tree in rf.estimators_:

    # Find the probability column for malignant class (1)
    malignant_index = np.flatnonzero(
        np.asarray(tree.classes_) == 1
    )

    if malignant_index.size == 0:

        # If a tree has no malignant examples,
        # its estimated malignant probability is zero.
        probabilities = np.zeros(len(X_te))

    else:

        probabilities = tree.predict_proba(
            X_te
        )[:, malignant_index[0]]

    tree_predictions.append(probabilities)


# Convert predictions to a 2D array
tree_probs = np.stack(
    tree_predictions,
    axis=0
)


# 5. Calculate Mean Probability and Uncertainty

mean_p = tree_probs.mean(axis=0)

std_p = tree_probs.std(axis=0)


# 6. Define Illustrative Uncertainty Threshold

uncertainty_threshold = 0.25

high_uncertainty = (
    std_p > uncertainty_threshold
)

low_uncertainty = (
    std_p <= uncertainty_threshold
)


# 7. Print Evaluation Results

print("======================================")
print("DAY 31 | UNCERTAINTY QUANTIFICATION")
print("======================================")

print(f"Total Test Samples       : {len(X_te)}")

print(f"Number of Trees          : {len(rf.estimators_)}")

print(f"Mean Uncertainty         : {std_p.mean():.4f}")

print(f"Maximum Uncertainty      : {std_p.max():.4f}")

print("--------------------------------------")

print(
    f"Low Uncertainty Samples  : "
    f"{low_uncertainty.sum()}"
)

print(
    f"High Uncertainty Samples : "
    f"{high_uncertainty.sum()}"
)

print("--------------------------------------")

print(
    f"Illustrative Threshold  : "
    f"{uncertainty_threshold:.2f}"
)

print("======================================")


# ==========================================
# 8. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, ax = plt.subplots(
    figsize=(10, 6),
    dpi=300
)

fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')


# Main Title
fig.suptitle(
    'Day 31: Predictive Uncertainty Quantification',
    fontsize=16,
    fontweight='bold',
    color='#f0f6fc',
    y=0.96
)

fig.text(
    0.5,
    0.90,
    'Measuring Disagreement Across Random Forest Trees',
    ha='center',
    fontsize=10,
    color='#8b949e'
)


# 9. Scatter Plot

scatter = ax.scatter(
    mean_p,
    std_p,
    c=std_p,
    cmap='coolwarm',
    s=55,
    alpha=0.85,
    edgecolors='#0d1117',
    linewidths=0.5
)


# Highlight High-Uncertainty Samples

ax.scatter(
    mean_p[high_uncertainty],
    std_p[high_uncertainty],
    facecolors='none',
    edgecolors='#f85149',
    s=105,
    linewidths=1.2,
    label='High-Uncertainty Samples'
)


# 10. Illustrative Human Review Threshold

ax.axhline(
    uncertainty_threshold,
    color='#f85149',
    linestyle='--',
    linewidth=2,
    label='Illustrative Review Threshold (0.25)'
)


# 11. Add Uncertainty Summary

summary_text = (
    f'Test Samples: {len(X_te)}\n'
    f'High Uncertainty: {high_uncertainty.sum()}\n'
    f'Mean Std Dev: {std_p.mean():.3f}'
)

ax.text(
    0.025,
    0.96,
    summary_text,
    transform=ax.transAxes,
    fontsize=10,
    color='#f0f6fc',
    va='top',
    bbox=dict(
        boxstyle='round,pad=0.5',
        facecolor='#161b22',
        edgecolor='#30363d',
        alpha=0.95
    )
)


# 12. Axis Labels

ax.set_xlabel(
    'Mean Predicted Malignancy Probability',
    fontsize=11,
    color='#c9d1d9',
    labelpad=12
)

ax.set_ylabel(
    'Ensemble Uncertainty (Standard Deviation)',
    fontsize=11,
    color='#c9d1d9',
    labelpad=12
)


ax.set_xlim(-0.03, 1.03)

ax.set_ylim(
    0,
    max(0.35, std_p.max() * 1.15)
)


# Grid
ax.grid(
    True,
    color='#30363d',
    alpha=0.35,
    linestyle='--'
)


# Tick Styling
ax.tick_params(
    colors='#8b949e',
    labelsize=9
)

for spine in ax.spines.values():

    spine.set_color('#30363d')


# Colorbar
cbar = fig.colorbar(
    scatter,
    ax=ax,
    pad=0.025
)

cbar.set_label(
    'Prediction Standard Deviation',
    color='#c9d1d9',
    fontsize=9
)

cbar.ax.tick_params(
    colors='#8b949e',
    labelsize=8
)


# Legend
ax.legend(
    loc='upper right',
    bbox_to_anchor=(0.98, 0.80),
    frameon=True,
    facecolor='#161b22',
    edgecolor='#30363d',
    fontsize=9,
    labelcolor='#f0f6fc'
)


# ==========================================
# 13. PERSONAL SIGNATURE
# ==========================================

fig.text(
    0.5,
    0.035,
    'Arezoo Zandi | Medical AI & Computer Vision',
    ha='center',
    fontsize=10,
    fontweight='bold',
    color='#58a6ff'
)


# ==========================================
# 14. SAVE HIGH-QUALITY OUTPUT
# ==========================================

plt.tight_layout(
    rect=[0.04, 0.08, 0.96, 0.84]
)

plt.savefig(
    'day31_uncertainty.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight',
    pad_inches=0.25
)

plt.show()
