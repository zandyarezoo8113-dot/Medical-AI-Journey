import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


# ==========================================
# DAY 32 | CLINICAL DATA DRIFT MONITORING
# ==========================================

# 1. Load Dataset

data = load_breast_cancer()

# Feature: Mean Radius
feature = data.data[:, 0]


# 2. Split Reference and Incoming Data

reference, incoming = train_test_split(
    feature,
    test_size=0.30,
    random_state=42
)


# 3. Simulate Data Drift

# Simulate a change in measurement conditions

drifted = incoming * 1.18 + 1.2


# 4. Kolmogorov-Smirnov Test

ks_stat, p_value = ks_2samp(
    reference,
    drifted,
    alternative='two-sided'
)


# 5. Statistical Alert

alpha = 0.05

drift_detected = p_value < alpha

if drift_detected:
    status = "DRIFT DETECTED"
    status_color = "#f85149"
else:
    status = "NO SIGNIFICANT DRIFT"
    status_color = "#3fb950"


# 6. Print Statistical Results

print("======================================")
print("DAY 32 | DATA DRIFT MONITORING")
print("======================================")

print(f"Reference Samples : {len(reference)}")
print(f"Incoming Samples  : {len(drifted)}")

print("--------------------------------------")

print(f"Reference Mean    : {reference.mean():.3f}")
print(f"Drifted Mean      : {drifted.mean():.3f}")

print("--------------------------------------")

print(f"KS Statistic      : {ks_stat:.4f}")
print(f"P-value           : {p_value:.4e}")
print(f"Significance      : {alpha}")

print("--------------------------------------")

print(f"Monitoring Status : {status}")

print("======================================")


# ==========================================
# 7. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, ax = plt.subplots(
    figsize=(10, 6),
    dpi=300
)

fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')


# Shared Histogram Bins

bins = np.linspace(
    min(reference.min(), drifted.min()),
    max(reference.max(), drifted.max()),
    30
)


# 8. Reference Distribution

ax.hist(
    reference,
    bins=bins,
    density=True,
    alpha=0.60,
    color='#58a6ff',
    edgecolor='#58a6ff',
    label='Reference Distribution'
)


# 9. Drifted Distribution

ax.hist(
    drifted,
    bins=bins,
    density=True,
    alpha=0.55,
    color='#f85149',
    edgecolor='#f85149',
    label='Simulated Drift'
)


# 10. Mean Reference Line

ax.axvline(
    reference.mean(),
    color='#58a6ff',
    linestyle='--',
    linewidth=2,
    label='Reference Mean'
)


# 11. Mean Drifted Line

ax.axvline(
    drifted.mean(),
    color='#f85149',
    linestyle='--',
    linewidth=2,
    label='Drifted Mean'
)


# 12. Main Title

fig.suptitle(
    'Day 32: Clinical Data Drift Monitoring',
    fontsize=17,
    fontweight='bold',
    color='#f0f6fc',
    y=0.96
)

fig.text(
    0.5,
    0.90,
    'Two-Sample Kolmogorov-Smirnov Test',
    ha='center',
    fontsize=11,
    color='#8b949e'
)


# 13. Statistical Summary

summary = (
    f'KS Statistic: {ks_stat:.3f}\n'
    f'P-value: {p_value:.2e}\n'
    f'Alpha: {alpha}\n'
    f'Status: {status}'
)

ax.text(
    0.97,
    0.95,
    summary,
    transform=ax.transAxes,
    ha='right',
    va='top',
    fontsize=10,
    color=status_color,
    bbox=dict(
        boxstyle='round,pad=0.6',
        facecolor='#161b22',
        edgecolor=status_color,
        alpha=0.95
    )
)


# 14. Axis Labels

ax.set_xlabel(
    'Mean Radius Feature',
    fontsize=12,
    color='#c9d1d9',
    labelpad=10
)

ax.set_ylabel(
    'Probability Density',
    fontsize=12,
    color='#c9d1d9',
    labelpad=10
)


# 15. Grid and Styling

ax.grid(
    True,
    alpha=0.15,
    linestyle='--'
)

ax.set_axisbelow(True)

ax.tick_params(
    colors='#8b949e',
    labelsize=10
)

for spine in ax.spines.values():
    spine.set_color('#30363d')


# 16. Legend

ax.legend(
    loc='upper left',
    fontsize=9,
    frameon=True,
    facecolor='#161b22',
    edgecolor='#30363d',
    labelcolor='#f0f6fc'
)


# 17. Personal Signature

fig.text(
    0.5,
    0.035,
    'Arezoo Zandi | Medical AI & Computer Vision',
    ha='center',
    fontsize=10,
    fontweight='bold',
    color='#58a6ff'
)


# 18. Save High-Quality Output

plt.tight_layout(
    rect=[0.02, 0.08, 0.98, 0.84]
)

plt.savefig(
    'day32_data_drift.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight',
    pad_inches=0.25
)

plt.show()
