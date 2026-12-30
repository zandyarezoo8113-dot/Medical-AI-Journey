
import matplotlib.pyplot as plt

# ==========================================
# DAY 33 | CLINICAL AI DECISION SUPPORT CARD
# ==========================================

# 1. Synthetic Example Data

patient_id = "SYN-104"
risk_score = 84.2
risk_threshold = 35.0
uncertainty = 0.06

risk_drivers = [
    "Worst concave points",
    "Worst area"
]

texture_status = "Illustrative check"
review_action = "Specialist review"

# Illustrative thresholds only
uncertainty_threshold = 0.25

if uncertainty > uncertainty_threshold:
    confidence_status = "HIGH UNCERTAINTY"
    status_color = "#f85149"
else:
    confidence_status = "LOW DISAGREEMENT"
    status_color = "#3fb950"


# ==========================================
# 2. PROFESSIONAL DARK THEME
# ==========================================

plt.style.use("dark_background")

fig, ax = plt.subplots(
    figsize=(12, 8),
    dpi=300
)

fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


# ==========================================
# 3. MAIN TITLE
# ==========================================

fig.text(
    0.5, 0.95,
    "Day 33: Clinical AI Decision Support",
    ha="center",
    fontsize=19,
    fontweight="bold",
    color="#f0f6fc"
)

fig.text(
    0.5, 0.90,
    "Human-Centered Medical AI | Synthetic Demo",
    ha="center",
    fontsize=11,
    color="#8b949e"
)


# ==========================================
# 4. CARD BACKGROUND
# ==========================================

card = dict(
    boxstyle="round,pad=0.8",
    facecolor="#161b22",
    edgecolor="#30363d",
    linewidth=1.5
)

ax.text(
    0.06, 0.90,
    f"CLINICAL AI SUMMARY  |  {patient_id}",
    fontsize=15,
    fontweight="bold",
    color="#58a6ff",
    va="center"
)


# ==========================================
# 5. RISK SCORE
# ==========================================

ax.text(
    0.06, 0.79,
    "01  |  PREDICTED RISK",
    fontsize=11,
    fontweight="bold",
    color="#8b949e"
)

ax.text(
    0.06, 0.70,
    f"{risk_score:.1f}%",
    fontsize=32,
    fontweight="bold",
    color="#f85149"
)

ax.text(
    0.42, 0.72,
    f"Illustrative threshold: {risk_threshold:.1f}%",
    fontsize=11,
    color="#c9d1d9"
)

# Risk Progress Bar
ax.barh(
    0.65, 0.86,
    height=0.025,
    left=0.06,
    color="#30363d"
)

ax.barh(
    0.65, 0.86 * risk_score / 100,
    height=0.025,
    left=0.06,
    color="#f85149"
)


# ==========================================
# 6. UNCERTAINTY STATUS
# ==========================================

ax.text(
    0.06, 0.55,
    "02  |  ENSEMBLE UNCERTAINTY",
    fontsize=11,
    fontweight="bold",
    color="#8b949e"
)

ax.text(
    0.06, 0.48,
    f"Std: {uncertainty:.2f}  |  {confidence_status}",
    fontsize=13,
    fontweight="bold",
    color=status_color
)


# ==========================================
# 7. EXPLAINABLE AI
# ==========================================

ax.text(
    0.06, 0.38,
    "03  |  SHAP FEATURE DRIVERS",
    fontsize=11,
    fontweight="bold",
    color="#8b949e"
)

ax.text(
    0.06, 0.30,
    "  |  ".join(risk_drivers),
    fontsize=12,
    color="#58a6ff"
)


# ==========================================
# 8. RADIOMICS CHECK
# ==========================================

ax.text(
    0.06, 0.21,
    "04  |  RADIOMICS CHECK",
    fontsize=11,
    fontweight="bold",
    color="#8b949e"
)

ax.text(
    0.06, 0.15,
    texture_status,
    fontsize=12,
    color="#c9d1d9"
)


# ==========================================
# 9. HUMAN REVIEW
# ==========================================

ax.text(
    0.06, 0.05,
    f"Next step: {review_action}",
    fontsize=13,
    fontweight="bold",
    color="#d29922",
    bbox=card
)


# ==========================================
# 10. PERSONAL SIGNATURE
# ==========================================

fig.text(
    0.5, 0.045,
    "Arezoo Zandi | Medical AI & Computer Vision",
    ha="center",
    fontsize=11,
    fontweight="bold",
    color="#58a6ff"
)

fig.text(
    0.5, 0.015,
    "Educational synthetic example - Not for clinical use",
    ha="center",
    fontsize=8,
    color="#8b949e"
)


# ==========================================
# 11. SAVE HIGH-QUALITY OUTPUT
# ==========================================

plt.subplots_adjust(
    left=0.07,
    right=0.93,
    top=0.85,
    bottom=0.13
)

plt.savefig(
    "day33_clinical_card.png",
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches="tight",
    pad_inches=0.25
)

plt.show()

