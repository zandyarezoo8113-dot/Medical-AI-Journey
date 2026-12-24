
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial.distance import directed_hausdorff


# ==========================================
# DAY 27 | BOUNDARY PRECISION
# HAUSDORFF DISTANCE
# ==========================================


# 1. Create Synthetic Ground Truth Contour

theta = np.linspace(
    0,
    2 * np.pi,
    100
)

gt_pts = np.column_stack([
    50 + 20 * np.cos(theta),
    50 + 20 * np.sin(theta)
])


# 2. Create Predicted Contour

pred_pts = np.column_stack([
    50 + 20 * np.cos(theta),
    50 + 20 * np.sin(theta)
])


# Simulate a localized boundary deviation
pred_pts[15:25] += 8.0


# 3. Calculate Directed Hausdorff Distances

d_gt_to_pred = directed_hausdorff(
    gt_pts,
    pred_pts
)

d_pred_to_gt = directed_hausdorff(
    pred_pts,
    gt_pts
)


# 4. Calculate Symmetric Hausdorff Distance

if d_gt_to_pred[0] >= d_pred_to_gt[0]:

    hd = d_gt_to_pred[0]

    point_a = gt_pts[d_gt_to_pred[1]]
    point_b = pred_pts[d_gt_to_pred[2]]

    direction = "Ground Truth to Prediction"

else:

    hd = d_pred_to_gt[0]

    point_a = pred_pts[d_pred_to_gt[1]]
    point_b = gt_pts[d_pred_to_gt[2]]

    direction = "Prediction to Ground Truth"


# 5. Print Evaluation Results

print("======================================")
print("DAY 27 | HAUSDORFF DISTANCE ANALYSIS")
print("======================================")

print(
    f"GT to Prediction : "
    f"{d_gt_to_pred[0]:.2f} px"
)

print(
    f"Prediction to GT : "
    f"{d_pred_to_gt[0]:.2f} px"
)

print("--------------------------------------")

print(
    f"Symmetric Hausdorff Distance: "
    f"{hd:.2f} px"
)

print(
    f"Worst-case Direction: {direction}"
)

print("======================================")


# ==========================================
# 6. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, ax = plt.subplots(
    figsize=(9, 7),
    dpi=300
)

fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')


# Ground Truth Contour
ax.plot(
    gt_pts[:, 0],
    gt_pts[:, 1],
    color='#2ea043',
    linewidth=2.8,
    label='Ground Truth Contour'
)


# Predicted Contour
ax.plot(
    pred_pts[:, 0],
    pred_pts[:, 1],
    color='#f85149',
    linewidth=2.2,
    linestyle='--',
    label='Predicted Contour'
)


# 7. Highlight Worst-Case Boundary Distance

ax.plot(
    [point_a[0], point_b[0]],
    [point_a[1], point_b[1]],
    color='#58a6ff',
    linewidth=2.2,
    linestyle=':',
    label='Maximum Boundary Deviation'
)


# Mark the two farthest points
ax.scatter(
    [point_a[0], point_b[0]],
    [point_a[1], point_b[1]],
    color='#f0f6fc',
    edgecolors='#58a6ff',
    linewidths=1.5,
    s=65,
    zorder=5
)


# 8. Add Main Title

fig.suptitle(
    'Day 27: Boundary Precision with Hausdorff Distance',
    fontsize=15,
    fontweight='bold',
    color='#f0f6fc',
    y=0.96
)

fig.text(
    0.5,
    0.90,
    'Measuring the Worst-Case Deviation Between Two Contours',
    ha='center',
    fontsize=10,
    color='#8b949e'
)


# Display Hausdorff Score
ax.text(
    0.03,
    0.96,
    f'Symmetric HD = {hd:.2f} px',
    transform=ax.transAxes,
    fontsize=12,
    fontweight='bold',
    color='#58a6ff',
    va='top',
    bbox=dict(
        boxstyle='round,pad=0.5',
        facecolor='#161b22',
        edgecolor='#30363d',
        alpha=0.95
    )
)


# 9. Axis Styling

ax.set_xlabel(
    'X Coordinate (pixels)',
    fontsize=10,
    color='#c9d1d9'
)

ax.set_ylabel(
    'Y Coordinate (pixels)',
    fontsize=10,
    color='#c9d1d9'
)

ax.set_aspect('equal')

ax.grid(
    True,
    color='#30363d',
    alpha=0.45,
    linestyle='--'
)

ax.tick_params(
    colors='#8b949e',
    labelsize=9
)

for spine in ax.spines.values():

    spine.set_color('#30363d')


# 10. Legend

legend = ax.legend(
    loc='lower right',
    fontsize=9,
    frameon=True,
    facecolor='#161b22',
    edgecolor='#30363d'
)

for text in legend.get_texts():

    text.set_color('#f0f6fc')


# 11. Personal Signature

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
# 12. SAVE HIGH-QUALITY OUTPUT
# ==========================================

plt.tight_layout(
    rect=[0.04, 0.08, 0.96, 0.85]
)

plt.savefig(
    'day27_hausdorff.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight',
    pad_inches=0.25
)

plt.show()
