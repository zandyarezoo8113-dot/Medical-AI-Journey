
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Patch


# ==========================================
# DAY 26 | LESION SEGMENTATION & DICE SCORE
# ==========================================

# 1. Create Synthetic Ground Truth Mask

gt_mask = np.zeros((100, 100), dtype=bool)

gt_mask[30:70, 30:70] = True


# 2. Create Synthetic Predicted Mask

pred_mask = np.zeros((100, 100), dtype=bool)

pred_mask[33:73, 28:68] = True


# 3. Calculate Dice Similarity Coefficient

intersection = np.logical_and(
    gt_mask,
    pred_mask
).sum()

total_pixels = gt_mask.sum() + pred_mask.sum()

dice = (
    2.0 * intersection / total_pixels
    if total_pixels > 0
    else 1.0
)

print("======================================")
print("DAY 26 | DICE SIMILARITY EVALUATION")
print("======================================")

print(f"Ground Truth Pixels : {gt_mask.sum()}")
print(f"Predicted Pixels    : {pred_mask.sum()}")
print(f"Intersection Pixels : {intersection}")
print(f"Dice Score          : {dice:.4f}")

print("======================================")


# 4. Create RGB Visualization

green = np.array([46, 160, 67]) / 255
red = np.array([248, 81, 73]) / 255
yellow = np.array([255, 210, 70]) / 255

# Individual masks
gt_rgb = np.zeros((100, 100, 3))
pred_rgb = np.zeros((100, 100, 3))

gt_rgb[gt_mask] = green
pred_rgb[pred_mask] = red


# Overlap map
overlay = np.zeros((100, 100, 3))

gt_only = gt_mask & ~pred_mask
pred_only = pred_mask & ~gt_mask
overlap = gt_mask & pred_mask

overlay[gt_only] = green
overlay[pred_only] = red
overlay[overlap] = yellow


# ==========================================
# 5. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, axes = plt.subplots(
    1,
    3,
    figsize=(13, 6),
    dpi=300
)

fig.patch.set_facecolor('#0d1117')


# Main Title
fig.suptitle(
    'Day 26: Lesion Segmentation & Dice Similarity Score',
    fontsize=16,
    fontweight='bold',
    color='#f0f6fc',
    y=0.96
)

fig.text(
    0.5,
    0.90,
    'Ground Truth vs. Predicted Segmentation',
    ha='center',
    fontsize=10,
    color='#8b949e'
)


# Panel 1: Ground Truth
axes[0].imshow(
    gt_rgb,
    interpolation='nearest'
)

axes[0].set_title(
    'Ground Truth Mask',
    fontsize=12,
    fontweight='bold',
    color='#3fb950',
    pad=12
)


# Panel 2: Prediction
axes[1].imshow(
    pred_rgb,
    interpolation='nearest'
)

axes[1].set_title(
    'Predicted Mask',
    fontsize=12,
    fontweight='bold',
    color='#f85149',
    pad=12
)


# Panel 3: Overlap
axes[2].imshow(
    overlay,
    interpolation='nearest'
)

axes[2].set_title(
    'Segmentation Overlap',
    fontsize=12,
    fontweight='bold',
    color='#f0f6fc',
    pad=12
)


# Remove axes and improve panel styling
for ax in axes:

    ax.axis('off')

    ax.set_facecolor('#0d1117')

    for spine in ax.spines.values():
        spine.set_visible(False)


# ==========================================
# 6. DICE SCORE & LEGEND
# ==========================================

fig.text(
    0.5,
    0.245,
    f'Dice Similarity Coefficient = {dice:.3f}',
    ha='center',
    fontsize=16,
    fontweight='bold',
    color='#58a6ff'
)

fig.text(
    0.5,
    0.195,
    'Dice = 2 x |GT Intersection Prediction| / (|GT| + |Prediction|)',
    ha='center',
    fontsize=9,
    color='#c9d1d9'
)


legend_items = [

    Patch(
        facecolor=green,
        label='Under-segmentation (GT only)'
    ),

    Patch(
        facecolor=red,
        label='Over-segmentation (Prediction only)'
    ),

    Patch(
        facecolor=yellow,
        label='Correct Overlap'
    )

]

fig.legend(
    handles=legend_items,
    loc='lower center',
    bbox_to_anchor=(0.5, 0.105),
    ncol=3,
    frameon=False,
    fontsize=9,
    labelcolor='#c9d1d9'
)


# ==========================================
# 7. PERSONAL SIGNATURE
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
# 8. SAVE HIGH-QUALITY OUTPUT
# ==========================================

plt.subplots_adjust(
    top=0.83,
    bottom=0.32,
    left=0.04,
    right=0.96,
    wspace=0.15
)

plt.savefig(
    'day26_dice_score.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight',
    pad_inches=0.25
)

plt.show()
