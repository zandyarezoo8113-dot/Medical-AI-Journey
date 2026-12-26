
import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import rotate
from matplotlib.lines import Line2D

# ==========================================
# DAY 29 | SYNCHRONIZED IMAGE & MASK AUGMENTATION
# ==========================================

# 1. Create a Synthetic Medical Image

np.random.seed(42)

img = np.zeros((100, 100), dtype=np.float32)

# Simulated tissue region
img[25:75, 35:65] = 0.7

# 2. Create a Binary Segmentation Mask

mask = np.zeros((100, 100), dtype=np.uint8)

# Simulated lesion region
mask[35:55, 42:58] = 1

# 3. Define the Same Geometric Transformation

angle = 25

# 4. Rotate Image Using Bilinear Interpolation

img_rot = rotate(
    img,
    angle=angle,
    reshape=False,
    order=1,
    mode='constant',
    cval=0.0
)

# 5. Rotate Mask Using Nearest-Neighbor Interpolation

mask_rot = rotate(
    mask,
    angle=angle,
    reshape=False,
    order=0,
    mode='constant',
    cval=0
).astype(np.uint8)

# ==========================================
# 6. VALIDATE MASK LABELS
# ==========================================

original_labels = np.unique(mask)
rotated_labels = np.unique(mask_rot)

assert img_rot.shape == mask_rot.shape

assert np.isin(
    rotated_labels,
    [0, 1]
).all()

print("======================================")
print("DAY 29 | SYNCHRONIZED AUGMENTATION")
print("======================================")

print(f"Rotation Angle       : {angle} degrees")
print(f"Image Interpolation  : Bilinear (order=1)")
print(f"Mask Interpolation   : Nearest Neighbor (order=0)")

print("--------------------------------------")

print("Original Mask Labels :", original_labels)
print("Rotated Mask Labels  :", rotated_labels)

print(
    "Mask Labels Preserved:",
    np.isin(rotated_labels, [0, 1]).all()
)

print("======================================")

# ==========================================
# 7. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 6),
    dpi=300
)

fig.patch.set_facecolor('#0d1117')

# Main Title
fig.suptitle(
    'Day 29: Synchronized Image & Mask Augmentation',
    fontsize=16,
    fontweight='bold',
    color='#f0f6fc',
    y=0.95
)

fig.text(
    0.5,
    0.88,
    'Applying Identical Geometric Transformations to Image-Mask Pairs',
    ha='center',
    fontsize=10,
    color='#8b949e'
)

# 8. Original Image + Ground Truth Mask

axes[0].imshow(
    img,
    cmap='gray',
    vmin=0,
    vmax=0.7,
    interpolation='nearest'
)

axes[0].contour(
    mask,
    levels=[0.5],
    colors=['#2ea043'],
    linewidths=2.2
)

axes[0].set_title(
    'Original Scan + Ground Truth Mask',
    fontsize=12,
    fontweight='bold',
    color='#3fb950',
    pad=15
)

# 9. Synchronized Rotated Image + Mask

axes[1].imshow(
    img_rot,
    cmap='gray',
    vmin=0,
    vmax=0.7,
    interpolation='bilinear'
)

axes[1].contour(
    mask_rot,
    levels=[0.5],
    colors=['#58a6ff'],
    linewidths=2.2
)

axes[1].set_title(
    f'Synchronized {angle}° Rotation',
    fontsize=12,
    fontweight='bold',
    color='#58a6ff',
    pad=15
)

# ==========================================
# 10. FINAL STYLING
# ==========================================

for ax in axes:

    ax.axis('off')

    ax.set_facecolor('#0d1117')

    ax.set_aspect('equal')

# Legend
legend_items = [

    Line2D(
        [0],
        [0],
        color='#2ea043',
        linewidth=2.5,
        label='Original Mask Contour'
    ),

    Line2D(
        [0],
        [0],
        color='#58a6ff',
        linewidth=2.5,
        label='Rotated Mask Contour'
    )

]

fig.legend(
    handles=legend_items,
    loc='lower center',
    bbox_to_anchor=(0.5, 0.19),
    ncol=2,
    frameon=False,
    fontsize=9,
    labelcolor='#c9d1d9'
)

# Interpolation Information
fig.text(
    0.5,
    0.12,
    'Image: Bilinear (order=1)  |  Mask: Nearest Neighbor (order=0)',
    ha='center',
    fontsize=10,
    color='#f0f6fc'
)

# 11. PERSONAL SIGNATURE

fig.text(
    0.5,
    0.045,
    'Arezoo Zandi | Medical AI & Computer Vision',
    ha='center',
    fontsize=10,
    fontweight='bold',
    color='#58a6ff'
)

# ==========================================
# 12. SAVE HIGH-QUALITY OUTPUT
# ==========================================

plt.subplots_adjust(
    top=0.78,
    bottom=0.30,
    left=0.04,
    right=0.96,
    wspace=0.12
)

plt.savefig(
    'day29_augmentation.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight',
    pad_inches=0.25
)

plt.show()
