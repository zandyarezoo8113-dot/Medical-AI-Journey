
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from skimage.morphology import binary_opening, binary_closing, disk


# ==========================================
# DAY 28 | MORPHOLOGICAL POST-PROCESSING
# ==========================================

# 1. Create a Synthetic Segmentation Mask

np.random.seed(42)

raw_mask = np.zeros((100, 100), dtype=bool)

# Main segmented region
raw_mask[30:70, 30:70] = True

# Add a small internal hole
raw_mask[45:50, 45:50] = False

# Add isolated false-positive noise
raw_mask[10:13, 15:18] = True


# 2. Apply Binary Opening

# Removes small isolated components
# and smooths small boundary irregularities.

opened = binary_opening(
    raw_mask,
    footprint=disk(3)
)


# 3. Apply Binary Closing

# Fills small internal holes
# and closes narrow gaps.

cleaned = binary_closing(
    opened,
    footprint=disk(4)
)


# 4. Calculate Basic Statistics

raw_pixels = np.count_nonzero(raw_mask)
opened_pixels = np.count_nonzero(opened)
cleaned_pixels = np.count_nonzero(cleaned)

remaining_noise = np.count_nonzero(
    cleaned[10:13, 15:18]
)

filled_hole_pixels = np.count_nonzero(
    cleaned[45:50, 45:50]
)

print("======================================")
print("DAY 28 | MORPHOLOGICAL POST-PROCESSING")
print("======================================")

print(f"Raw Mask Pixels       : {raw_pixels}")
print(f"After Opening         : {opened_pixels}")
print(f"After Closing         : {cleaned_pixels}")

print("--------------------------------------")

print(f"Remaining Noise Pixels: {remaining_noise}")
print(f"Filled Hole Pixels    : {filled_hole_pixels}")

print("======================================")


# ==========================================
# 5. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14, 5.5),
    dpi=300
)

fig.patch.set_facecolor('#0d1117')


# Custom color maps
raw_cmap = ListedColormap([
    '#161b22',
    '#f85149'
])

opening_cmap = ListedColormap([
    '#161b22',
    '#58a6ff'
])

closing_cmap = ListedColormap([
    '#161b22',
    '#2ea043'
])


# Main Title
fig.suptitle(
    'Day 28: Morphological Post-Processing of Segmentation Masks',
    fontsize=15,
    fontweight='bold',
    color='#f0f6fc',
    y=0.96
)

fig.text(
    0.5,
    0.89,
    'Removing Isolated Noise and Filling Small Internal Holes',
    ha='center',
    fontsize=10,
    color='#8b949e'
)


# Panel 1: Raw Mask
axes[0].imshow(
    raw_mask,
    cmap=raw_cmap,
    interpolation='nearest',
    vmin=0,
    vmax=1
)

axes[0].set_title(
    'Raw Prediction\n(Holes + Noise)',
    fontsize=11,
    fontweight='bold',
    color='#f85149',
    pad=12
)


# Panel 2: After Opening
axes[1].imshow(
    opened,
    cmap=opening_cmap,
    interpolation='nearest',
    vmin=0,
    vmax=1
)

axes[1].set_title(
    'After Binary Opening\n(Removing Small Objects)',
    fontsize=11,
    fontweight='bold',
    color='#58a6ff',
    pad=12
)


# Panel 3: After Closing
axes[2].imshow(
    cleaned,
    cmap=closing_cmap,
    interpolation='nearest',
    vmin=0,
    vmax=1
)

axes[2].set_title(
    'After Binary Closing\n(Filling Small Holes)',
    fontsize=11,
    fontweight='bold',
    color='#3fb950',
    pad=12
)


# Final Styling
for ax in axes:

    ax.axis('off')

    ax.set_facecolor('#0d1117')

    for spine in ax.spines.values():
        spine.set_visible(False)


# ==========================================
# 6. RESULT SUMMARY
# ==========================================

fig.text(
    0.5,
    0.19,
    'Morphological Operations: Opening → Closing',
    ha='center',
    fontsize=13,
    fontweight='bold',
    color='#f0f6fc'
)

fig.text(
    0.5,
    0.135,
    f'Pixels: {raw_pixels} → {opened_pixels} → {cleaned_pixels}',
    ha='center',
    fontsize=11,
    color='#58a6ff'
)


# ==========================================
# 7. PERSONAL SIGNATURE
# ==========================================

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
# 8. SAVE HIGH-QUALITY OUTPUT
# ==========================================

plt.tight_layout(
    rect=[0.03, 0.25, 0.97, 0.82]
)

plt.savefig(
    'day28_morphology.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight',
    pad_inches=0.25
)

plt.show()
