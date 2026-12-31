import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

raw_scan = np.random.normal(
    loc=1064,
    scale=25,
    size=(128, 128)
)

# Simulated liver tissue
raw_scan[20:108, 20:108] = np.random.normal(
    loc=1100,
    scale=15,
    size=(88, 88)
)

# Simulated low-density lesion
raw_scan[45:75, 50:80] = np.random.normal(
    loc=1045,
    scale=12,
    size=(30, 30)
)

# 2. Apply DICOM rescaling formula
rescale_slope = 1.0
rescale_intercept = -1024.0

hu_scan = (
    raw_scan * rescale_slope
    + rescale_intercept
)

# 3. Soft-tissue windowing
window_level = 50
window_width = 250

window_min = window_level - window_width / 2
window_max = window_level + window_width / 2

windowed_hu = np.clip(
    hu_scan,
    window_min,
    window_max
)

# 4. Dark engineering-style visualization
plt.style.use("dark_background")

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(10, 4.8),
    dpi=300
)

fig.patch.set_facecolor("#0d1117")

# Left panel: raw stored values
im1 = ax1.imshow(
    raw_scan,
    cmap="gray"
)

ax1.set_title(
    "Raw Stored Pixel Values\n"
    "(Vendor-Specific Range: ~1000–1150)",
    fontsize=10.5,
    color="#f85149",
    pad=10
)

ax1.axis("off")

plt.colorbar(
    im1,
    ax=ax1,
    fraction=0.046,
    pad=0.04
)

# Right panel: standardized HU
im2 = ax2.imshow(
    windowed_hu,
    cmap="gray",
    vmin=window_min,
    vmax=window_max
)

ax2.set_title(
    "Standardized Hounsfield Units (HU)\n"
    "(Soft-Tissue Window: [-75, +175] HU)",
    fontsize=10.5,
    color="#2ea043",
    pad=10
)

ax2.axis("off")

plt.colorbar(
    im2,
    ax=ax2,
    fraction=0.046,
    pad=0.04
)

# Main title
fig.suptitle(
    "Day 34: DICOM Pixel Rescaling to Hounsfield Units (HU)",
    fontsize=12.5,
    fontweight="bold",
    color="white",
    y=0.98
)

# Footer
fig.text(
    0.5,
    0.01,
    "Arezoo Zandi | Standardizing CT Scanner Intensities in Medical AI",
    ha="center",
    fontsize=11,
    color="blue"
)

plt.tight_layout(
    rect=[0, 0.04, 1, 0.92]
)

# Save output
plt.savefig(
    "day34_hu_rescaling.png",
    dpi=300
)

plt.show()

# 5. Numerical results
print("=" * 50)
print("DAY 34 - DICOM PIXEL RESCALING")
print("=" * 50)

print("Image shape:", raw_scan.shape)

print("Rescale Slope:", rescale_slope)
print("Rescale Intercept:", rescale_intercept)

print("Minimum HU:", round(float(hu_scan.min()), 2))
print("Maximum HU:", round(float(hu_scan.max()), 2))
print("Mean HU:", round(float(hu_scan.mean()), 2))

print("Window Level:", window_level)
print("Window Width:", window_width)

print("\nOutput saved: day34_hu_rescaling.png")
print("Day 34 completed successfully!")
