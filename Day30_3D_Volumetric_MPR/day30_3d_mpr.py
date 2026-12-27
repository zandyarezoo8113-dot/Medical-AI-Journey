
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D


# ==========================================
# DAY 30 | 3D VOLUMETRIC MULTI-PLANAR RECONSTRUCTION
# ==========================================


# 1. Create a Synthetic 3D Volume

np.random.seed(42)

volume_size = 64

# Volume dimensions: (Z, Y, X)
vol = np.zeros(
    (volume_size, volume_size, volume_size),
    dtype=np.float32
)

z, y, x = np.ogrid[
    :volume_size,
    :volume_size,
    :volume_size
]


# 2. Simulate a Main 3D Anatomical Structure

organ_mask = (
    (z - 32)**2 +
    (y - 32)**2 +
    (x - 32)**2
) <= 22**2

vol[organ_mask] = 0.5


# 3. Simulate a 3D Lesion

lesion_mask = (
    (z - 36)**2 +
    (y - 28)**2 +
    (x - 35)**2
) <= 7**2

vol[lesion_mask] = 1.0


# 4. Define Slice Coordinates

z_idx = 36
y_idx = 28
x_idx = 35


# 5. Extract Three Orthogonal Views

# Axial: fixed Z
axial_view = vol[z_idx, :, :]

# Coronal: fixed Y
coronal_view = vol[:, y_idx, :]

# Sagittal: fixed X
sagittal_view = vol[:, :, x_idx]


# Extract lesion boundaries for each view
axial_lesion = lesion_mask[z_idx, :, :]
coronal_lesion = lesion_mask[:, y_idx, :]
sagittal_lesion = lesion_mask[:, :, x_idx]


# 6. Print Volume Information

print("======================================")
print("DAY 30 | 3D VOLUMETRIC MPR")
print("======================================")

print(f"Volume Shape : {vol.shape}")
print(f"Voxel Count  : {vol.size:,}")

print("--------------------------------------")

print(f"Axial Slice   : Z = {z_idx}")
print(f"Coronal Slice : Y = {y_idx}")
print(f"Sagittal Slice: X = {x_idx}")

print("--------------------------------------")

print(f"Organ Voxels  : {organ_mask.sum():,}")
print(f"Lesion Voxels : {lesion_mask.sum():,}")

print("======================================")


# ==========================================
# 7. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14, 6),
    dpi=300
)

fig.patch.set_facecolor('#0d1117')


# Main Title
fig.suptitle(
    'Day 30: 3D Volumetric Multi-Planar Reconstruction',
    fontsize=16,
    fontweight='bold',
    color='#f0f6fc',
    y=0.96
)

fig.text(
    0.5,
    0.90,
    'Simultaneous Visualization of Three Orthogonal Anatomical Planes',
    ha='center',
    fontsize=10,
    color='#8b949e'
)


# ==========================================
# 8. AXIAL VIEW
# ==========================================

axes[0].imshow(
    axial_view,
    cmap='bone',
    vmin=0,
    vmax=1,
    origin='lower',
    interpolation='nearest'
)

axes[0].contour(
    axial_lesion.astype(float),
    levels=[0.5],
    colors=['#f85149'],
    linewidths=2,
    origin='lower'
)

axes[0].set_title(
    f'Axial View (Z = {z_idx})',
    fontsize=12,
    fontweight='bold',
    color='#58a6ff',
    pad=12
)

axes[0].set_xlabel('X Voxel Index', color='#c9d1d9')
axes[0].set_ylabel('Y Voxel Index', color='#c9d1d9')


# ==========================================
# 9. CORONAL VIEW
# ==========================================

axes[1].imshow(
    coronal_view,
    cmap='bone',
    vmin=0,
    vmax=1,
    origin='lower',
    interpolation='nearest'
)

axes[1].contour(
    coronal_lesion.astype(float),
    levels=[0.5],
    colors=['#f85149'],
    linewidths=2,
    origin='lower'
)

axes[1].set_title(
    f'Coronal View (Y = {y_idx})',
    fontsize=12,
    fontweight='bold',
    color='#58a6ff',
    pad=12
)

axes[1].set_xlabel('X Voxel Index', color='#c9d1d9')
axes[1].set_ylabel('Z Voxel Index', color='#c9d1d9')


# ==========================================
# 10. SAGITTAL VIEW
# ==========================================

axes[2].imshow(
    sagittal_view,
    cmap='bone',
    vmin=0,
    vmax=1,
    origin='lower',
    interpolation='nearest'
)

axes[2].contour(
    sagittal_lesion.astype(float),
    levels=[0.5],
    colors=['#f85149'],
    linewidths=2,
    origin='lower'
)

axes[2].set_title(
    f'Sagittal View (X = {x_idx})',
    fontsize=12,
    fontweight='bold',
    color='#58a6ff',
    pad=12
)

axes[2].set_xlabel('Y Voxel Index', color='#c9d1d9')
axes[2].set_ylabel('Z Voxel Index', color='#c9d1d9')


# ==========================================
# 11. FINAL STYLING
# ==========================================

for ax in axes:

    ax.set_facecolor('#0d1117')

    ax.set_aspect('equal')

    ax.tick_params(
        colors='#8b949e',
        labelsize=8
    )

    for spine in ax.spines.values():
        spine.set_color('#30363d')


# Shared Legend
legend_items = [

    Line2D(
        [0],
        [0],
        color='#f85149',
        linewidth=2,
        label='Synthetic Lesion Boundary'
    )

]
fig.legend(
    handles=legend_items,
    loc='lower center',
    bbox_to_anchor=(0.5, 0.15), 
    frameon=False,
    fontsize=10,
    labelcolor='#c9d1d9'
)



# Volume Information
fig.text(
    0.5,
    0.12,
    'Volume: 64 × 64 × 64 Voxels | Three Orthogonal Views',
    ha='center',
    fontsize=10,
    color='#f0f6fc'
)


# ==========================================
# 12. PERSONAL SIGNATURE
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
# 13. SAVE HIGH-QUALITY OUTPUT
# ==========================================

plt.subplots_adjust(
    top=0.80,
    bottom=0.29,
    left=0.05,
    right=0.95,
    wspace=0.25
)

plt.savefig(
    'day30_3d_mpr.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight',
    pad_inches=0.25
)

plt.show()
