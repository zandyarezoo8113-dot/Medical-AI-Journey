import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter
from skimage.restoration import denoise_tv_chambolle


# ==========================================
# DAY 25 | EDGE-PRESERVING MEDICAL IMAGE DENOISING
# ==========================================


# 1. Create a Synthetic Medical Image

np.random.seed(42)

size = 512

x = np.linspace(-1, 1, size)
y = np.linspace(-1, 1, size)

X, Y = np.meshgrid(x, y)

clean = np.full((size, size), 0.04)


# 2. Simulate Anatomical Structures

def ellipse(cx, cy, rx, ry):

    return (
        ((X - cx) / rx)**2 +
        ((Y - cy) / ry)**2
    ) <= 1


# Body outline
body = ellipse(0, 0, 0.82, 0.94)

clean[body] = 0.28


# Inner soft tissue
inner_body = ellipse(0, 0, 0.73, 0.85)

clean[inner_body] = 0.38


# Left lung
left_lung = (
    ellipse(-0.34, 0.18, 0.22, 0.43) |
    ellipse(-0.38, -0.30, 0.17, 0.24)
)

clean[left_lung & body] = 0.12


# Right lung
right_lung = (
    ellipse(0.34, 0.18, 0.22, 0.43) |
    ellipse(0.38, -0.30, 0.17, 0.24)
)

clean[right_lung & body] = 0.12


# Heart
heart = ellipse(0.02, -0.20, 0.23, 0.27)

clean[heart] = 0.58


# Mediastinum
mediastinum = ellipse(0, 0.35, 0.17, 0.30)

clean[mediastinum] = 0.46


# Vertebra
vertebra = ellipse(0, -0.68, 0.13, 0.12)

clean[vertebra] = 0.85


# Vertebral bone boundary
outer_bone = ellipse(0, -0.68, 0.16, 0.15)

clean[outer_bone & ~vertebra] = 0.95


# Small focal structure (synthetic)
focal_region = ellipse(-0.34, 0.10, 0.055, 0.065)

clean[focal_region] = 0.62


# Ribs
for side in [-1, 1]:

    for cy in [-0.42, -0.15, 0.13, 0.41, 0.66]:

        rib = ellipse(side * 0.64, cy, 0.045, 0.075)

        clean[rib] = 0.78


# 3. Add Gaussian Noise

noise = np.random.normal(
    0,
    0.15,
    (size, size)
)

noisy = np.clip(clean + noise, 0, 1)


# 4. Apply Gaussian Filtering

gauss = gaussian_filter(
    noisy,
    sigma=1.5
)


# 5. Apply Total Variation Denoising

tv = denoise_tv_chambolle(
    noisy,
    weight=0.15
)


# ==========================================
# 6. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, axes = plt.subplots(
    1,
    3,
    figsize=(12, 4.8),
    dpi=300
)


fig.suptitle(
    'Day 25: Edge-Preserving Medical Image Denoising',
    fontsize=15,
    fontweight='bold',
    y=0.96
)


# Noisy Input
axes[0].imshow(
    noisy,
    cmap='gray',
    vmin=0,
    vmax=1
)

axes[0].set_title(
    'Noisy Medical Image',
    fontsize=11
)


# Gaussian Filtering
axes[1].imshow(
    gauss,
    cmap='gray',
    vmin=0,
    vmax=1
)

axes[1].set_title(
    'Gaussian Filter (Blurred Edges)',
    fontsize=11
)


# Total Variation Denoising
axes[2].imshow(
    tv,
    cmap='gray',
    vmin=0,
    vmax=1
)

axes[2].set_title(
    'Total Variation (Edge Preservation)',
    fontsize=11
)


# Final Styling
for ax in axes:

    ax.axis('off')

    ax.set_facecolor('#0d1117')


fig.patch.set_facecolor('#0d1117')


# Signature
fig.text(
    0.5,
    0.015,
    'Arezoo Zandi | Medical AI & Image Processing',
    ha='center',
    fontsize=9,
    fontweight='bold',
    color='#58a6ff'
)


plt.tight_layout(
    rect=[0, 0.06, 1, 0.90]
)


# 7. Save High-Quality Output

plt.savefig(
    'day25_denoising.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight'
)


plt.show()
