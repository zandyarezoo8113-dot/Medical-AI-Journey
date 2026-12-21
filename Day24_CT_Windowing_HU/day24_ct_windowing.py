
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# DAY 24 | CT HOUNSFIELD UNIT WINDOWING
# ==========================================

# 1. Create a Synthetic CT-like Image

np.random.seed(42)

size = 512

x = np.linspace(-1, 1, size)
y = np.linspace(-1, 1, size)

X, Y = np.meshgrid(x, y)

hu = np.full((size, size), -1000.0)


def ellipse(cx, cy, rx, ry):
    return ((X - cx) / rx)**2 + ((Y - cy) / ry)**2 <= 1


# 2. Simulate Body Structures

body = ellipse(0, 0, 0.82, 0.94)
inner_body = ellipse(0, 0, 0.73, 0.85)

hu[body] = -100
hu[inner_body] = 40


# Lungs
left_lung = (
    ellipse(-0.34, 0.18, 0.22, 0.43) |
    ellipse(-0.38, -0.30, 0.17, 0.24)
)

right_lung = (
    ellipse(0.34, 0.18, 0.22, 0.43) |
    ellipse(0.38, -0.30, 0.17, 0.24)
)

hu[left_lung & body] = -850
hu[right_lung & body] = -850


# Heart and Mediastinum
heart = ellipse(0.02, -0.20, 0.23, 0.27)
mediastinum = ellipse(0, 0.35, 0.17, 0.30)

hu[heart] = 55
hu[mediastinum] = 45


# Blood Vessels
hu[ellipse(0.13, 0.34, 0.065, 0.075)] = 180
hu[ellipse(-0.12, 0.35, 0.045, 0.06)] = 150


# Vertebra
vertebra = ellipse(0, -0.68, 0.13, 0.12)
outer_bone = ellipse(0, -0.68, 0.16, 0.15)

hu[vertebra] = 450
hu[outer_bone & ~vertebra] = 1000


# Ribs
for side in [-1, 1]:
    for cy in [-0.42, -0.15, 0.13, 0.41, 0.66]:

        rib = ellipse(side * 0.64, cy, 0.045, 0.075)

        hu[rib] = 650


# Sternum
hu[ellipse(0, 0.78, 0.045, 0.07)] = 700


# 3. Add Image Noise
noise = np.random.normal(0, 12, (size, size))

hu = np.where(body, hu + noise, -1000)


# 4. HU Windowing Function

def apply_window(image, level, width):

    low = level - width / 2
    high = level + width / 2

    windowed = np.clip(image, low, high)

    return (windowed - low) / (high - low)


# 5. Apply Different Windows

lung_window = apply_window(hu, -600, 1500)

soft_tissue_window = apply_window(hu, 50, 350)

bone_window = apply_window(hu, 400, 1800)


# ==========================================
# 6. PROFESSIONAL DARK VISUALIZATION
# ==========================================

plt.style.use('dark_background')

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 8),
    dpi=300
)

fig.suptitle(
    'Day 24: CT Scan Windowing (Hounsfield Units)',
    fontsize=15,
    fontweight='bold',
    y=0.97
)


# Raw HU Image
im = axes[0, 0].imshow(
    hu,
    cmap='gray',
    vmin=-1000,
    vmax=1000,
    origin='lower'
)

axes[0, 0].set_title(
    'Raw CT-like Image (HU)',
    fontsize=11
)

cbar = plt.colorbar(
    im,
    ax=axes[0, 0],
    fraction=0.046,
    pad=0.04
)

cbar.set_label('Hounsfield Units (HU)')


# Lung Window
axes[0, 1].imshow(
    lung_window,
    cmap='gray',
    origin='lower'
)

axes[0, 1].set_title(
    'Lung Window (WL: -600, WW: 1500)',
    fontsize=11
)


# Soft Tissue Window
axes[1, 0].imshow(
    soft_tissue_window,
    cmap='gray',
    origin='lower'
)

axes[1, 0].set_title(
    'Soft Tissue (WL: 50, WW: 350)',
    fontsize=11
)


# Bone Window
axes[1, 1].imshow(
    bone_window,
    cmap='gray',
    origin='lower'
)

axes[1, 1].set_title(
    'Bone Window (WL: 400, WW: 1800)',
    fontsize=11
)


# Final Styling
for ax in axes.flat:

    ax.axis('off')

    ax.set_facecolor('#0d1117')


fig.patch.set_facecolor('#0d1117')
fig.text(0.5, 0.01, 'Arezoo Zandi | Packaging ML Pipelines for Production Deployment', ha='center', fontsize=9, fontweight='bold', color='blue')


plt.tight_layout(rect=[0, 0, 1, 0.94])

# Save High-Quality Output
plt.savefig(
    'day24_ct_windowing.png',
    dpi=300,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight'
)

plt.show()
