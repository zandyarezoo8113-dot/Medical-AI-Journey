import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

# 1. شبیه‌سازی یک حجم سه‌بعدی سی‌تی‌اسکن ناهمسانگرد (ضخامت برش Z = 5mm، پیکسل X,Y = 1mm)
np.random.seed(42)
z_slices, height, width = 20, 100, 100
anisotropic_vol = np.zeros((z_slices, height, width))

# قرار دادن یک توده کروی در مرکز حجم (در مختصات فیزیکی)
z, y, x = np.ogrid[:z_slices, :height, :width]
# چون فاصله Z پنج برابر بزرگ‌تر است، کره در آرایه خام فشرده (بیضی) دیده می‌شود
tumor_mask = ((z - 10) * 5.0)**2 + (y - 50)**2 + (x - 50)**2 <= 25**2
anisotropic_vol[tumor_mask] = 1.0
anisotropic_vol += np.random.normal(0, 0.08, anisotropic_vol.shape)

# 2. بازنمونه‌برداری همسانگرد (تبدیل فاصله Z از 5mm به 1mm برای رسیدن به وکسل‌های 1x1x1 mm)
zoom_factors = (5.0, 1.0, 1.0)
isotropic_vol = zoom(anisotropic_vol, zoom_factors, order=1)

# 3. رسم مقایسه نمای جانبی (Coronal View) قبل و بعد از بازنمونه‌برداری
plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.8), dpi=300)
fig.patch.set_facecolor('#0d1117')

ax1.imshow(anisotropic_vol[:, :, 50], cmap='magma', aspect='auto')
ax1.set_title(f'Raw Anisotropic Volume\nShape: {anisotropic_vol.shape} (Spacing: 5x1x1 mm)', fontsize=10, color='#f85149', pad=10)
ax1.set_ylabel('Z-Axis (Slices)', fontsize=9.5, color='#c9d1d9')
ax1.set_xlabel('Y-Axis (Pixels)', fontsize=9.5, color='#c9d1d9')

ax2.imshow(isotropic_vol[:, :, 50], cmap='magma', aspect='equal')
ax2.set_title(f'Resampled Isotropic Volume\nShape: {isotropic_vol.shape} (Spacing: 1x1x1 mm)', fontsize=10, color='#2ea043', pad=10)
ax2.set_ylabel('Z-Axis (Isotropic Voxels)', fontsize=9.5, color='#c9d1d9')
ax2.set_xlabel('Y-Axis (Pixels)', fontsize=9.5, color='#c9d1d9')

fig.suptitle('Day 35: Isotropic Voxel Resampling in 3D Medical Imaging', fontsize=12.5, fontweight='bold', color='white', y=0.98)
fig.text(0.5, 0.01, 'Arezoo Zandi | Preserving True Anatomical Geometry in 3D Scans', ha='center', fontsize=9, color='#8b949e')
plt.tight_layout(rect=[0, 0.04, 1, 0.92])
plt.savefig('day35_isotropic_resampling.png', dpi=300)
plt.show()
