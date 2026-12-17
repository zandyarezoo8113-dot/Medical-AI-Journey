import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops

# 1. شبیه‌سازی دو برش بافت تصویر پزشکی (بافت سالم یکنواخت در برابر بافت ناهمگن تومور)
np.random.seed(42)
healthy_patch = np.random.randint(90, 115, size=(64, 64), dtype=np.uint8)
tumor_patch = np.random.randint(40, 220, size=(64, 64), dtype=np.uint8)

# 2. محاسبه ماتریس هم‌وقوعی سطوح خاکستری (GLCM) و استخراج ویژگی‌های بافت
def extract_glcm_features(patch):
    glcm = graycomatrix(patch, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    return contrast, homogeneity, energy

c_h, h_h, e_h = extract_glcm_features(healthy_patch)
c_t, h_t, e_t = extract_glcm_features(tumor_patch)

# 3. رسم نمودار مقایسه‌ای تیره و مهندسی
plt.style.use('dark_background')
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), dpi=300)
fig.patch.set_facecolor('#0d1117')

axes[0].imshow(healthy_patch, cmap='gray', vmin=0, vmax=255)
axes[0].set_title(f'Healthy Tissue Patch\nHomogeneity: {h_h:.3f} | Contrast: {c_h:.1f}', fontsize=10, color='#58a6ff', pad=10)
axes[0].axis('off')

axes[1].imshow(tumor_patch, cmap='gray', vmin=0, vmax=255)
axes[1].set_title(f'Heterogeneous Lesion Patch\nHomogeneity: {h_t:.3f} | Contrast: {c_t:.1f}', fontsize=10, color='#f85149', pad=10)
axes[1].axis('off')

metrics = ['Homogeneity', 'Energy (x10)']
vals_h = [h_h, e_h * 10]
vals_t = [h_t, e_t * 10]
x = np.arange(len(metrics))
w = 0.35

axes[2].bar(x - w/2, vals_h, w, label='Healthy Tissue', color='#58a6ff')
axes[2].bar(x + w/2, vals_t, w, label='Lesion Patch', color='#f85149')
axes[2].set_xticks(x)
axes[2].set_xticklabels(metrics, fontsize=10, fontweight='bold')
axes[2].set_title('Extracted GLCM Biomarkers', fontsize=10.5, fontweight='bold', color='#2ea043', pad=10)
axes[2].legend(frameon=False, fontsize=9)
axes[2].set_facecolor('#161b22')
axes[2].grid(axis='y', linestyle='--', alpha=0.2)

fig.suptitle('Day 20: Bridging Tabular ML & Medical Imaging via GLCM Texture Analysis', fontsize=12.5, fontweight='bold', color='white', y=0.98)
fig.text(0.5, 0.01, 'Arezoo Zandi | Radiomics & Computer Vision Foundations in Medical AI', ha='center',fontsize=9, fontweight='bold', color='blue')
plt.tight_layout(rect=[0, 0.04, 1, 0.92])
plt.savefig('day20_texture_features.png', dpi=300)
plt.show()
