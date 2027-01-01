# Day 35: Isotropic Voxel Resampling in 3D Medical Scans

## 🎯 Objective
Correct anisotropic voxel spacing (e.g., thick 5mm slices vs. 1mm in-plane resolution) by resampling 3D medical volumes to uniform `1.0 x 1.0 x 1.0 mm` physical dimensions.

## 🛠️ Technical Implementation
- Simulated an anisotropic 3D volume containing a spherical lesion compressed along the Z-axis.
- Applied `scipy.ndimage.zoom` with linear interpolation (`order=1`) to restore true anatomical proportions.

![Day 35 Isotropic Resampling](day35_isotropic_resampling.png)
