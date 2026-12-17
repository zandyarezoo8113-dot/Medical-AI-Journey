# Day 20: Radiomics & Medical Image Texture Extraction (GLCM)

## 🎯 Objective
Bridge the gap between tabular clinical datasets (Days 1–19) and medical imaging by extracting quantitative texture biomarkers using **Gray-Level Co-occurrence Matrices (GLCM)**.

## 🛠️ Technical Implementation
- Used skimage.feature.graycomatrix and graycoprops to compute Contrast, Homogeneity, and Energy across simulated uniform vs. heterogeneous tissue patches.
- Demonstrated how pixel spatial relationships are transformed into tabular features for diagnostic classifiers.

![Day 20 GLCM Texture Features](day20_texture_features.png)
