# Day 25: Edge-Preserving Medical Image Denoising

## Overview

This exercise compares two image-denoising approaches on a **synthetic medical-image-like phantom**:

- **Gaussian filtering:** reduces noise by smoothing local intensity variations, but can soften sharp boundaries.
- **Total Variation (TV) denoising:** uses edge-preserving regularization to reduce noise while often retaining stronger transitions more clearly.

The comparison is intended to illustrate the trade-off between noise suppression and boundary preservation.

## Methods

1. Generate a synthetic 2D phantom with several intensity regions and a compact lesion-like structure.
2. Add Gaussian noise to simulate a noisy, low-dose-style image.
3. Apply Gaussian filtering (`sigma=1.4`).
4. Apply Chambolle Total Variation denoising (`weight=0.12`).
5. Display the noisy input and both denoised outputs side by side.

## Requirements

- Python 3.9 or newer
- NumPy
- Matplotlib
- SciPy
- scikit-image

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python day25_denoising.py
```

The script creates `day25_denoising.png` in the same folder.

## Important limitation

The image is a **synthetic phantom**, not a real CT/MRI scan and not patient data. This is an educational demonstration of denoising behavior. It does not establish clinical performance or prove that TV denoising is best for every medical-imaging task. Results depend on the image characteristics and parameter choices; excessive TV regularization can also remove fine details.

## Reference

The implementation follows the Day 25 learning topic: comparison of Gaussian smoothing and Chambolle Total Variation denoising for edge-preserving image denoising.
