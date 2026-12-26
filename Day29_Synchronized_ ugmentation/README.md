
# Day 29 | Synchronized Spatial Augmentation for Image-Mask Pairs

## Project Overview

This project demonstrates synchronized geometric augmentation
for medical image and segmentation mask pairs.

When augmenting segmentation datasets, the same spatial
transformation must be applied to both the input image
and its corresponding ground-truth mask.

However, different interpolation methods are required.

## Objective

To demonstrate why image and mask interpolation should
be handled separately during spatial augmentation.

## Interpolation Methods

### 1. Image: Bilinear Interpolation

Order = 1

Bilinear interpolation produces smoother intensity transitions
when transforming continuous-valued image data.

### 2. Segmentation Mask: Nearest-Neighbor Interpolation

Order = 0

Nearest-neighbor interpolation preserves discrete mask labels
and prevents fractional class values from being introduced.

## Transformation

| Parameter | Value |
|---|---|
| Image Size | 100 × 100 |
| Rotation Angle | 25 degrees |
| Image Interpolation | Bilinear (order=1) |
| Mask Interpolation | Nearest Neighbor (order=0) |
| Reshape | False |

The same rotation angle and geometric settings are applied
to both the image and the mask.

## Implementation

1. Generate a synthetic grayscale image.
2. Create a corresponding binary segmentation mask.
3. Rotate the image using bilinear interpolation.
4. Rotate the mask using nearest-neighbor interpolation.
5. Verify that the transformed mask retains discrete labels.
6. Visualize both original and augmented image-mask pairs.

## Visualization

![Synchronized Image and Mask Augmentation](day29_augmentation.png)

## Technologies

- Python
- NumPy
- SciPy
- Matplotlib

## Installation

```bash
pip install -r requirements.txt
```

Or using Anaconda:

```bash
conda install -c conda-forge numpy matplotlib scipy
```

## Run the Project

```bash
python day29_augmentation.py
```

## Project Structure

```text
Day29_Synchronized_Augmentation/
│
├── day29_augmentation.py
├── day29_augmentation.png
├── README.md
└── requirements.txt
```

## Key Learning Outcomes

- Medical image data augmentation
- Synchronized image-mask transformations
- Spatial alignment
- Bilinear interpolation
- Nearest-neighbor interpolation
- Binary mask label preservation
- Segmentation data preprocessing

## Important Technical Note

Using linear interpolation on discrete segmentation masks
can introduce fractional values near boundaries.

Nearest-neighbor interpolation is therefore used for
categorical segmentation masks.

The image and mask must receive the same geometric
transformation, including rotation angle and spatial settings.

## Limitations

This experiment uses synthetic image and mask data rather
than real medical imaging datasets.

It demonstrates a 2D rotation operation and does not
represent a complete clinical data augmentation pipeline.

For real medical imaging workflows, image orientation,
voxel spacing, and spatial metadata must also be preserved.

## Author

**Arezoo Zandi**

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
