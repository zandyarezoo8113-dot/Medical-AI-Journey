
# Day 30 | 3D Volumetric Multi-Planar Reconstruction (MPR)

## Project Overview

This project demonstrates Multi-Planar Reconstruction (MPR)
using a synthetic 3D voxel volume.

Instead of examining a 3D medical volume from only one
orientation, MPR extracts three orthogonal views:

- Axial
- Coronal
- Sagittal

The purpose is to understand how different anatomical
planes can be extracted from a 3D array.

## 3D Volume Representation

The synthetic volume has the following dimensions:

64 × 64 × 64

The array follows this coordinate convention:

(Z, Y, X)

Each voxel stores a synthetic intensity value.

| Structure | Synthetic Intensity |
|---|---:|
| Background | 0.0 |
| Main Structure | 0.5 |
| Simulated Lesion | 1.0 |

## Multi-Planar Reconstruction

### 1. Axial View

Extracted using:

```python
vol[z_idx, :, :]
```

Represents an X-Y plane at a fixed Z coordinate.

### 2. Coronal View

Extracted using:

```python
vol[:, y_idx, :]
```

Represents an X-Z plane at a fixed Y coordinate.

### 3. Sagittal View

Extracted using:

```python
vol[:, :, x_idx]
```

Represents a Y-Z plane at a fixed X coordinate.

## Selected Slice Coordinates

| View | Coordinate |
|---|---:|
| Axial | Z = 36 |
| Coronal | Y = 28 |
| Sagittal | X = 35 |

## Visualization

![3D Volumetric MPR](day30_3d_mpr.png)

The red contour represents the boundary of the synthetic lesion.

## Technologies

- Python
- NumPy
- Matplotlib

## Installation

```bash
pip install -r requirements.txt
```

Or using Anaconda:

```bash
conda install -c conda-forge numpy matplotlib
```

## Run the Project

```bash
python day30_3d_mpr.py
```

## Project Structure

```text
Day30_3D_Volumetric_MPR/
│
├── day30_3d_mpr.py
├── day30_3d_mpr.png
├── README.md
└── requirements.txt
```

## Key Learning Outcomes

- 3D volumetric data representation
- Voxel arrays
- Axial, Coronal, and Sagittal planes
- Multi-Planar Reconstruction
- 3D coordinate indexing
- Volumetric visualization
- Lesion boundary visualization

## Limitations

This project uses a synthetic 3D voxel volume rather
than real CT or MRI scans.

The intensity values are illustrative and do not
represent physical Hounsfield Units or MRI signal values.

No physical voxel spacing or patient orientation metadata
is included.

For real medical imaging workflows, image orientation,
voxel spacing, and coordinate metadata must be preserved
when extracting anatomical views.

## Author

**Arezoo Zandi**

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
