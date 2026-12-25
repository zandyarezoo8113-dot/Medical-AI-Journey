
# Day 28 | Morphological Post-Processing of Segmentation Masks

## Project Overview

This project explores morphological post-processing techniques
for cleaning binary segmentation masks.

Two fundamental operations are implemented using scikit-image:

- Binary Opening
- Binary Closing

The experiment demonstrates how these operations can remove
small isolated foreground components and fill small internal holes.

## 1. Binary Opening

Opening consists of erosion followed by dilation.

A ∘ B = (A ⊖ B) ⊕ B

It can help:
- Remove small isolated foreground objects.
- Smooth certain boundary irregularities.
- Separate narrow connections.

## 2. Binary Closing

Closing consists of dilation followed by erosion.

A • B = (A ⊕ B) ⊖ B

It can help:
- Fill small internal holes.
- Close narrow gaps.
- Connect nearby foreground regions.

## Processing Pipeline

1. Generate a synthetic binary segmentation mask.
2. Introduce a small internal hole.
3. Add isolated foreground noise.
4. Apply Binary Opening using a disk of radius 3.
5. Apply Binary Closing using a disk of radius 4.
6. Visualize the results at each stage.

## Experimental Results

| Stage | Foreground Pixels |
|---|---:|
| Raw Mask | 1584 |
| After Opening | 1555 |
| After Closing | 1580 |

Additional observations:

- The isolated 3 × 3 noise component is removed.
- The 5 × 5 internal hole is filled.
- Results are specific to this synthetic example.

## Visualization

![Morphological Post-Processing](day28_morphology.png)

## Technologies

- Python
- NumPy
- Matplotlib
- Scikit-image

## Installation

```bash
pip install -r requirements.txt
```

Or using Anaconda:

```bash
conda install -c conda-forge numpy matplotlib scikit-image
```

## Run the Project

```bash
python day28_morphology.py
```

## Project Structure

```text
Day28_Morphological_PostProcessing/
│
├── day28_morphology.py
├── day28_morphology.png
├── README.md
└── requirements.txt
```

## Key Learning Outcomes

- Binary segmentation masks
- Mathematical morphology
- Binary erosion and dilation
- Binary Opening and Closing
- Structuring elements
- Segmentation mask refinement
- Visualization of post-processing results

## Limitations

This experiment uses synthetic binary masks rather than real
medical images or predictions from a trained segmentation model.

Morphological operations can modify small structures and
segmentation boundaries depending on the structuring element
and its size.

The results do not represent clinical performance.

## Author

**Arezoo Zandi**

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
