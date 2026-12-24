
# Day 27 | Boundary Error Analysis via Hausdorff Distance

## Project Overview

This project explores Hausdorff Distance (HD), a geometric
metric used to evaluate boundary deviations between two
segmentation contours.

Following the Dice Similarity Coefficient experiment in Day 26,
this implementation focuses on worst-case boundary error.

## Objective

Dice measures region overlap, but it does not directly describe
the largest spatial deviation between two contours.

Hausdorff Distance measures the maximum of the two directed
Hausdorff distances.

## Mathematical Definition

Directed Hausdorff Distance:

h(A, B) = max(a in A) min(b in B) d(a, b)

Symmetric Hausdorff Distance:

HD(A, B) = max(h(A, B), h(B, A))

Where:

- A: Ground Truth contour
- B: Predicted contour
- d(a, b): Euclidean distance between two points

## Implementation

The project uses:

- NumPy for contour generation
- SciPy for Hausdorff Distance calculation
- Matplotlib for visualization

A localized deviation is introduced into the predicted
synthetic contour to demonstrate worst-case boundary error.

## Experimental Results

| Metric | Result |
|---|---:|
| Ground Truth to Prediction | 6.32 px |
| Prediction to Ground Truth | 11.21 px |
| Symmetric Hausdorff Distance | 11.21 px |

The results correspond to the synthetic contours generated
by this experiment.

## Visualization

![Hausdorff Distance Visualization](day27_hausdorff.png)

## Project Structure

```text
Day27_Hausdorff_Distance/
│
├── day27_hausdorff.py
├── day27_hausdorff.png
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python day27_hausdorff.py
```

## Key Learning Outcomes

- Ground Truth vs. Predicted Contours
- Directed Hausdorff Distance
- Symmetric Hausdorff Distance
- Worst-case boundary deviation
- Geometric segmentation evaluation
- Visualization of contour errors

## Limitations

This experiment uses synthetic geometric contours rather
than real medical images or segmentation predictions.

The reported distance is measured in pixels because no
physical pixel spacing is provided.

For real medical imaging applications, image spacing and
physical coordinate systems should be considered.

This experiment does not represent clinical performance.

## Author

**Arezoo Zandi**

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
