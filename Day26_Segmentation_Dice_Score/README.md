
# Day 26 | Lesion Segmentation & Dice Similarity Score

## Project Overview

This project demonstrates the Dice Similarity Coefficient (DSC),
a widely used metric for evaluating overlap between binary
segmentation masks.

The experiment compares:

- Ground Truth Mask
- Simulated Predicted Mask
- RGB Segmentation Overlap

The purpose is to understand how segmentation overlap is
measured and visualized in medical image analysis.

## Dice Similarity Coefficient

The Dice Similarity Coefficient is defined as:

DSC = 2 * |A ∩ B| / (|A| + |B|)

Where:

- A = Ground Truth Mask
- B = Predicted Mask
- A ∩ B = Intersection of both masks

The Dice score ranges from 0 to 1:

- 0: No overlap
- 1: Perfect overlap

## Visualization

The RGB overlap map uses three colors:

| Color | Meaning |
|---|---|
| Green | Under-segmentation (GT only) |
| Red | Over-segmentation (Prediction only) |
| Yellow | Correct overlap |

## Experimental Results

The synthetic masks produce the following result:

| Metric | Value |
|---|---:|
| Ground Truth Pixels | 1600 |
| Predicted Pixels | 1600 |
| Intersection Pixels | 1406 |
| Dice Score | 0.879 |

These values are specific to this synthetic example.

## Technologies

- Python
- NumPy
- Matplotlib

## Installation

```bash
conda install numpy matplotlib
```

Or:

```bash
pip install numpy matplotlib
```

## Run the Project

```bash
python day26_segmentation_dice.py
```

## Project Structure

```text
Day26_Segmentation_Dice_Score/
│
├── day26_segmentation_dice.py
├── day26_dice_score.png
├── requirements.txt
└── README.md
```

## Output

![Day 26 Dice Score](day26_dice_score.png)

## Key Learning Outcomes

- Binary segmentation masks
- Ground Truth vs. Predicted Mask
- Intersection and overlap calculation
- Dice Similarity Coefficient
- Under-segmentation and over-segmentation
- RGB mask visualization

## Limitations

This project uses synthetic binary masks rather than real medical
images or predictions from a trained segmentation model.

The reported Dice score is an illustrative result and does not
represent clinical segmentation performance.

## Author

**Arezoo Zandi**

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
