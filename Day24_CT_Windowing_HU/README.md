# Day 24: CT Scan Windowing (Hounsfield Units)

This project demonstrates how **Window Level (WL)** and **Window Width (WW)** change the display of CT intensity values measured in **Hounsfield Units (HU)**.

The example creates a simplified, synthetic CT-like phantom and displays it using three common viewing windows. It is intended for learning and visualization—not for clinical interpretation.

## What this project demonstrates

- A synthetic 2D CT-like image with illustrative HU values.
- HU windowing by clipping an intensity interval and mapping it to the display range `[0, 1]`.
- Side-by-side comparison of raw HU values, lung window, soft-tissue window, and bone window.
- A dark Matplotlib theme consistent with the Day 23 benchmark visualization.

## Window settings

| View | Window Level (WL) | Window Width (WW) |
|---|---:|---:|
| Lung | -600 | 1500 |
| Soft tissue | 50 | 350 |
| Bone | 400 | 1800 |

These are illustrative display settings. Window presets can vary by scanner, protocol, and clinical task.

## Project structure

```text
Day24_CT_Windowing_HU/
├── day24_ct_windowing.py
├── day24_ct_windowing.png   # generated after running the script
├── README.md
└── requirements.txt
```

## Requirements

- Python 3.9 or newer
- NumPy
- Matplotlib

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

From this folder, execute:

```bash
python day24_ct_windowing.py
```

The script generates `day24_ct_windowing.png` in the same folder and opens the figure window.

## How windowing works

For a selected Window Level `WL` and Window Width `WW`:

```text
lower = WL - WW / 2
upper = WL + WW / 2
```

Image values below `lower` are clipped to the lower display limit, and values above `upper` are clipped to the upper display limit. The values inside the interval are linearly mapped to `[0, 1]` for display.

## Important limitation

**The image is synthetic, not a real CT scan.** The shapes and HU assignments are simplified for demonstration. This project does not process DICOM/NIfTI patient data, establish diagnostic performance, or provide medical advice. It must not be used for diagnosis or clinical decision-making.

## Author

Arezoo Zandi  
Medical AI learning project — Day 24
