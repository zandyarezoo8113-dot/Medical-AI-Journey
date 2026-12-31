# Day 34: DICOM Pixel Rescaling to Hounsfield Units (HU)

## 🎯 Objective
Convert raw vendor-stored CT pixel arrays into standardized physical **Hounsfield Units (HU)** using DICOM metadata attributes (`RescaleSlope` and `RescaleIntercept`) prior to soft-tissue windowing.

## 🛠️ Technical Implementation
- Applied linear intensity transformation: `HU = pixel * RescaleSlope + RescaleIntercept`.
- Applied abdominal soft-tissue windowing (`[-75, +175] HU`) to isolate subtle lesion contrast from raw dynamic ranges.

![Day 34 DICOM HU Rescaling](day34_hu_rescaling.png)
