
# Day 33 | Clinical AI Decision Support Card

## Project Overview

A human-centered prototype for presenting medical AI
outputs in a structured and interpretable summary card.

The project demonstrates how risk scores, uncertainty,
explainability and radiomics information can be
organized for specialist review.

## Project Objectives

- Design a readable clinical AI output card.
- Present predicted malignancy risk.
- Display ensemble uncertainty.
- Highlight explainable AI feature drivers.
- Include illustrative radiomics information.
- Support human-centered review.

## Card Components

### 1. Predicted Risk

Displays an illustrative malignancy probability
and a configurable decision threshold.

### 2. Uncertainty Status

Displays the standard deviation of ensemble
predictions and an illustrative uncertainty status.

### 3. Explainable AI

Displays example feature names associated
with model predictions.

### 4. Radiomics Check

Displays an illustrative texture assessment.

### 5. Human Review

Provides a placeholder for specialist review.

## Visualization

![Clinical AI Decision Card](day33_clinical_card.png)

## Technologies

- Python
- Matplotlib

## Installation

```bash
conda install matplotlib
```

## Run

```bash
python day33_clinical_card.py
```

## Project Structure

```text
Day33_Clinical_Decision_Card/
|
|-- day33_clinical_card.py
|-- day33_clinical_card.png
|-- README.md
|-- requirements.txt
```

## Learning Outcomes

- Human-centered AI visualization
- Clinical decision support concepts
- Predictive uncertainty
- Explainable AI
- Model output interpretation
- Medical AI transparency

## Limitations

All displayed values are synthetic examples.

This prototype does not calculate calibrated risk,
SHAP values or radiomics features from real data.

The thresholds are illustrative and have not
been clinically validated.

This project is not intended for diagnosis,
treatment or clinical decision-making.

## Future Improvements

- Integrate trained model predictions.
- Add validated probability calibration.
- Integrate actual SHAP explanations.
- Calculate radiomics features.
- Evaluate uncertainty against prediction errors.
- Develop an interactive dashboard.

## Author

**Arezoo Zandi**

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
