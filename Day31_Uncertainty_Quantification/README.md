
# Day 31 | Predictive Uncertainty Quantification

## Project Overview

This project explores ensemble-based predictive uncertainty
using a Random Forest classifier.

Rather than relying only on the final ensemble prediction,
we extract probability estimates from individual decision
trees and measure their disagreement.

The objective is to identify predictions with relatively
high ensemble variability.

## Dataset

This experiment uses the Breast Cancer Wisconsin dataset
available through scikit-learn.

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

X = data.data
y = 1 - data.target
```

The malignant class is mapped to the positive class (1).

## Methodology

### 1. Train/Test Split

- Training set: 80%
- Test set: 20%
- Random state: 42
- Stratified split

### 2. Random Forest Ensemble

A Random Forest classifier is trained using 100 decision trees.

### 3. Individual Tree Predictions

The malignant-class probability is extracted from each
individual tree for every test sample.

### 4. Ensemble Mean Probability

The mean probability is calculated across all trees:

Mean Probability = Mean(P1, P2, ..., Pn)

### 5. Ensemble Uncertainty

Uncertainty is estimated using the standard deviation
of individual tree probabilities:

Uncertainty = Standard Deviation(P1, P2, ..., Pn)

A larger standard deviation indicates greater disagreement
among the trees.

## Illustrative Uncertainty Threshold

The experiment uses:

```python
uncertainty_threshold = 0.25
```

Samples exceeding this threshold are highlighted as
high-uncertainty cases for illustrative review.

This is an experimental threshold, not a clinically
validated decision rule.

## Visualization

The scatter plot displays:

- X-axis: Mean predicted malignancy probability
- Y-axis: Ensemble standard deviation
- Color: Prediction standard deviation
- Dashed horizontal line: Illustrative threshold (0.25)

![Predictive Uncertainty](day31_uncertainty.png)

## Technologies

- Python
- NumPy
- Matplotlib
- Scikit-learn
- Random Forest

## Installation

```bash
pip install -r requirements.txt
```

Or using Anaconda:

```bash
conda install -c conda-forge numpy matplotlib scikit-learn
```

## Run the Project

```bash
python day31_uncertainty.py
```

## Project Structure

```text
Day31_Uncertainty_Quantification/
│
├── day31_uncertainty.py
├── day31_uncertainty.png
├── README.md
└── requirements.txt
```

## Key Learning Outcomes

- Random Forest ensembles
- Individual tree probability extraction
- Mean predicted probability
- Prediction standard deviation
- Ensemble disagreement
- Predictive uncertainty visualization
- Human-in-the-loop review concepts

## Limitations

This project uses a public educational dataset and
a conventional Random Forest classifier.

The standard deviation across tree predictions is a
simple measure of ensemble disagreement. It is not
a calibrated probability of error and does not capture
all sources of predictive uncertainty.

The threshold of 0.25 is illustrative and has not
been clinically validated.

The experiment does not constitute a medical
diagnostic or decision-support system.

## Author

**Arezoo Zandi**

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
