# Day 32 | Clinical Data Drift Monitoring

## Project Overview

This project demonstrates statistical data drift detection
using the two-sample Kolmogorov-Smirnov (KS) test.

The experiment compares a reference feature distribution
against a simulated shifted distribution.

## Dataset

Breast Cancer Wisconsin Dataset

Source: Scikit-learn

Feature: Mean Radius

## Methodology

1. Load the public breast cancer dataset.
2. Split the feature into reference and incoming samples.
3. Simulate a distribution shift.
4. Perform the two-sample KS test.
5. Evaluate the p-value.
6. Generate a statistical drift alert.
7. Visualize both distributions.

## Simulated Drift

The incoming feature values are transformed using:

python
drifted = incoming * 1.18 + 1.2


This transformation simulates changing measurement
conditions.

## Statistical Test

### Kolmogorov-Smirnov Test

The KS test compares the empirical cumulative
distribution functions of two samples.

### Hypotheses

- H0: Both samples come from the same distribution.
- H1: The samples come from different distributions.

### Significance Level

python
alpha = 0.05


### Alert Rule

- p-value < 0.05: Statistically significant difference.
- p-value >= 0.05: Insufficient evidence to reject H0.

## Visualization

![Data Drift Monitoring](day32_data_drift.png)

The visualization includes:

- Reference distribution
- Simulated drifted distribution
- Mean feature values
- KS statistic
- P-value
- Statistical alert status

## Technologies

- Python
- NumPy
- SciPy
- Scikit-learn
- Matplotlib

## Installation

bash
pip install -r requirements.txt


## Run the Project

bash
python day32_data_drift.py


## Project Structure

text
Day32_Data_Drift_Monitoring/
|
|-- day32_data_drift.py
|-- day32_data_drift.png
|-- README.md
|-- requirements.txt


## Key Learning Outcomes

- Data drift monitoring
- Covariate distribution shifts
- Statistical hypothesis testing
- Kolmogorov-Smirnov test
- P-value interpretation
- Model monitoring
- Healthcare MLOps concepts

## Limitations

This experiment uses a public dataset and
artificially simulated distribution shifts.

The KS test detects distribution differences,
not necessarily model performance degradation.

Only one feature is monitored.

Multiple-feature monitoring, temporal dependence,
sample size and multiple-testing corrections
should be considered in production workflows.

This project is not clinically validated.

## Author

Arezoo Zandi

Computer Engineering | Artificial Intelligence | Medical AI

---

Part of the Medical AI Learning Journey.
