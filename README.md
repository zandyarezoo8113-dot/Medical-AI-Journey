# Medical-AI-Journey
# Medical AI & Computer Vision Journey (120 Days) 🧠💻

Welcome to my intensive 120-day roadmap focused on **Artificial Intelligence, Data Mining, and Medical Image Processing**.

## 📅 Progress Log
- **Day 01:** Learned 3D medical image representation (Matrices & Tensors), Pixel Normalization, and implemented automated 3D MRI tumor slice detection using `NumPy`.
- **Day 02:** Implemented medical data cleaning with `Pandas`, handling extreme outliers (`Age > 120`) and imputing missing clinical values (`NaN`) using `Median` statistics.
- **Day 03:** Built supervised disease classification models (`DecisionTreeClassifier`, `RandomForestClassifier`) with `train_test_split` and evaluated diagnostic safety using `Confusion Matrix` and `Recall`.
- **Day 04:** Implemented probabilistic risk scoring (`LogisticRegression` & `predict_proba`) and customized clinical decision thresholds (`0.35`) to catch borderline patients.
- **Day 05:** Implemented Z-Score Feature Scaling (`StandardScaler`) and built a `K-Nearest Neighbors (KNN)` classifier to ensure balanced distance calculations across multi-scale clinical biomarkers.
- **Day 06:** Scaled up to a real-world clinical dataset (`Wisconsin Breast Cancer Dataset`, 569 patients, 30 biomarkers) and built an end-to-end diagnostic pipeline combining `StandardScaler` and `LogisticRegression`.
- **Day 07:** Conducted systematic model benchmarking (`Logistic Regression`, `KNN`, `Decision Tree`, `Random Forest`) on the Wisconsin Breast Cancer dataset using `5-Fold Stratified Cross-Validation` and `Scikit-learn Pipelines` to prevent data leakage.
# Day 08: Support Vector Machines (SVM) & Clinical Model Benchmarking

## Overview
In medical AI research, relying on a single algorithm without comparative benchmarking can lead to suboptimal diagnostic decisions. On **Day 8** of my 120-day Medical AI & Computer Vision research journey, I implemented a **Support Vector Machine (SVM)** classifier and benchmarked it against **Logistic Regression** and **K-Nearest Neighbors (KNN)** on a real-world clinical dataset.

## Dataset
* **Source:** Wisconsin Breast Cancer Diagnostic Dataset (`scikit-learn`)
* **Samples:** 569 clinical records (Malignant vs. Benign tumors)
* **Features:** 30 real-valued diagnostic features computed from digitized images of fine needle aspirate (FNA) of breast masses.

## Methodology & Pipeline
1. **Train-Test Split:** 80% training set, 20% testing set (`random_state=42`).
2. **Feature Scaling:** Applied `StandardScaler` (fitted strictly on training data to prevent data leakage), which is critical for distance-based and margin-based algorithms like KNN and SVM.
3. **Model Benchmarking:** Trained and evaluated three distinct classifiers under identical experimental conditions:
   * **Logistic Regression** (`max_iter=1000`)
   * **K-Nearest Neighbors (KNN)** (`n_neighbors=5`)
   * **Support Vector Machine (SVM)** (`kernel='rbf'`, maximizing the decision boundary margin in high-dimensional space)
4. **Clinical Evaluation Metrics:** Evaluated models using **Accuracy**, **Recall (Sensitivity)**, and **F1-Score** to balance false positives and false negatives in medical screening.

## Key Takeaways
* **Maximum Margin Classification:** SVM effectively separates high-dimensional clinical data by finding the optimal hyperplane that maximizes the margin between healthy and high-risk classes.
* **Metric Alignment:** In clinical diagnostics, **F1-Score** and **Recall** provide a much more reliable assessment than Accuracy alone.

## Tech Stack
* Python 3
* `scikit-learn` (`SVC`, `LogisticRegression`, `KNeighborsClassifier`, `StandardScaler`)
* `pandas` & `NumPy`

| **Day 11** | **ROC & Threshold Tuning** | `roc_curve`, `auc`, Probability Calibration (`SVC`) | Achieved **0.994 AUC**; analyzed `0.50` vs `0.35` cutoffs to balance false alarms |

| **Day 12** |** Model Interpretability **| RandomForestClassifier, Gini Feature Importance | Identified top clinical markers (worst area, worst concave points) without scaling |

| **Day 13** |** Local Explainability** | SHAP (TreeExplainer), Waterfall Plots | Explained individual patient predictions to audit clinical risk factors |

| **Day 14**  |** Cost-Sensitive Learning** | XGBoost (XGBClassifier), scale_pos_weight | Penalized false negatives during training to reduce missed malignant cases |


| **Day 15** | **Imbalanced Evaluation** | `precision_recall_curve`, `PR-AUC` | Evaluated minority malignant class performance (`PR-AUC = 0.988`) |


| **Day 16** | **Class Imbalance** | `SMOTE`, `imblearn.pipeline.Pipeline` | Built leak-free oversampling pipeline to boost minority class sensitivity |


| **Day 17** | **Probability Calibration** | `CalibratedClassifierCV`, `brier_score_loss` | Calibrated risk probabilities and verified alignment via Reliability Curves |


| **Day 18** | **Dimensionality Reduction** | `StandardScaler`, `PCA(n_components=2)` | Compressed 30 clinical features to 2D (63.2% variance) to visualize patient clusters |


| **Day 19** | **Feature Selection** | `RFECV`, `StratifiedKFold`, `RandomForest` | Eliminated redundant measurements to preserve peak Recall with minimal clinical features |

| **Day 20** |**Medical Imaging & Radiomics**| skimage.feature, GLCM Texture Analysis | Extracted Contrast, Homogeneity, and Energy biomarkers from image patches |

| **Day 21** | **Deep Learning (PyTorch)** | PyTorch, nn.Module, BCEWithLogitsLoss | Built custom MLP with weighted loss and tracked training/validation convergence |

| **Day 22** | **MLOps & Serialization** | Pipeline, joblib, Latency Benchmarking | Packaged scaler, model, and clinical threshold into a deployable artifact (<1ms latency) |

| **Day 23: Final** |**5-Model Clinical Benchmark**| Evaluated 5 models on held-out test set using Recall and PR-AUC
selected calibrated RBF-SVM (threshold=0.35)|

 |**Day 24: CT Scan Hounsfield Unit** |**(HU) Windowing** | Implemented Soft-Tissue and Bone windowing transforms to enhance lesion contrast prior to segmentation |

 | **Day 25: Edge-Preserving Denoising** | **(Total Variation)** |Compared Gaussian smoothing vs. Chambolle Total Variation denoising to preserve tumor boundary sharpness|

| **Day 26: Segmentation Evaluation with Dice Coefficient**| **Implemented Dice Similarity Coefficient**|| and RGB ground-truth vs| prediction overlap visualization|

|**Day 27: Boundary Error Analysis via Hausdorff Distance**| |**Measured worst-case contour deviation between ground-truth**|and predicted tumor boundaries|

|**Day 28: Morphological Post-Processing for Segmentation Masks**|Applied binary opening |and| closing operations to eliminate false-positive speckles and fill internal
mask holes|

|**Day 29: Synchronized Spatial Augmentation for Image-Mask Pairs**|Implemented paired geometric transformations using nearest-neighbor interpolation (`order=0`) to |preserve discrete mask labels|

|**Day 30: 3D Volumetric Multi-Planar Reconstruction (MPR)**|Extracted synchronized Axial, Coronal, and Sagittal orthogonal views from 3D voxel arrays|

|**Day 31: Predictive Uncertainty Quantification for Clinical Safety**|Quantified ensemble standard deviation across predictions to flag ambiguous cases for clinician review|

| **Day 32: Covariate Shift & Data Drift Monitoring (KS-Test)** |Implemented two-sample Kolmogorov-Smirnov statistical tests to detect feature distribution shifts across clinical sites|

| **Day 33: Integrated Clinical Decision** | Support Summary Card Synthesized calibrated risk probability, uncertainty status, and SHAP risk drivers into an interpretable clinical output card|

| **Day 34** | **DICOM Intensity Rescaling** | `RescaleSlope`, `RescaleIntercept`, HU Windowing | Standardized raw scanner arrays into physical Hounsfield Units (`[-75, +175] HU`) |

| **Day 35** | **3D Voxel Resampling** | `scipy.ndimage.zoom`, Isotropic Spacing | Standardized anisotropic 3D volumes to uniform 1x1x1 mm physical geometry |
