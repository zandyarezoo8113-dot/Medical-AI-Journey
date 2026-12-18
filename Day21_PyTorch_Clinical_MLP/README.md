# Day 21: Deep Learning Foundations with PyTorch (Clinical MLP)

## 🎯 Objective
Transition from Scikit-Learn estimators to explicit PyTorch neural network architectures and custom training loops, establishing the deep learning foundation needed for medical imaging models.

## 🛠️ Technical Implementation
- Built a 3-layer Multi-Layer Perceptron (30 -> 32 -> 16 -> 1) with ReLU activations and Dropout(0.2) regularization.
- Used BCEWithLogitsLoss(pos_weight=2.5) to penalize false negatives during gradient descent.
- Tracked training vs. validation loss convergence across 60 epochs.

![Day 21 PyTorch MLP Learning Curve](day21_pytorch_mlp.png)
