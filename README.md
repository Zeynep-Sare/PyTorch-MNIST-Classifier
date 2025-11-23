# MNIST Digit Classification with PyTorch 🚀

This project implements a Deep Neural Network (DNN) to classify handwritten digits from the MNIST dataset using PyTorch. By applying advanced techniques such as Data Augmentation and Early Stopping, the model achieves a high test accuracy of **98.81%**.

## 🧠 Model Architecture
- **Input:** 28x28 Greyscale Images (Flattened)
- **Structure:** 5-Layer Deep Neural Network (DeepNN)
- **Optimization:** Adam Optimizer, CrossEntropyLoss
- **Regularization:** - Batch Normalization (for stability)
  - Dropout (0.1 - to prevent overfitting)
  - Early Stopping (monitors validation loss)

## 📊 Results
| Metric | Score |
| :--- | :--- |
| **Test Accuracy** | **98.81%** |
| **Test Loss** | **0.0383** |

## 🛠️ Techniques Used
- **Data Augmentation:** Applied Random Rotation (10°) and Affine transformations to improve model generalization on unseen data.
- **Early Stopping:** Training stops automatically if the validation loss does not improve for 3 consecutive epochs, saving the best model.
- **Learning Rate Tuning:** Optimized learning rate (0.001) for stable convergence.

## 📈 Visuals
![Training Results](training_results.png)

## 💻 How to Run

1. **Install dependencies:**
```bash
   pip install -r requirements.txt
```
2. **Run the training script:**
```bash
  python train.py
```