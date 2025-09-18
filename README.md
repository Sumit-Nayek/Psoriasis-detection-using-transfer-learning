
---

# Psoriasis Detection using Transfer Learning

## 📌 Project Overview
This project focuses on detecting **Psoriasis** (a chronic skin disease) using **deep learning and transfer learning** techniques. The model leverages pre-trained CNN architectures to classify skin images, making it suitable for **computer-aided diagnosis** in dermatology.  

By applying **transfer learning**, the training process is faster, requires fewer resources, and achieves high accuracy even with limited medical image data.

---

## 🎯 Motivation
- Psoriasis affects millions worldwide and requires early detection for effective treatment.  
- Manual diagnosis is often time-consuming and subject to human error.  
- This project aims to build an **automated classification system** that supports dermatologists in making faster and more accurate diagnoses.

---

## 📂 Dataset
- The dataset consists of **skin lesion images** (Psoriasis vs. Non-Psoriasis).  
- Source: Publicly available dermatology image datasets (Kaggle / Dermatology repositories).  
- Images were preprocessed (resizing, normalization, augmentation) before training.  

> ⚠️ Note: Please ensure you download the dataset separately and place it in the `data/` folder.

---

## 🧠 Methodology
- **Model Architecture**: Transfer Learning with `MobileNetV1` (can be extended to ResNet, VGG, EfficientNet).  
- **Preprocessing**:
  - Image resizing  
  - Normalization  
  - Data Augmentation (rotation, flipping, zoom)  
- **Training**:
  - Fine-tuning pre-trained layers  
  - Adam optimizer  
  - Cross-entropy loss  

---

## 📊 Results
- Achieved **high accuracy (>90%)** on test images.  
- Model performance metrics:
  - Accuracy, Precision, Recall, F1-score  
  - Confusion Matrix for classification results  

> Add visualizations (confusion matrix, training curves, and sample predictions) here:  

---

---


## 📁 Repository Structure

```
Psoriasis-detection-using-transfer-learning/
│── data/               # Dataset (not included in repo)
│── models/             # Saved models
│── results/            # Evaluation results, plots, confusion matrix
│── notebooks/          # Jupyter notebooks for experimentation
│── train.py            # Training script
│── evaluate.py         # Evaluation script
│── requirements.txt    # Dependencies
│── README.md           # Project documentation
```

---

## 🚀 Future Work

* Extend model to multi-class skin disease classification.
* Deploy as a **web application** or **mobile app** for clinical use.
* Improve explainability using **Grad-CAM** or **SHAP** visualizations.

---

## 📜 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

---


