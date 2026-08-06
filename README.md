<img width="1408" height="768" alt="Gemini_Generated_Image_d24k1fd24k1fd24k" src="https://github.com/user-attachments/assets/560ecc92-1c46-4401-ad97-1b53b8c79546" />


[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)]()
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)]()
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

## Overview

Psoriasis is a chronic autoimmune skin disease that causes inflammation, redness, scaling, and skin lesions. Early diagnosis is essential for effective treatment, but manual diagnosis requires experienced dermatologists and may not always be readily available.

This repository presents a **deep transfer learning framework** for automated psoriasis detection using clinical skin images. Multiple state-of-the-art pretrained Convolutional Neural Networks (CNNs) are fine-tuned to classify psoriasis and non-psoriasis images with high accuracy.

The project demonstrates how transfer learning can significantly improve medical image classification, especially when only a limited number of labeled images are available.

---

## 🎯 Objectives

- Develop an automated psoriasis detection system.
- Compare multiple pretrained CNN architectures.
- Apply transfer learning for improved classification accuracy.
- Reduce diagnostic time while assisting dermatologists.
- Provide a reproducible deep learning pipeline.

---

## 🧠 Deep Learning Models

The repository supports transfer learning using pretrained ImageNet models such as:

- VGG16
- VGG19
- ResNet50
- MobileNetV1
- (Additional architectures can be added easily)

Each model is fine-tuned by replacing the classification head while retaining pretrained feature extraction layers.

---

## 📂 Repository Structure

```
Psoriasis-detection-using-transfer-learning/
│
├── Dataset/
│   ├── Psoriasis/
│   └── Normal/
│
├── Models/
│
├── Training/
│
├── Evaluation/
│
├── Results/
│
├── notebooks/
│
├── requirements.txt
│
├── train.py
│
├── evaluate.py
│
└── README.md
```

---

## 🖼 Dataset

The dataset consists of clinical skin images collected under controlled conditions and categorized into:

- Psoriasis
- Normal Skin

Images are resized and normalized before training.

> **Note:** The dataset used in the associated publication is available separately.

Dataset Repository:

https://github.com/Sumit-Nayek/Psoriasis_Data

---

## ⚙️ Methodology

The complete workflow consists of:

```
Image Acquisition
        │
        ▼
Image Preprocessing
        │
        ▼
Transfer Learning
(Pretrained CNN)
        │
        ▼
Feature Extraction
        │
        ▼
Fine Tuning
        │
        ▼
Classification
(Psoriasis / Normal)
```

---

## 📊 Training Pipeline

1. Image preprocessing
2. Data augmentation
3. Train-validation split
4. Transfer learning
5. Fine tuning
6. Model evaluation
7. Performance comparison

---

## 📈 Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC Curve
- AUC Score

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/Sumit-Nayek/Psoriasis-detection-using-transfer-learning.git
```

Move into the project

```bash
cd Psoriasis-detection-using-transfer-learning
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Training

```bash
python train.py
```

---

## 🧪 Evaluation

```bash
python evaluate.py
```

---

## 🔬 Research Publication

This repository is associated with the published research article:

**CAD-PsorNet: Deep Transfer Learning for Computer-Assisted Diagnosis of Skin Psoriasis**

**Authors**

- Chandan Chakraborty
- Unmesh Achar
- **Sumit Nayek**
- Arun Achar
- Rashmi Mukherjee

Published in:

**Scientific Reports (Nature Portfolio), 2024**

DOI:

https://doi.org/10.1038/s41598-024-76852-6

If you use this repository in your research, please cite the paper.

---

## 📚 Citation

```bibtex
@article{chakraborty2024cadpsornet,
  title={CAD-PsorNet: Deep Transfer Learning for Computer-Assisted Diagnosis of Skin Psoriasis},
  author={Chakraborty, Chandan and Achar, Unmesh and Nayek, Sumit and Achar, Arun and Mukherjee, Rashmi},
  journal={Scientific Reports},
  volume={14},
  pages={26557},
  year={2024},
  publisher={Nature}
}
```

---

## 💻 Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- Pandas

---

## 🤝 Contributions

Contributions are welcome.

1. Fork the repository.
2. Create a new feature branch.
3. Commit your changes.
4. Submit a Pull Request.

---

## 📜 License

This project is released under the MIT License.

---

## 👤 Author

**Sumit Nayek**

Research Scholar

National Institute of Technical Teachers' Training and Research (NITTTR), Kolkata

GitHub:

https://github.com/Sumit-Nayek
Portfolio: https://portfolio-1-zeta-eight.vercel.app/

---

## ⭐ If you find this repository useful

Please consider giving it a ⭐ on GitHub. It helps increase the visibility of the project and supports future research.
