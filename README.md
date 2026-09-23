# 🛰️ Satellite Image Analysis using CNN

An image classification system that uses a Convolutional Neural Network (CNN) to classify satellite images into 10 different land-cover categories using the EuroSAT dataset.

The project also includes a Flask-based web application where users can upload a satellite image and receive a predicted land-cover class along with the model's confidence and probability distribution.

---

## 🚀 Live Demo

Try the deployed application here:

**[Open Satellite Image Classifier](https://satellite-image-analysis-9hggyy5pp-sd-43cc.vercel.app/)**

### 🧪 Try the Demo

The model is trained on the EuroSAT dataset and supports 10 land-cover classes.

For quick testing, sample EuroSAT images are provided in the [`sample_images`](./sample_images) folder. Download any of the images and upload it to the live demo.

Sample categories:
- AnnualCrop
- Forest
- Highway
- Residential
- River


## 📌 Project Overview

Satellite imagery contains valuable information about the Earth's surface, including forests, agricultural areas, rivers, residential regions, highways, and industrial areas.

The goal of this project is to build a deep learning image-classification system capable of automatically identifying the land-cover type represented in a satellite image.

The project follows an end-to-end machine learning workflow:

1. Dataset preparation
2. Image preprocessing
3. CNN model development
4. Model training
5. Model evaluation
6. Transfer learning experiments
7. Model comparison
8. Deployment using Flask
9. Web-based image prediction

---

## 🎯 Objectives

- Build a CNN for satellite image classification.
- Classify images into 10 EuroSAT land-cover categories.
- Evaluate the model using accuracy, loss, confusion matrix, precision, recall, and F1-score.
- Experiment with transfer learning using MobileNetV2.
- Compare the custom CNN with pretrained models.
- Deploy the final model through a Flask web application.
- Provide predictions through an interactive web interface.

---

## 🗂️ Dataset

The project uses the **EuroSAT RGB dataset**.

The dataset contains **27,000 RGB satellite images** divided into 10 land-cover classes.

### Classes

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

Each image is processed and resized to **64 × 64 pixels** for the custom CNN.

---

## 🧠 Custom CNN Architecture

The baseline model was developed using TensorFlow/Keras.

### Architecture

```text
Input Image
    ↓
64 × 64 × 3
    ↓
Rescaling (1/255)
    ↓
Conv2D (32 filters, 3×3)
    ↓
MaxPooling2D
    ↓
Conv2D (64 filters, 3×3)
    ↓
MaxPooling2D
    ↓
Conv2D (128 filters, 3×3)
    ↓
MaxPooling2D
    ↓
Flatten
    ↓
Dense (128 neurons)
    ↓
Dense (10 neurons, Softmax)
```

---

## 📊 Model Performance

The custom CNN achieved approximately **86.28% test accuracy** on the EuroSAT test set.

### Final Model

| Metric | Result |
|---|---:|
| Test Accuracy | **86.28%** |
| Test Loss | **0.43** |
| Number of Classes | **10** |
| Dataset Size | **27,000 images** |

The custom CNN was selected as the final model because it achieved better test performance than the transfer-learning experiments conducted during the project.

---

## 🔬 Transfer Learning Experiment

Transfer learning was explored using **MobileNetV2** pretrained on ImageNet.

The pretrained convolutional base was initially frozen and a new classification head was added for the 10 EuroSAT classes.

The model was subsequently fine-tuned to adapt the pretrained features to satellite imagery.

### Results

| Model | Test Accuracy |
|---|---:|
| Custom CNN Baseline | **86.28%** |
| MobileNetV2 Transfer Learning | **78.72%** |
| Fine-tuned MobileNetV2 | **79.46%** |

Although MobileNetV2 is a powerful pretrained architecture, the custom CNN performed better on this particular dataset and experimental setup.

This demonstrates an important machine-learning principle: **a more complex or pretrained model does not automatically guarantee better performance for every dataset.**

---

## 📈 Evaluation

The final model was evaluated using:

- Accuracy
- Loss
- Confusion Matrix
- Precision
- Recall
- F1-score
- Individual prediction analysis

The classification report showed an overall accuracy of approximately **87%** on the evaluated test samples.

The model performed particularly well on classes such as **Forest, Residential, and SeaLake**, while classes such as **Highway and PermanentCrop** were more challenging.

---

## 🖥️ Application Demo

The trained model is deployed using a **Flask backend** with an HTML/CSS/JavaScript frontend.

Users can:

1. Upload a satellite image.
2. Send the image to the Flask backend.
3. Preprocess the image.
4. Run the trained CNN.
5. Receive the predicted land-cover class.
6. View the prediction confidence and top predictions.

### Web Application

![Satellite Image Analysis Web Application](screenshots/app.png)

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

### Classification Report

![Classification Report](screenshots/classification_report.png)

---

## 🏗️ Project Structure

```text
SatelliteImageAnalysis/
│
├── app.py
├── train_model.py
├── evaluate_model.py
├── finetune_mobilenetV2.py
├── transfer_learning.py
├── load_dataset.py
├── test_dataset.py
├── view_images.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── experiments/
│
├── models/
│   ├── eurosat_cnn_baseline.keras
│   ├── eurosat_cnn.keras
│   ├── eurosat_MobileNetV2.keras
│   └── eurosat_MobileNetV2_fine-tuned.keras
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│ 
│   
│
├── static/
│   ├── css/
│   └── js/
│
├── templates/
│   └── index.html
│
└── screenshots/
    ├── app.png
    ├── confusion_matrix.png
    └── classification_report.png
```

> The EuroSAT dataset and Python virtual environment are excluded from the GitHub repository using `.gitignore`.

---

## ⚙️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Pillow
- Scikit-learn
- Matplotlib
- Flask
- HTML
- CSS
- JavaScript
- Git & GitHub

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone <https://github.com/subhadrad668-jpg/SatelliteImageAnalysis.git>
cd SatelliteImageAnalysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Flask application

```bash
python app.py
```

Open the local URL shown in the terminal, usually:

```text
http://127.0.0.1:5000
```

---

## 🧪 Future Improvements

Possible future improvements include:

- Training with higher-resolution satellite images.
- Experimenting with additional pretrained architectures such as EfficientNet.
- Hyperparameter optimization.
- More extensive data augmentation.
- Adding batch prediction for multiple satellite images.
- Adding interactive visualization of prediction probabilities.

---

## 👩‍💻 Author

**Subhadra Das**

Computer Science & Engineering  
Haldia Institute of Technology