# 🛰️ Satellite Image Analysis using CNN

An image classification system that uses a Convolutional Neural Network (CNN) to classify satellite images into 10 different land-cover categories using the EuroSAT dataset.

The project also includes a Flask-based web application where users can upload a satellite image and receive a predicted land-cover class along with the model's confidence and probability distribution.

---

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