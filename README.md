# 🚦 German Traffic Sign Recognition using Convolutional Neural Networks (CNN)

A web-based image classification system for recognizing German traffic signs using Convolutional Neural Networks (CNN) and Flask.

## 📌 Overview

This project implements a CNN model to classify German traffic signs from images. The application allows users to upload an image and receive a prediction result through an interactive web interface.

The system is built using:

* TensorFlow / Keras
* Flask
* OpenCV
* Bootstrap
* Docker
* Hugging Face Spaces

---

## ✨ Features

* Upload traffic sign images.
* Automatic image preprocessing.
* Traffic sign classification using CNN.
* Prediction confidence display.
* Responsive and modern user interface.
* Online deployment with Hugging Face Spaces.

---

## 📂 Dataset

Dataset used in this project:

**German Traffic Sign Recognition Benchmark (GTSRB)**

Dataset source:

https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

The dataset contains 43 traffic sign classes and thousands of training and testing images.

---

## 🧠 CNN Architecture

The model consists of:

* Conv2D (32 filters)
* MaxPooling2D
* Conv2D (64 filters)
* MaxPooling2D
* Conv2D (128 filters)
* MaxPooling2D
* Flatten Layer
* Dense Layer (128 neurons)
* Dropout Layer
* Softmax Output Layer (43 classes)

---

## 📁 Project Structure

```text
AI10-CNN/
│
├── app.py
├── Dockerfile
├── requirements.txt
├── README.md
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── style.css
│   └── uploads/
│
└── gtsrb_cnn.ipynb
```

---

## ⚙️ Installation

Clone repository:

```bash
git clone https://github.com/ReidOates/AI10.git
```

Move into project folder:

```bash
cd AI10
```

Create virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

### Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## 📊 Model Evaluation

Evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1-Score
* Classification Report
* Confusion Matrix
* ROC Curve
* Grad-CAM Visualization

---

## 🌐 Deployment

This application is deployed using Hugging Face Spaces with Docker.

---

## 🛠 Technologies Used

* Python
* TensorFlow
* Keras
* Flask
* OpenCV
* NumPy
* Matplotlib
* Scikit-Learn
* Bootstrap
* Docker
* Hugging Face Spaces

---

## 📜 License

This project was developed for educational and research purposes.

---

Universitas Bale Bandung (UNIBBA)

Department of Informatics Engineering
