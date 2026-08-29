# 🤟 American Sign Language (ASL) Recognition AI Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow)](https://tensorflow.org)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, production-ready deep learning application that converts static images of **American Sign Language (ASL)** hand gestures into text in real-time. Powered by a fine-tuned **EfficientNetB4** convolutional network and wrapped in an intuitive **Streamlit** user interface.

---

## 📌 Table of Contents
- [Overview & Accessibility Impact](#-overview--accessibility-impact)
- [Key Features](#-key-features)
- [Demo & Interface Preview](#-demo--interface-preview)
- [Project Directory Structure](#-project-directory-structure)
- [Model Architecture & Dataset](#-model-architecture--dataset)
- [Local Installation & Setup Guide](#-local-installation--setup-guide)
- [GitHub Setup & Git LFS Integration](#-github-setup--git-lfs-integration)
- [License & Contributing](#-license--contributing)

---

## 💡 Overview & Accessibility Impact

American Sign Language (ASL) is the primary language used by over 500,000 deaf and hard-of-hearing individuals in the United States and Canada. Communication barriers between signing and non-signing populations often create challenges in educational, healthcare, and professional environments.

This project bridges that gap by deploying a computer vision system capable of classifying hand gesture photographs into **29 distinct ASL categories** (alphabet letters `A` through `Z` plus control gestures `space`, `del`, and `nothing`).

---

## ⚡ Key Features

- **Static Image Recognition**: Restricts input strictly to high-resolution image formats (`.jpg`, `.jpeg`, `.png`) to eliminate video stream overhead and guarantee high accuracy per frame.
- **Fast Cached Inference**: Utilizes `@st.cache_resource` to keep the model weights pre-loaded in memory, achieving inference speeds under 50 ms.
- **Top-K Probability Visualization**: Displays the primary predicted sign along with interactive progress bars for secondary confidence scores.
- **EXIF Auto-Orientation & Preprocessing**: Automatically transposes mobile camera photographs to correct orientation and normalizes image arrays for the neural network.
- **Modern Glassmorphism UI**: High-contrast, clean dark interface designed with responsive layout components.

---

## 📷 Demo & Interface Preview

*(Replace placeholders below with actual application screenshots after running locally)*

```
+-----------------------------------------------------------------------+
|  🤟 American Sign Language Recognition                                |
|  Instant deep learning gesture classification via EfficientNetB4       |
+------------------------------------+----------------------------------+
| 1. Input Image Selection           | 2. AI Recognition Results        |
|                                    |                                  |
| [ Drag and drop JPG/PNG file here ]|  +----------------------------+  |
|                                    |  |       Top Prediction       |  |
| Image Preview:                     |  |             B              |  |
| [ Hand Gesture Photo ]             |  |      98.4% Confidence      |  |
|                                    |  +----------------------------+  |
| Dimensions: 224 x 224 px           |  1. B [=========>    ] 98.4%   |
|                                    |  2. E [=>            ]  1.2%   |
+------------------------------------+----------------------------------+
```

---

## 📁 Project Directory Structure

```text
asl-project/
├── app.py                   # Main Streamlit web application interface
├── model/                   # Machine Learning model components
│   ├── model_loader.py      # Cached model loading & image preprocessing
│   └── best_asl_model.keras # Saved TensorFlow Keras model weights (363 MB)
├── utils/                   # Helper modules
│   ├── labels.py            # 29 ASL class definitions & sign descriptions
│   └── image_utils.py       # Image validation & EXIF orientation utility
├── requirements.txt         # Python project dependencies
├── .gitignore               # Excluded cache & local environment files
└── README.md                # Project documentation
```

---

## 🧠 Model Architecture & Dataset

### Model Details
- **Backbone Architecture**: `EfficientNetB4` (pre-trained on ImageNet)
- **Custom Classifier Head**:
  - Global Average Pooling
  - Dropout layer (`rate=0.5`)
  - Fully Connected Dense Layer (256 units, `ReLU` activation, `L2` regularization `0.01`)
  - Output Dense Layer (29 units, `Softmax` activation)
- **Input Dimensions**: `(224, 224, 3)` RGB channels
- **Target Accuracy**: ~99.2% validation accuracy

### Dataset
- **Name**: ASL Alphabet Dataset (Kaggle)
- **Classes (29 total)**:
  - 26 Alphabet signs: `A` to `Z`
  - 3 Control gestures: `space`, `del`, `nothing`

---

## 💻 Local Installation & Setup Guide

Follow these steps to run the application locally on your computer:

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/asl-sign-language-recognition.git
cd asl-sign-language-recognition
```

### 2. Create and Activate a Virtual Environment
- **Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Install Required Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
After running the command, open your browser and navigate to `http://localhost:8501`.

---

## 🚀 GitHub Setup & Git LFS Integration

Because the trained model file `model/best_asl_model.keras` is approximately **363 MB** (exceeding GitHub's 100 MB standard file limit), you must use **Git Large File Storage (Git LFS)** to upload the model weights.

### Step 1: Install Git LFS
- **Windows**: Install Git LFS via Git for Windows installer or run `winget install GitHub.GitLFS`.
- **macOS**: `brew install git-lfs`
- **Linux**: `sudo apt-get install git-lfs`

### Step 2: Initialize Git & Track Keras Model Files
Execute the following commands in the project directory:

```bash
# Initialize Git LFS
git lfs install

# Track heavy Keras model files
git lfs track "*.keras"

# Create .gitattributes file commit
git add .gitattributes

# Initialize Git repository
git init

# Add all project source files
git add .

# Commit changes
git commit -m "Initial commit: ASL recognition Streamlit application with EfficientNetB4 model"

# Rename branch to main
git branch -M main

# Add remote repository URL (replace with your GitHub repository link)
git remote add origin https://github.com/your-username/asl-sign-language-recognition.git

# Push to GitHub
git push -u origin main
```

---

## 📜 License & Contributing

Distributed under the **MIT License**. See `LICENSE` for more information.

Contributions, issues, and feature requests are welcome! Feel free to check out the issues page or submit a Pull Request.
