# 🖐️ Hand Gesture Recognition using Deep Learning (CNN)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A deep learning project that recognises **10 hand gestures** in real-time  
using a Convolutional Neural Network (CNN) trained on the LeapGestRecog dataset.

---

## 📌 Features
- Classifies 10 distinct hand gestures with ~99% test accuracy
- Real-time webcam prediction with OpenCV
- Data augmentation for improved generalisation
- Training curve, confusion matrix & per-class accuracy charts
- Streamlit web app for image-upload prediction

---

## 🧠 Gesture Classes
`palm` | `l` | `fist` | `fist_moved` | `thumb` | `index` | `ok` | `palm_moved` | `c` | `down`

---

## 🛠️ Technologies Used
| Technology | Version |
|---|---|
| Python | 3.10+ |
| TensorFlow / Keras | 2.13+ |
| OpenCV | 4.8+ |
| NumPy | 1.24+ |
| Scikit-learn | 1.3+ |
| Matplotlib / Seaborn | 3.7+ / 0.12+ |
| Streamlit | 1.25+ |

---

## 📁 Project Structure
```
HandGestureRecognition/
├── dataset/
│   └── leapGestRecog/        ← Download dataset here
├── models/
│   ├── best_model.keras      ← Auto-saved best checkpoint
│   ├── gesture_model.h5      ← Final trained model
│   └── label_encoder.pkl     ← Class label encoder
├── outputs/
│   ├── sample_images.png
│   ├── class_distribution.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── per_class_accuracy.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py        ← Dataset loading & preprocessing
│   └── model.py              ← CNN architecture
├── app.py                    ← Real-time webcam app
├── train.py                  ← Training + evaluation script
├── explore_dataset.py        ← Dataset exploration
├── streamlit_app.py          ← Streamlit web demo
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/HandGestureRecognition.git
cd HandGestureRecognition

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 📥 Dataset Setup

1. Go to: https://www.kaggle.com/gti-upm/leapgestrecog
2. Download and unzip the dataset
3. Place the extracted `leapGestRecog` folder inside `dataset/`

The final path should be: `dataset/leapGestRecog/00/01_palm/...`

---

## 🚀 How to Run

### Step 1 — Explore the dataset
```bash
python explore_dataset.py
```
Outputs: `outputs/sample_images.png`, `outputs/class_distribution.png`

### Step 2 — Train the model
```bash
python train.py
```
Outputs: `models/best_model.keras`, `models/gesture_model.h5`, training charts

### Step 3 — Real-time webcam demo
```bash
python app.py
```
Place your hand inside the green box. Press **Q** to quit.

### Step 4 — Streamlit web app (optional)
```bash
streamlit run streamlit_app.py
```

---

## 📊 Results

| Metric | Value |
|---|---|
| Test Accuracy | ~99% |
| Precision (avg) | ~99% |
| Recall (avg) | ~99% |
| F1-Score (avg) | ~99% |

### Training Curves
![Training Curves](outputs/training_curves.png)

### Confusion Matrix
![Confusion Matrix](outputs/confusion_matrix.png)

---

## 🔮 Future Improvements
- Transfer learning with MobileNetV2 / EfficientNet
- Multi-hand detection with MediaPipe
- Gesture-based keyboard / mouse control
- TensorFlow Lite for mobile deployment
- Sign language alphabet recognition

---

## 📋 GitHub Upload Steps

```bash
git init
git add .
git commit -m "Initial commit: Hand Gesture Recognition CNN project"
git remote add origin https://github.com/YOUR_USERNAME/HandGestureRecognition.git
git branch -M main
git push -u origin main
```

---

## 👨‍💻 Author
**Your Name** — Machine Learning Intern  
GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)

---

## 📄 License
This project is licensed under the MIT License.
