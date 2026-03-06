# 🚀 Python ML & Computer Vision Workshop

Welcome to the **Python ML & Computer Vision Workshop** repository! This project is a comprehensive suite of real-time interactive computer vision applications and AI prototypes. 

Built using cutting-edge frameworks including **YOLOv8, OpenCV, MediaPipe, DeepFace, and HuggingFace Sentence Transformers**, this repository explores everything from custom-trained sign language detection to AI fitness tracking and NLP-powered search engines.

---

## 🌟 Highlighted Feature: Custom YOLOv8 Hand Sign Translation

The focal point of this repository is a **Real-Time Hand Sign & Gesture Translator** powered by a custom-trained, state-of-the-art object detection model. 

Instead of relying solely on generic pre-trained landmark trackers, this module was built from the ground up to recognize sign language in complex, real-world environments.

### 🧠 The Tech Stack & Pipeline:
* **Custom Dataset Creation:** To achieve high accuracy, a proprietary dataset of hand signs was manually collected, curated, and annotated specifically for this project. 
* **YOLOv8 Architecture:** The custom dataset was utilized to train a **YOLOv8** model, enabling high-speed inference and robust detection resilient to varying lighting, backgrounds, and hand orientations.
* **Motion & Context Awareness:** Evaluates spatial trajectories to differentiate static signs from dynamic ones (e.g., waving, nodding, outward motions).
* **Live Sentence Building:** Implements a temporal hold-to-commit buffer that aggregates discrete signs into full sentences, applying auto-grammar rules prior to finalization.
* **Text-to-Speech (TTS):** Finalized sentences are synthesized into audio automatically using the `pyttsx3` engine.
* **Emergency Alerts:** Engineered to detect specific multi-hand SOS/HELP gestures, triggering automated SMTP email alerts.

---

## 🛠️ Additional Projects in this Repository

### 🏋️ AI Personal Trainer (`Ai_trainer_using_pose_module.py` & `posemodule.py`)
An automated repetition counter for bicep curls. It tracks anatomical joints via pose estimation, calculates the elbow angle, maps it to a completion percentage, and tracks repetitions in real-time.

### 🎭 Emotion Recognition with TTS (`Emotion.py`)
Leverages the `DeepFace` library to analyze the dominant facial emotion of the user (Happy, Sad, Angry, etc.) and executes asynchronous Text-to-Speech to announce state changes.

### 📏 Proximity Estimator & Alarm (`hand_dis.py`)
Calculates the physical distance of a hand from the camera utilizing focal length mathematics and perceived pixel width. 
* **Audio Alerts:** Triggers a pygame audio alarm (`alert.mp3`) or TTS voice warning if the subject breaches a 20cm threshold.

### 🪄 OpenCV Invisibility Cloak (`Invicible.py`)
Captures a static background matrix, isolates a specific color threshold (red) in the live video feed using HSV masking, and substitutes the masked area with the background array to simulate invisibility.

### 🧠 Product FAQ Search Engine (`product-faq.py`)
An NLP backend utility utilizing `sentence-transformers` (`all-MiniLM-L6-v2`) and **FAISS**. It vectorizes an e-commerce FAQ dataset and executes high-efficiency similarity searches to resolve user queries based on semantic proximity.

### 🤖 Face & Object Tracking (`facerecog.py` & `objectRecog.py`)
* **Face Mesh:** Constructs a 468-point facial landmark topology in real-time.
* **Object Recog:** A lightweight HSV color-masking pipeline optimized for isolating and tracking specific objects within the frame.

---

## 💻 Installation & Setup

1. **Clone the repository:**
   
   git clone [https://github.com/shownshaiju/Python_ML-Workshop.git](https://github.com/shownshaiju/Python_ML-Workshop.git)
   cd Python_ML-Workshop

 ##  Install the required dependencies:
Ensure a Python 3.8+ environment is active. Execute the following command to install the required libraries:

Bash
pip install ultralytics opencv-python mediapipe numpy pyttsx3 deepface pygame sentence-transformers faiss-cpu pandas
Model Weights:
Ensure the custom YOLOv8 weights file (e.g., best.pt) is located in the project root directory before initiating the translation scripts.

Execute the translator:
```
python newHG.py
```
## ⚙️ System Requirements
-  Python 3.x
- Functional Webcam interface
- Internet connection (required initially for fetching the DeepFace and Sentence Transformer weights)
