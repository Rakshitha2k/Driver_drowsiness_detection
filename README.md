 # VisionWake: Real-Time Driver Drowsiness Detection System

A real-time computer vision system designed to detect driver fatigue and prevent road accidents under challenging real-world conditions, including low cabin lighting and partial facial visibility.

## 📌 Project Overview
Traditional vision-based driver monitoring systems often struggle in dim lighting or trigger false alarms during normal blinking and head movements. **VisionWake** solves this with a multi-modal detection pipeline and temporal state-filtering logic:

- **Low-Light Preprocessing:** Enhances dark or uneven video frames using **CLAHE** (Contrast Limited Adaptive Histogram Equalization) and automated letterboxing to preserve eye and facial detail.
- **Hybrid Eye-State Classification:** Uses **MediaPipe Face Landmarker** (0.10+ Tasks API) to isolate eye regions and feeds them into a **custom Sequential CNN (TensorFlow/Keras)** to predict eye-open probability (`p_open`).
- **Multi-Cue Fatigue Tracking:** Combines **PERCLOS** (percentage of eye closure over time), **Mouth Aspect Ratio (MAR)** for yawning, and **3D Head-Pose estimation** (pitch and yaw) for head nodding.
- **False-Alarm Suppression:** Implements sliding time-window queues, dynamic threshold tuning, and `eyes_reliable` state filtering to prevent false alerts when landmarks are temporarily occluded.
- **Real-Time Alerts:** Displays live telemetry and visual warnings on screen while triggering asynchronous audible alarms via **Pygame**.

## 🛠️ Tech Stack
- **Language:** Python
- **Computer Vision & Preprocessing:** OpenCV, MediaPipe Face Landmarker (0.10+ Tasks API), CLAHE
- **Deep Learning:** TensorFlow / Keras (Custom Sequential CNN)
- **Audio & UI Feedback:** Pygame, OpenCV HUD Overlay
- **Fatigue Metrics:** PERCLOS, Eye-Open Probability (`p_open`), MAR (Mouth Aspect Ratio), 3D Head-Pose (Pitch/Yaw)

## ⚙️ How It Works
1. **Capture & Enhancement:** Streams live webcam frames via OpenCV and applies CLAHE contrast enhancement and letterboxing for consistent model input.
2. **Landmark & Eye Extraction:** Detects facial landmarks and 3D head orientation using MediaPipe, cropping the eye regions for classification.
3. **CNN Inference & Geometric Analysis:** Runs the custom Sequential CNN to calculate eye-open probability (`p_open`) while computing MAR and head-pose angles.
4. **Temporal Drowsiness Logic:** Evaluates PERCLOS, sustained yawning, and head tilt across sliding time windows, filtering out unreliable frames (`eyes_reliable`) to avoid false triggers.
5. **Visual & Audible Warning:** Renders real-time status overlays on the video feed and plays an asynchronous alarm sound through Pygame when drowsiness thresholds are exceeded.

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Working webcam

### Installation
1. Clone the repository:
    git clone https://github.com/Rakshitha2k/Driver_drowsiness_detection.git
