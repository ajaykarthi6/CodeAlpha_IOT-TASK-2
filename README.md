<div align="center">

# 🤖 AIoT: Intelligent Systems Repository
### *Transforming Connected Devices into Intelligent Systems*

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)](https://tensorflow.org)
[![MQTT](https://img.shields.io/badge/Protocol-MQTT-purple?style=for-the-badge)](https://mqtt.org)
[![5G](https://img.shields.io/badge/Network-5G%20%7C%206G-green?style=for-the-badge)](https://www.3gpp.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

> **Author:** Ajaykarthi B S | **Register No:** 111725109004  
> **Project Type:** Mini Project – Case Study | **Domain:** AIoT (Artificial Intelligence of Things)

---

</div>

## 📌 Table of Contents

- [Overview](#-overview)
- [What is AIoT?](#-what-is-aiot)
- [Repository Architecture](#-repository-architecture)
- [Case Studies](#-case-studies)
  - [Case A: Autonomous Drone Delivery](#-case-study-a--intelligent-autonomous-drone-delivery)
  - [Case B: Smart Sleep Monitoring](#-case-study-b--physiological-monitoring--smart-sleep-systems)
  - [Case C: AI Security & Fraud Detection](#-case-study-c--ai-driven-security--fraud-detection)
- [AIoT Architecture Layers](#-aiot-architecture-layers)
- [Key Enablers](#-key-enablers)
- [Challenges & Future Directions](#-challenges--future-directions)
- [Setup & Installation](#-setup--installation)
- [Usage Guide](#-usage-guide)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [References](#-references)

---

## 🌐 Overview

This repository contains the **complete implementation, simulations, and documentation** for the AIoT Mini Project Case Study. It explores how the fusion of **Artificial Intelligence (AI)** and the **Internet of Things (IoT)** creates intelligent, adaptive systems — called **AIoT** — that transform passive data streams into proactive, autonomous decision-making.

> *"IoT provides the nervous system; AI acts as the brain."*

---

## 🧠 What is AIoT?

**AIoT (Artificial Intelligence of Things)** represents the convergence of:

| Component | Role | Analogy |
|-----------|------|---------|
| 🌐 **IoT** | Data collection from physical world | Nervous System |
| 🤖 **AI / ML** | Pattern recognition, prediction, decisions | Brain |
| 📡 **5G / 6G** | Low-latency, high-bandwidth transmission | Circulatory System |
| ☁️ **Cloud** | Heavy computation, model training | Long-Term Memory |
| ⚡ **Edge Computing** | Real-time local inference | Reflexes |

Traditional IoT = **reactive** → AIoT = **proactive and predictive**

---

## 📁 Repository Architecture

```
aiot-intelligent-systems/
│
├── 📄 README.md                          ← You are here
├── 📄 LICENSE
├── 📄 requirements.txt
├── 📄 config/settings.yaml
│
├── 📂 docs/
│   ├── architecture/
│   │   └── aiot_architecture.md          ← Full layered architecture
│   ├── case-studies/
│   │   ├── drone_delivery.md
│   │   ├── smart_sleep.md
│   │   └── security_fraud.md
│   └── diagrams/
│       └── system_overview.md
│
├── 📂 src/
│   ├── core/
│   │   ├── edge/                         ← Edge computing modules
│   │   ├── cloud/                        ← Cloud AI integration
│   │   └── communication/               ← MQTT, 5G protocols
│   │
│   ├── drone-delivery/                   ← Case Study A
│   │   ├── models/                       ← Computer vision models
│   │   └── utils/
│   │
│   ├── smart-sleep/                      ← Case Study B
│   │   ├── models/                       ← BCG signal processing
│   │   └── utils/
│   │
│   └── security-fraud/                   ← Case Study C
│       ├── models/                       ← Behavioral biometrics
│       └── utils/
│
├── 📂 notebooks/                         ← Jupyter notebooks for analysis
├── 📂 datasets/sample/                   ← Sample sensor data
├── 📂 tests/                             ← Unit tests
└── 📂 assets/diagrams/                   ← Architecture visual assets
```

---

## 📊 Case Studies

### 🚁 Case Study A — Intelligent Autonomous Drone Delivery

**Challenge:** Traditional drones require constant human piloting or rigid GPS waypoints — unusable in dynamic urban environments.

**AIoT Solution:**

```
Sensor Array (LiDAR + Camera + Ultrasonic)
          ↓
  Edge AI (Obstacle Detection via Computer Vision)
          ↓
  5G Telemetry Stream → Central Control Hub
          ↓
  Cloud AI (Swarm Intelligence + Route Optimization)
          ↓
  Autonomous BVLOS Delivery
```

**Key Technologies:**
- 🎯 **Computer Vision** — Real-time obstacle classification (power lines, birds, aircraft)
- 📡 **5G URLLC** — Ultra-Reliable Low Latency for critical telemetry
- 🐝 **Swarm Intelligence** — Dynamic fleet rerouting on weather anomalies
- 🔋 **Battery Health Monitoring** — Continuous RPM and load telemetry

**Impact:** Safe Beyond-Visual-Line-of-Sight (BVLOS) operations, drastically reduced delivery times.

---

### 😴 Case Study B — Physiological Monitoring & Smart Sleep Systems

**Challenge:** Clinical sleep studies require invasive equipment that disrupts the physiological states being measured.

**AIoT Solution:**

```
Piezoelectric Sensors + Thermal Arrays (embedded in mattress)
          ↓
  BCG (Ballistocardiography) — heartbeat + lung movement
          ↓
  Edge AI (Noise filtering, cardiac rhythm extraction)
          ↓
  Sleep Architecture Classification (REM vs Deep Sleep)
          ↓
  Closed-Loop Automation (temperature, lighting adjustment)
```

**Key Technologies:**
- 💓 **BCG Sensing** — Minute mechanical force detection from cardiac cycles
- 🧠 **Edge AI Signal Processing** — Artifact removal from noisy biometric data
- 🔄 **Closed-Loop Automation** — Autonomous environmental optimization
- 📊 **Longitudinal Health Analytics** — Sleep apnea & arrhythmia early detection

**Impact:** Non-invasive continuous health monitoring with longitudinal trend detection.

---

### 🔐 Case Study C — AI-Driven Security & Fraud Detection

**Challenge:** Sophisticated scams, deepfakes, and identity fraud outpace traditional rule-based security systems.

**AIoT Solution:**

```
Multi-Modal Device Inputs (mic, camera, accelerometer, touchscreen)
          ↓
  Behavioral Biometrics (typing patterns, handling pressure)
          ↓
  Cloud AI (LLM + Computer Vision via Azure OpenAI)
          ↓
  Simultaneous Audio + Visual Analysis
          ↓
  Real-Time Threat Flag + App Lock
```

**Key Technologies:**
- 🎭 **Deepfake Detection** — Acoustic artifact analysis in voice calls
- 👆 **Behavioral Biometrics** — Continuous identity verification via sensor patterns
- 🔊 **Multi-Modal AI** — Simultaneous audio stream + screen content analysis
- ⚡ **Real-Time Mitigation** — Instant alert and application lockdown

**Impact:** Proactive, adaptive shield against evolving digital threats without user friction.

---

## 🏗️ AIoT Architecture Layers

```
┌─────────────────────────────────────────────────────────┐
│               ☁️  CLOUD LAYER (Global Intelligence)      │
│   Model Training • OTA Updates • Swarm Coordination     │
│              Microsoft Azure AI • AWS IoT Core           │
├─────────────────────────────────────────────────────────┤
│          ⚡ EDGE / FOG LAYER (Local Inference)           │
│  TinyML • Real-time Decisions • Low-latency Processing   │
│        Edge Gateways • Local Area Network Nodes          │
├─────────────────────────────────────────────────────────┤
│           📡 COMMUNICATION LAYER (Data Transmission)    │
│     5G eMBB • URLLC • MQTT • LoRaWAN • Wi-Fi 6E        │
├─────────────────────────────────────────────────────────┤
│              🔌 DEVICE LAYER (Perception)                │
│  Sensors • Cameras • Biometrics • Actuators • LiDAR     │
│      Piezoelectric • Thermal Arrays • Microphones        │
└─────────────────────────────────────────────────────────┘
```

---

## ⚙️ Key Enablers

### 1. 📡 Advanced Communication (5G → 6G)
| Feature | Description | AIoT Use |
|--------|-------------|----------|
| **eMBB** | Enhanced Mobile Broadband | HD video from drone cameras |
| **URLLC** | Ultra-Reliable Low Latency | Autonomous drone navigation |
| **mMTC** | Massive Machine-Type Communication | Thousands of IoT sensors |

### 2. 🔬 TinyML (Edge Machine Learning)
- Neural networks compressed to run on **microcontrollers with kilobytes of RAM**
- Enables **offline AI inference** without cloud dependency
- Powers real-time decisions in drones, mattresses, and phones

### 3. 🔒 Federated Learning (Future)
```
Device 1 ─→ Local Training ─→ Weight Update ─→ ╮
Device 2 ─→ Local Training ─→ Weight Update ─→ ├─→ Global Model (Cloud)
Device N ─→ Local Training ─→ Weight Update ─→ ╯
                                                  ↓
                                           OTA Update to Devices
```
**Privacy preserved:** Raw data never leaves the device.

---

## ⚠️ Challenges & Future Directions

| Challenge | Description | Proposed Solution |
|-----------|-------------|-------------------|
| 🔐 **Data Privacy** | Intimate sensor data exposure | Federated Learning + End-to-End Encryption |
| 🔌 **Interoperability** | Fragmented proprietary protocols | Matter Standard + OpenAPI |
| 🔋 **Power Consumption** | Edge AI is energy-intensive | TinyML + Neuromorphic Chips |
| 📶 **Connectivity** | Remote area coverage gaps | LEO Satellites + 6G |
| 🧩 **Scalability** | Billions of devices to manage | Hierarchical Edge Architecture |

---

## 🛠️ Setup & Installation

### Prerequisites
```bash
Python >= 3.10
pip >= 23.0
git >= 2.40
```

### Clone & Install
```bash
# Clone the repository
git clone https://github.com/ajaykarthi/aiot-intelligent-systems.git
cd aiot-intelligent-systems

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

---

## 🚀 Usage Guide

### Simulate Drone Obstacle Detection
```bash
python src/drone-delivery/models/obstacle_detector.py --demo
```

### Simulate BCG Signal Processing
```bash
python src/smart-sleep/models/bcg_processor.py --input datasets/sample/bcg_sample.csv
```

### Run Fraud Detection Demo
```bash
python src/security-fraud/models/fraud_detector.py --mode demo
```

### Run All Tests
```bash
pytest tests/ -v
```

---

## 💻 Technologies Used

| Category | Technologies |
|----------|-------------|
| **Languages** | Python 3.10+, JavaScript (Node.js) |
| **ML Frameworks** | TensorFlow, PyTorch, scikit-learn, TensorFlow Lite |
| **IoT Protocols** | MQTT, CoAP, AMQP, LoRaWAN |
| **Cloud Platforms** | Microsoft Azure AI, Azure IoT Hub |
| **Edge Computing** | TensorFlow Lite, ONNX Runtime, OpenVINO |
| **Signal Processing** | NumPy, SciPy, PyWavelets |
| **Computer Vision** | OpenCV, YOLO, MediaPipe |
| **Visualization** | Matplotlib, Plotly, Grafana |
| **Communication** | 5G URLLC, eMBB, Wi-Fi 6E |
| **Notebooks** | Jupyter Lab |

---

## 📚 References

1. Cisco Annual Internet Report (2018-2023) — IoT Device Growth Projections
2. 3GPP Release 17 — 5G URLLC Specifications
3. TensorFlow Lite Documentation — TinyML on Microcontrollers
4. Microsoft Azure IoT Hub Documentation
5. Pan, J., & McElhannon, J. (2018). Future Edge Cloud and Edge Computing for IoT Applications. *IEEE Internet of Things Journal*
6. McMahan, B., et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *(Federated Learning — Original Paper)*
7. Yang, Z., et al. (2019). Federated Machine Learning: Concept and Applications. *ACM Transactions on Intelligent Systems*

---

<div align="center">

**Made with ❤️ by Ajaykarthi B S | Register No: 111725109004**  
*Mini Project – AIoT Case Study*

⭐ *Star this repository if you found it helpful!*

</div>
