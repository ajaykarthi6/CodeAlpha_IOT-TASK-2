# AIoT System Architecture

## Overview

The AIoT architecture is divided into four interconnected layers, each with defined roles and responsibilities.

```
┌──────────────────────────────────────────────────────────────────┐
│                   ☁️  CLOUD LAYER                                 │
│                                                                  │
│  ┌───────────────┐  ┌───────────────┐  ┌──────────────────────┐ │
│  │  Model        │  │  Federated    │  │  Fleet / Swarm       │ │
│  │  Training     │  │  Aggregation  │  │  Coordination        │ │
│  │  (GPU Cluster)│  │  (FedAvg)     │  │  (Azure IoT Hub)     │ │
│  └───────────────┘  └───────────────┘  └──────────────────────┘ │
│                        ↑ OTA Updates ↓                           │
├──────────────────────────────────────────────────────────────────┤
│                   📡 COMMUNICATION LAYER                         │
│                                                                  │
│   5G URLLC (< 1ms)   ·   MQTT QoS-1   ·   LoRaWAN   ·  Wi-Fi 6 │
├──────────────────────────────────────────────────────────────────┤
│                   ⚡ EDGE / FOG LAYER                            │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐   │
│  │  TinyML      │  │  Signal       │  │  Behavioral         │   │
│  │  (Obstacle   │  │  Processing   │  │  Biometrics AI      │   │
│  │   Detection) │  │  (BCG/Sleep)  │  │  (Security)         │   │
│  └──────────────┘  └──────────────┘  └─────────────────────┘   │
├──────────────────────────────────────────────────────────────────┤
│                   🔌 DEVICE LAYER                                │
│                                                                  │
│  LiDAR · Camera · Ultrasonic · Piezoelectric · Thermal Arrays   │
│  Accelerometer · Touchscreen · Microphone · Gyroscope            │
└──────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
Physical World
     │
     ▼
[Sensors & Actuators]     ← DEVICE LAYER
     │  Raw sensor data
     ▼
[Edge AI Processor]       ← EDGE LAYER
     │  Filtered insights + weight deltas
     ▼
[5G / MQTT Gateway]       ← COMMUNICATION LAYER
     │  Compressed telemetry
     ▼
[Cloud AI Platform]       ← CLOUD LAYER
     │  Global model + OTA update
     ▼
[Back to Edge Devices]    ← OTA Update Loop
```

## Layer Specifications

### Device Layer
- Sensors: LiDAR (50m range), piezoelectric arrays, thermal cameras, MEMS microphones
- Microcontrollers: ARM Cortex-M7, ESP32-S3 with vector extensions
- Power budget: < 100mW for always-on sensing

### Edge Layer
- Inference hardware: NVIDIA Jetson Nano (drones), custom ASIC (mattress), mobile NPU (phones)
- Model size budget: < 256 KB RAM (TinyML)
- Latency target: < 50ms end-to-end

### Communication Layer
- Protocol: MQTT over 5G URLLC
- Latency: 0.5–1.2 ms round-trip
- Bandwidth: eMBB for video, mMTC for sensor arrays

### Cloud Layer
- Platform: Microsoft Azure IoT Hub + Azure AI
- Training: GPU clusters for periodic model refresh
- Privacy: Federated Learning — raw data never leaves devices
