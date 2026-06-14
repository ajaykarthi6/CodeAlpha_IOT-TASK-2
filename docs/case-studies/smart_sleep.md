# Case Study B: Physiological Monitoring & Smart Sleep Systems

## Problem Statement
Clinical sleep studies require invasive, uncomfortable equipment that disrupts
the physiological states being measured.

## Solution: Non-Intrusive Smart Mattress

### Sensor Array
- Piezoelectric sensors (16-grid array embedded in mattress fabric)
- Thermal array (skin temperature mapping)
- Ambient environment sensors (room temp, light, sound)

### BCG Signal Pipeline
```
Piezoelectric raw signal (256 Hz)
    │
    ▼
Band-pass filter: 0.5–5.0 Hz (cardiac band)
Band-pass filter: 0.15–0.5 Hz (respiratory band)
    │
    ▼
Peak detection → Inter-beat intervals
    │
    ▼
Heart Rate (BPM) + Respiratory Rate (breaths/min)
    │
    ▼
1D-CNN Sleep Stage Classifier
    │
    ▼ Stage: N1 / N2 / N3 / REM / Awake
Closed-Loop Environment Controller
    │
    ▼
Mattress temperature + Room lighting + White noise
```

### Sleep Stage Signatures
| Stage | HR | RR | Movement | Brain Waves |
|-------|----|----|----------|-------------|
| Awake | 70–90 | 15–20 | High | Beta |
| N1 | 65–75 | 14–18 | Low | Alpha/Theta |
| N2 | 60–70 | 12–16 | Very Low | Sleep spindles |
| N3 | 50–65 | 10–14 | Minimal | Delta |
| REM | 60–90 | 14–18 | Minimal (atonia) | Mixed |

## Clinical Impact
- Early detection of sleep apnea (cessation of respiratory rate signal)
- Cardiac arrhythmia detection (irregular inter-beat intervals)
- Longitudinal sleep quality tracking
