"""
Case Study C — AI-Driven Security & Fraud Detection
====================================================
Multi-Modal Fraud Detection Engine

Combines:
  1. Behavioral biometrics (typing rhythm, accelerometer, touch pressure)
  2. Deepfake audio detection (acoustic artifact analysis)
  3. Screen content analysis (visual AI via Azure OpenAI)

Runs continuously in background — zero friction for the user.

Author: Ajaykarthi B S | Register No: 111725109004
"""

import numpy as np
import time
import logging
import hashlib
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger("aiot.security.fraud")


class ThreatLevel(Enum):
    SAFE       = "safe"
    SUSPICIOUS = "suspicious"
    HIGH_RISK  = "high_risk"
    CONFIRMED  = "confirmed_threat"


@dataclass
class ThreatAssessment:
    threat_level: ThreatLevel
    confidence: float
    threat_type: Optional[str]
    action_taken: str
    evidence: Dict


class BehavioralBiometricAnalyzer:
    """
    Continuous identity verification through behavioral patterns.

    IoT sensors (accelerometer, touchscreen, gyroscope) provide
    a continuous stream of micro-behavioral data — unique to each user
    like a digital fingerprint.

    No passwords. No friction. Always-on verification.
    """

    FEATURE_WINDOW = 50   # Number of touch events per analysis window

    def __init__(self, user_id: str):
        self.user_id = user_id
        self._baseline: Optional[np.ndarray] = None
        self._touch_buffer: List[Dict] = []
        logger.info(f"[Biometric] Analyzer initialized for user: {user_id}")

    def enroll(self, touch_events: List[Dict]):
        """
        Enroll user by establishing behavioral baseline.
        Called during initial setup (requires ~100 touch events).
        """
        features = self._extract_features(touch_events)
        self._baseline = features
        logger.info(f"[Biometric] ✅ User {self.user_id} enrolled | Baseline: {features.shape}")

    def verify(self, touch_events: List[Dict]) -> Tuple[float, bool]:
        """
        Verify current user matches enrolled baseline.

        Returns: (anomaly_score, is_legitimate_user)
        """
        if self._baseline is None:
            raise RuntimeError("User not enrolled. Call enroll() first.")

        current = self._extract_features(touch_events)
        # Cosine similarity between baseline and current behavior
        similarity = self._cosine_similarity(self._baseline, current)
        anomaly_score = 1.0 - similarity
        is_legit = anomaly_score < 0.25   # Threshold: <25% deviation

        logger.debug(
            f"[Biometric] User={self.user_id} | similarity={similarity:.3f} | "
            f"anomaly={anomaly_score:.3f} | legit={is_legit}"
        )
        return anomaly_score, is_legit

    def _extract_features(self, events: List[Dict]) -> np.ndarray:
        """
        Extract behavioral feature vector from touch events.

        Features:
          - Inter-keystroke timing (mean, std, min, max)
          - Touch pressure distribution (mean, std)
          - Swipe velocity patterns
          - Device orientation during typing (gyroscope)
        """
        if not events:
            return np.zeros(16)

        timings   = [e.get("duration_ms", 0) for e in events]
        pressures = [e.get("pressure", 0.5) for e in events]
        velocities = [e.get("velocity", 0.0) for e in events]

        features = np.array([
            np.mean(timings), np.std(timings), np.min(timings) if timings else 0, np.max(timings) if timings else 0,
            np.mean(pressures), np.std(pressures),
            np.mean(velocities), np.std(velocities),
            np.percentile(timings, 25) if timings else 0,
            np.percentile(timings, 75) if timings else 0,
            np.median(timings) if timings else 0,
            np.percentile(pressures, 10) if pressures else 0,
            np.percentile(pressures, 90) if pressures else 0,
            len(events),
            np.sum(np.array(timings) < 100),   # Fast keystrokes count
            np.sum(np.array(pressures) > 0.8), # Heavy touches count
        ], dtype=np.float32)
        return features

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two feature vectors."""
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


class DeepfakeAudioDetector:
    """
    Detects AI-generated (deepfake) voices in phone calls.

    Analyzes acoustic artifacts characteristic of neural TTS systems:
      - Unnatural pitch continuity patterns
      - Spectral periodicity inconsistencies
      - Missing micro-variations in formant transitions
    """

    ARTIFACT_THRESHOLD = 0.85

    def analyze_audio_stream(
        self, audio_chunk: np.ndarray, sample_rate: int = 16000
    ) -> Tuple[float, bool]:
        """
        Analyze audio chunk for AI generation artifacts.

        Returns: (deepfake_probability, is_deepfake_detected)
        """
        # Feature extraction
        features = self._extract_acoustic_features(audio_chunk, sample_rate)
        # Classifier inference (simulated)
        deepfake_prob = self._classify_deepfake(features)
        is_deepfake = deepfake_prob >= self.ARTIFACT_THRESHOLD

        if is_deepfake:
            logger.warning(
                f"[Audio] 🚨 Deepfake audio detected! "
                f"probability={deepfake_prob:.3f}"
            )
        return deepfake_prob, is_deepfake

    def _extract_acoustic_features(
        self, audio: np.ndarray, sr: int
    ) -> np.ndarray:
        """Extract spectral and prosodic features from audio."""
        # Simplified: FFT magnitude spectrum
        spectrum = np.abs(np.fft.rfft(audio[:sr]))   # 1-second window
        # Mel-spaced bins (approximated)
        n_mels = 40
        mel_features = np.array([
            np.mean(spectrum[i * len(spectrum) // n_mels:
                             (i+1) * len(spectrum) // n_mels])
            for i in range(n_mels)
        ])
        return mel_features

    def _classify_deepfake(self, features: np.ndarray) -> float:
        """
        Simulated deepfake classifier.
        Production: Fine-tuned transformer model on real vs. TTS audio dataset.
        """
        # Simulate: detect suspiciously uniform spectral distribution
        spectral_variance = np.var(features)
        # Real voices have higher spectral variance than TTS
        if spectral_variance < 0.001:
            return 0.92   # High probability deepfake (suspiciously uniform)
        return float(np.random.uniform(0.05, 0.30))  # Low probability (natural)


class FraudDetectionEngine:
    """
    Unified AIoT security engine combining all detection modalities.

    Orchestrates:
      - Behavioral biometrics (continuous background monitoring)
      - Deepfake audio detection (active call monitoring)
      - Multi-modal threat scoring and response
    """

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.biometric_analyzer = BehavioralBiometricAnalyzer(user_id)
        self.audio_detector = DeepfakeAudioDetector()
        self._threat_log: List[ThreatAssessment] = []

    def assess_threat(
        self,
        touch_events: List[Dict],
        audio_chunk: Optional[np.ndarray] = None,
        call_active: bool = False,
    ) -> ThreatAssessment:
        """
        Perform full multi-modal threat assessment.

        Returns a ThreatAssessment with recommended action.
        """
        evidence = {}
        threat_scores = []

        # 1. Behavioral biometrics
        if self.biometric_analyzer._baseline is not None and touch_events:
            anomaly, is_legit = self.biometric_analyzer.verify(touch_events)
            evidence["behavioral_anomaly"] = round(anomaly, 3)
            evidence["identity_verified"] = is_legit
            if not is_legit:
                threat_scores.append(anomaly * 0.6)  # 60% weight

        # 2. Deepfake audio (only if on call)
        if call_active and audio_chunk is not None:
            deep_prob, is_deep = self.audio_detector.analyze_audio_stream(audio_chunk)
            evidence["deepfake_probability"] = round(deep_prob, 3)
            evidence["deepfake_detected"] = is_deep
            if is_deep:
                threat_scores.append(deep_prob * 0.4)  # 40% weight

        # 3. Composite threat score
        composite = sum(threat_scores) if threat_scores else 0.0

        if composite >= 0.85:
            level = ThreatLevel.CONFIRMED
            action = "LOCKED: All sensitive apps suspended. Alert sent."
        elif composite >= 0.60:
            level = ThreatLevel.HIGH_RISK
            action = "WARNING: MFA challenge triggered. Monitoring elevated."
        elif composite >= 0.30:
            level = ThreatLevel.SUSPICIOUS
            action = "ALERT: User notified. Logging enhanced."
        else:
            level = ThreatLevel.SAFE
            action = "CLEAR: Normal operation continues."

        assessment = ThreatAssessment(
            threat_level=level,
            confidence=round(1.0 - max(0, 0.5 - composite), 2),
            threat_type=self._identify_threat_type(evidence),
            action_taken=action,
            evidence=evidence,
        )
        self._threat_log.append(assessment)
        logger.info(f"[Security] {level.value.upper()} | score={composite:.3f} | {action}")
        return assessment

    def _identify_threat_type(self, evidence: Dict) -> Optional[str]:
        if evidence.get("deepfake_detected"):
            return "AI-generated voice call (deepfake)"
        if not evidence.get("identity_verified", True):
            return "Behavioral biometric mismatch (unauthorized user)"
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 60)
    print("  Case Study C: AI Fraud Detection Demo")
    print("=" * 60)

    engine = FraudDetectionEngine("user_ajaykarthi")

    # Enroll user
    enrollment_events = [
        {"duration_ms": np.random.randint(80, 150), "pressure": np.random.uniform(0.4, 0.7), "velocity": np.random.uniform(0.3, 0.8)}
        for _ in range(60)
    ]
    engine.biometric_analyzer.enroll(enrollment_events)
    print("  ✅ User enrolled\n")

    # Scenario 1: Normal user
    normal_events = [
        {"duration_ms": np.random.randint(85, 145), "pressure": np.random.uniform(0.4, 0.7), "velocity": np.random.uniform(0.3, 0.8)}
        for _ in range(30)
    ]
    result = engine.assess_threat(normal_events)
    print(f"  Scenario 1 (Normal): {result.threat_level.value} → {result.action_taken}\n")

    # Scenario 2: Suspicious deepfake call
    deepfake_audio = np.ones(16000) * 0.5   # Suspiciously uniform signal
    result2 = engine.assess_threat(normal_events, audio_chunk=deepfake_audio, call_active=True)
    print(f"  Scenario 2 (Deepfake Call): {result2.threat_level.value} → {result2.action_taken}")
    print(f"    Evidence: {result2.evidence}")
