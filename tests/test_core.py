"""
AIoT Intelligent Systems — Unit Tests
Author: Ajaykarthi B S | Register No: 111725109004
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest


# ─── Edge Inference Engine Tests ────────────────────────────────────────────
class TestEdgeInferenceEngine:
    def test_simulated_inference_returns_output(self):
        from src.core.edge.edge_inference_engine import EdgeInferenceEngine
        engine = EdgeInferenceEngine("nonexistent.tflite")
        dummy = np.random.rand(1, 128).astype(np.float32)
        pred, latency = engine.infer(dummy)
        assert pred is not None
        assert latency > 0

    def test_latency_tracking(self):
        from src.core.edge.edge_inference_engine import EdgeInferenceEngine
        engine = EdgeInferenceEngine("nonexistent.tflite")
        for _ in range(10):
            engine.infer(np.random.rand(1, 128).astype(np.float32))
        assert engine.get_avg_latency() > 0


# ─── BCG Processor Tests ─────────────────────────────────────────────────────
class TestBCGProcessor:
    def test_process_window_returns_metrics(self):
        from src.smart_sleep.models.bcg_processor import BCGSignalProcessor
        proc = BCGSignalProcessor()
        sr, ws = 256, 30
        t = np.linspace(0, ws, sr * ws)
        signal = 0.5 * np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(sr*ws)
        metrics = proc.process_window(signal)
        assert metrics.heart_rate_bpm > 0
        assert metrics.respiratory_rate_bpm > 0
        assert metrics.sleep_stage is not None

    def test_sleep_summary_after_windows(self):
        from src.smart_sleep.models.bcg_processor import BCGSignalProcessor
        proc = BCGSignalProcessor()
        n = 256 * 30
        for _ in range(3):
            sig = np.random.randn(n)
            proc.process_window(sig)
        summary = proc.get_sleep_summary()
        assert summary["total_windows"] == 3


# ─── Fraud Detector Tests ─────────────────────────────────────────────────────
class TestFraudDetector:
    def _make_events(self, n=30):
        return [
            {"duration_ms": np.random.randint(80, 150),
             "pressure": np.random.uniform(0.4, 0.7),
             "velocity": np.random.uniform(0.3, 0.8)}
            for _ in range(n)
        ]

    def test_enrollment_and_verification(self):
        from src.security_fraud.models.fraud_detector import BehavioralBiometricAnalyzer
        analyzer = BehavioralBiometricAnalyzer("test_user")
        analyzer.enroll(self._make_events(60))
        score, is_legit = analyzer.verify(self._make_events(30))
        assert 0 <= score <= 1

    def test_deepfake_uniform_signal_detected(self):
        from src.security_fraud.models.fraud_detector import DeepfakeAudioDetector
        detector = DeepfakeAudioDetector()
        uniform_audio = np.ones(16000) * 0.5
        prob, is_deep = detector.analyze_audio_stream(uniform_audio)
        assert is_deep is True
        assert prob >= 0.85

    def test_threat_assessment_returns_level(self):
        from src.security_fraud.models.fraud_detector import FraudDetectionEngine
        engine = FraudDetectionEngine("user_test")
        engine.biometric_analyzer.enroll(self._make_events(60))
        result = engine.assess_threat(self._make_events(30))
        assert result.threat_level is not None
        assert result.action_taken != ""
