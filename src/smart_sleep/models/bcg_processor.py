"""
Case Study B — Smart Sleep Physiological Monitoring
====================================================
Ballistocardiography (BCG) Signal Processing Module

Processes raw piezoelectric sensor data from a smart mattress to extract:
  - Heart rate (BPM)
  - Respiratory rate (breaths/min)
  - Sleep stage classification (Awake / N1 / N2 / N3 / REM)

Runs at the Edge AI layer to preserve privacy and ensure real-time response.

Author: Ajaykarthi B S | Register No: 111725109004
"""

import numpy as np
import logging
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger("aiot.sleep.bcg")


class SleepStage(Enum):
    AWAKE = "Awake"
    N1    = "N1 (Light Sleep)"
    N2    = "N2 (Deeper Light)"
    N3    = "N3 (Deep / Slow Wave)"
    REM   = "REM (Dream Sleep)"


@dataclass
class SleepMetrics:
    timestamp_sec: float
    heart_rate_bpm: float
    respiratory_rate_bpm: float
    sleep_stage: SleepStage
    movement_intensity: float   # 0.0 (still) – 1.0 (high movement)
    temperature_c: float
    confidence: float


class BCGSignalProcessor:
    """
    Edge AI processor for Ballistocardiography signals from smart mattresses.

    Pipeline:
      Raw piezo data → Band-pass filter → Peak detection
      → Heart rate & respiratory rate → Sleep stage classification
      → Closed-loop environment adjustment
    """

    SAMPLING_RATE_HZ   = 256
    BCG_BAND_HZ        = (0.5, 5.0)    # Cardiac component band
    RESP_BAND_HZ       = (0.15, 0.5)   # Respiratory component band
    WINDOW_SECS        = 30            # 30-second analysis windows

    def __init__(self):
        self._history: List[SleepMetrics] = []
        logger.info("[Sleep] BCG Processor initialized | SR=%dHz | Window=%ds",
                    self.SAMPLING_RATE_HZ, self.WINDOW_SECS)

    def process_window(
        self,
        raw_signal: np.ndarray,
        room_temp_c: float = 22.0,
    ) -> SleepMetrics:
        """
        Process one 30-second BCG window.

        Args:
            raw_signal:   1D numpy array of piezoelectric sensor readings
            room_temp_c:  Current room temperature (for environment state)

        Returns:
            SleepMetrics dataclass with all extracted physiological features
        """
        import time
        # 1. Filter cardiac component (BCG)
        cardiac_signal  = self._bandpass_filter(raw_signal, *self.BCG_BAND_HZ)
        # 2. Filter respiratory component
        resp_signal     = self._bandpass_filter(raw_signal, *self.RESP_BAND_HZ)
        # 3. Extract heart rate
        hr_bpm          = self._estimate_heart_rate(cardiac_signal)
        # 4. Extract respiratory rate
        rr_bpm          = self._estimate_respiratory_rate(resp_signal)
        # 5. Movement intensity (RMS of high-frequency band)
        movement        = self._estimate_movement(raw_signal)
        # 6. Classify sleep stage
        stage, conf     = self._classify_sleep_stage(hr_bpm, rr_bpm, movement)

        metrics = SleepMetrics(
            timestamp_sec=time.time(),
            heart_rate_bpm=round(hr_bpm, 1),
            respiratory_rate_bpm=round(rr_bpm, 1),
            sleep_stage=stage,
            movement_intensity=round(movement, 3),
            temperature_c=room_temp_c,
            confidence=round(conf, 2),
        )
        self._history.append(metrics)
        logger.info(
            f"[Sleep] Stage={stage.value} | HR={hr_bpm:.1f} BPM | "
            f"RR={rr_bpm:.1f} | Movement={movement:.3f} | Conf={conf:.2f}"
        )
        return metrics

    def _bandpass_filter(
        self, signal: np.ndarray, low_hz: float, high_hz: float
    ) -> np.ndarray:
        """Simple FIR band-pass filter using FFT (production uses Wavelet or IIR)."""
        fft_vals = np.fft.fft(signal)
        freqs    = np.fft.fftfreq(len(signal), 1.0 / self.SAMPLING_RATE_HZ)
        mask     = (np.abs(freqs) >= low_hz) & (np.abs(freqs) <= high_hz)
        fft_filtered = fft_vals * mask
        return np.real(np.fft.ifft(fft_filtered))

    def _estimate_heart_rate(self, cardiac_signal: np.ndarray) -> float:
        """Estimate HR from peak-to-peak intervals in cardiac BCG signal."""
        # Simplified: use FFT peak as fundamental frequency
        fft_mag  = np.abs(np.fft.rfft(cardiac_signal))
        freqs    = np.fft.rfftfreq(len(cardiac_signal), 1.0 / self.SAMPLING_RATE_HZ)
        band     = (freqs >= 0.8) & (freqs <= 2.5)   # 48–150 BPM
        if band.any():
            dominant_freq = freqs[band][np.argmax(fft_mag[band])]
            return dominant_freq * 60.0
        return 65.0  # fallback

    def _estimate_respiratory_rate(self, resp_signal: np.ndarray) -> float:
        """Estimate respiratory rate from respiratory BCG band."""
        fft_mag = np.abs(np.fft.rfft(resp_signal))
        freqs   = np.fft.rfftfreq(len(resp_signal), 1.0 / self.SAMPLING_RATE_HZ)
        band    = (freqs >= 0.15) & (freqs <= 0.5)   # 9–30 breaths/min
        if band.any():
            dominant_freq = freqs[band][np.argmax(fft_mag[band])]
            return dominant_freq * 60.0
        return 15.0  # fallback

    def _estimate_movement(self, signal: np.ndarray) -> float:
        """Estimate movement as RMS energy of high-frequency signal."""
        rms = np.sqrt(np.mean(np.square(signal)))
        return float(np.clip(rms / 10.0, 0.0, 1.0))

    def _classify_sleep_stage(
        self, hr: float, rr: float, movement: float
    ) -> Tuple[SleepStage, float]:
        """
        Rule-based + heuristic sleep stage classifier.
        In production: trained 1D-CNN or LSTM on polysomnography datasets.
        """
        if movement > 0.5:
            return SleepStage.AWAKE, 0.90

        if 60 <= hr <= 90 and rr >= 14 and movement < 0.1:
            return SleepStage.REM, 0.82

        if hr < 60 and rr < 12 and movement < 0.05:
            return SleepStage.N3, 0.88

        if hr < 70 and rr < 15:
            return SleepStage.N2, 0.78

        return SleepStage.N1, 0.70

    def get_sleep_summary(self) -> Dict:
        """Return summary statistics for the entire sleep session."""
        if not self._history:
            return {}
        stages = [m.sleep_stage for m in self._history]
        return {
            "total_windows": len(self._history),
            "avg_heart_rate": round(np.mean([m.heart_rate_bpm for m in self._history]), 1),
            "avg_respiratory_rate": round(np.mean([m.respiratory_rate_bpm for m in self._history]), 1),
            "stage_distribution": {
                s.value: stages.count(s) for s in SleepStage
            },
            "rem_detected": SleepStage.REM in stages,
            "deep_sleep_detected": SleepStage.N3 in stages,
        }


class ClosedLoopEnvironmentController:
    """
    Autonomously adjusts bedroom environment based on sleep stage.
    Controls: mattress temperature, ambient lighting, white noise.
    """

    OPTIMAL_TEMP = {
        SleepStage.AWAKE: 22.0,
        SleepStage.N1:    21.0,
        SleepStage.N2:    20.0,
        SleepStage.N3:    19.0,
        SleepStage.REM:   20.5,
    }

    def adjust(self, metrics: SleepMetrics) -> Dict:
        """Compute environment adjustments for current sleep stage."""
        target_temp = self.OPTIMAL_TEMP[metrics.sleep_stage]
        delta_temp  = target_temp - metrics.temperature_c
        actions = {
            "mattress_temp_target_c": target_temp,
            "temp_adjustment_c": round(delta_temp, 1),
            "dim_lights": metrics.sleep_stage != SleepStage.AWAKE,
            "white_noise": metrics.sleep_stage in [SleepStage.N1, SleepStage.N2],
        }
        logger.info(f"[Sleep] Env adjust: {actions}")
        return actions


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 60)
    print("  Case Study B: Smart Sleep BCG Processor Demo")
    print("=" * 60)

    processor = BCGSignalProcessor()
    controller = ClosedLoopEnvironmentController()
    n_samples = BCGSignalProcessor.SAMPLING_RATE_HZ * BCGSignalProcessor.WINDOW_SECS

    for epoch in range(4):
        # Simulate realistic BCG signal: cardiac (1.2 Hz) + resp (0.25 Hz) + noise
        t = np.linspace(0, BCGSignalProcessor.WINDOW_SECS, n_samples)
        cardiac = 0.5 * np.sin(2 * np.pi * 1.2 * t)
        resp    = 0.3 * np.sin(2 * np.pi * 0.25 * t)
        noise   = 0.05 * np.random.randn(n_samples)
        raw_bcg = cardiac + resp + noise

        metrics = processor.process_window(raw_bcg, room_temp_c=22.0)
        actions = controller.adjust(metrics)
        print(f"\n  Epoch {epoch+1}: {metrics.sleep_stage.value} | "
              f"HR={metrics.heart_rate_bpm} | RR={metrics.respiratory_rate_bpm}")
        print(f"  Env action → temp: {actions['mattress_temp_target_c']}°C | "
              f"lights_dim: {actions['dim_lights']}")

    print("\n  Session Summary:")
    import json
    print(json.dumps(processor.get_sleep_summary(), indent=2))
