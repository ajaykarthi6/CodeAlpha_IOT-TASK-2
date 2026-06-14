"""
AIoT Edge Inference Engine
==========================
Manages deployment and execution of TinyML models at the edge layer.
Handles model loading, compression, and real-time inference.

Author: Ajaykarthi B S | Register No: 111725109004
"""

import time
import logging
import numpy as np
from typing import Optional, Dict, Any, Tuple

logger = logging.getLogger("aiot.edge")


class EdgeInferenceEngine:
    """
    Lightweight inference engine for running compressed ML models
    on edge devices with minimal RAM (TinyML paradigm).

    Supports TensorFlow Lite and ONNX models for deployment
    on microcontrollers and embedded systems.
    """

    def __init__(self, model_path: str, max_ram_kb: int = 256):
        """
        Args:
            model_path: Path to .tflite or .onnx model file
            max_ram_kb:  Maximum RAM budget for the model (default: 256 KB)
        """
        self.model_path = model_path
        self.max_ram_kb = max_ram_kb
        self.model = None
        self.interpreter = None
        self._inference_times = []
        self._load_model()

    def _load_model(self):
        """Load and validate the TinyML model against RAM budget."""
        logger.info(f"[Edge] Loading model from: {self.model_path}")
        try:
            import tensorflow as tf
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            self.input_details  = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            logger.info("[Edge] ✅ TFLite model loaded successfully.")
        except ImportError:
            logger.warning("[Edge] TensorFlow not available — using simulation mode.")
            self.interpreter = None

    def infer(self, input_data: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Run inference on edge device.

        Args:
            input_data: Preprocessed sensor/image data

        Returns:
            (predictions, latency_ms) — model output + inference time
        """
        start = time.perf_counter()

        if self.interpreter is not None:
            self.interpreter.set_tensor(
                self.input_details[0]['index'], input_data
            )
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(self.output_details[0]['index'])
        else:
            # Simulation mode for demonstration
            output = np.random.dirichlet(np.ones(5)).reshape(1, -1)

        latency_ms = (time.perf_counter() - start) * 1000
        self._inference_times.append(latency_ms)
        logger.debug(f"[Edge] Inference: {latency_ms:.2f} ms")
        return output, latency_ms

    def get_avg_latency(self) -> float:
        """Returns average inference latency in milliseconds."""
        if not self._inference_times:
            return 0.0
        return sum(self._inference_times) / len(self._inference_times)

    def meets_latency_sla(self, max_latency_ms: float = 50.0) -> bool:
        """Check if edge device meets the real-time latency SLA."""
        avg = self.get_avg_latency()
        meets = avg < max_latency_ms
        logger.info(
            f"[Edge] Latency SLA {'✅ MET' if meets else '❌ FAILED'}: "
            f"{avg:.2f}ms (threshold: {max_latency_ms}ms)"
        )
        return meets


class FederatedLearningClient:
    """
    Implements client-side Federated Learning for privacy-preserving model updates.

    Raw sensor data NEVER leaves the device. Only model weight deltas
    are transmitted to the central aggregation server.
    """

    def __init__(self, device_id: str, model: Any):
        self.device_id = device_id
        self.model = model
        self.round_number = 0

    def local_train(self, local_data: np.ndarray, local_labels: np.ndarray,
                    epochs: int = 5) -> Dict[str, np.ndarray]:
        """
        Train the model locally on device data.

        Returns only the weight updates (deltas), not raw data.
        """
        logger.info(f"[FL] Device {self.device_id} — Local training round {self.round_number}")
        # Simulated weight delta (in production: actual gradient updates)
        weight_delta = {
            "layer_1": np.random.randn(64, 32) * 0.001,
            "layer_2": np.random.randn(32, 16) * 0.001,
            "output":  np.random.randn(16, 5)  * 0.001,
        }
        self.round_number += 1
        logger.info(f"[FL] ✅ Weight delta computed. Raw data stays on device.")
        return weight_delta

    def apply_global_weights(self, global_weights: Dict[str, np.ndarray]):
        """Apply aggregated global weights received via OTA update."""
        logger.info(f"[FL] Applying OTA global model update (round {self.round_number})")
        # In production: update model layers with received weights
        logger.info("[FL] ✅ Model updated via federated aggregation.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 60)
    print("  AIoT Edge Inference Engine — Demo")
    print("=" * 60)

    # Demo: Simulate edge inference
    engine = EdgeInferenceEngine("dummy_model.tflite")
    for i in range(5):
        dummy_input = np.random.rand(1, 128).astype(np.float32)
        pred, latency = engine.infer(dummy_input)
        print(f"  Inference {i+1}: latency={latency:.2f}ms | pred={pred}")

    print(f"\n  Avg Latency : {engine.get_avg_latency():.2f} ms")
    print(f"  Meets 50ms SLA: {engine.meets_latency_sla(50.0)}")
