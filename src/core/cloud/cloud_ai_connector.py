"""
AIoT Cloud AI Connector
========================
Manages communication with cloud AI services (Azure AI / AWS).
Handles model training triggers, OTA updates, and aggregated analytics.

Author: Ajaykarthi B S | Register No: 111725109004
"""

import json
import logging
import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

logger = logging.getLogger("aiot.cloud")


@dataclass
class OTAUpdate:
    model_id: str
    version: str
    target_device_type: str   # 'drone' | 'mattress' | 'phone'
    model_size_kb: float
    checksum: str
    priority: str             # 'critical' | 'normal' | 'low'


class CloudAIConnector:
    """
    Interface layer between AIoT edge devices and cloud AI services.

    Responsibilities:
      1. Receive aggregated data for model re-training
      2. Push OTA model updates to edge devices
      3. Run heavy inference tasks requiring full cloud GPUs
      4. Coordinate federated learning rounds
    """

    def __init__(self, endpoint: str, api_key: str = ""):
        self.endpoint = endpoint
        self.api_key = api_key
        self._pending_ota: List[OTAUpdate] = []
        self._telemetry_buffer: List[Dict] = []
        logger.info(f"[Cloud] Connector initialized → {endpoint}")

    def submit_telemetry_batch(self, records: List[Dict]) -> str:
        """
        Upload batch of edge telemetry for cloud processing and model improvement.
        Returns batch job ID.
        """
        batch_id = f"BATCH-{int(time.time())}"
        self._telemetry_buffer.extend(records)
        logger.info(f"[Cloud] Submitted {len(records)} records | job={batch_id}")
        return batch_id

    def request_model_update(self, device_type: str, current_version: str) -> Optional[OTAUpdate]:
        """
        Check if a newer model is available for the given device type.
        Returns OTAUpdate if available, None if already up-to-date.
        """
        # Simulated: in production calls Azure Model Registry REST API
        logger.info(f"[Cloud] Checking model update: type={device_type} current_v={current_version}")
        simulated_latest = "v2.1.0"
        if current_version < simulated_latest:
            update = OTAUpdate(
                model_id=f"{device_type}-model",
                version=simulated_latest,
                target_device_type=device_type,
                model_size_kb=128.5,
                checksum="sha256:abc123def456",
                priority="normal",
            )
            logger.info(f"[Cloud] ✅ Update available: {update.version}")
            return update
        logger.info("[Cloud] Device is up-to-date.")
        return None

    def aggregate_federated_weights(self, weight_updates: List[Dict]) -> Dict:
        """
        FedAvg aggregation: average weight deltas from all participating devices.
        Returns the global model weights to push back to devices.
        """
        import numpy as np
        logger.info(f"[Cloud-FL] Aggregating {len(weight_updates)} device updates")
        if not weight_updates:
            return {}
        # FedAvg: simple mean of weight matrices
        global_weights = {}
        for key in weight_updates[0].keys():
            stacked = np.stack([np.array(u[key]) for u in weight_updates])
            global_weights[key] = stacked.mean(axis=0).tolist()
        logger.info("[Cloud-FL] ✅ Global model aggregated via FedAvg")
        return global_weights

    def get_fleet_analytics(self) -> Dict:
        """Return aggregated analytics across all device types."""
        return {
            "total_records_processed": len(self._telemetry_buffer),
            "pending_ota_updates": len(self._pending_ota),
            "endpoint": self.endpoint,
            "status": "operational",
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 60)
    print("  AIoT Cloud AI Connector — Demo")
    print("=" * 60)

    connector = CloudAIConnector("https://aiot-hub.azure-devices.net")

    # Simulate OTA check
    update = connector.request_model_update("drone", "v1.9.0")
    if update:
        print(f"\n  OTA Update available: {update.version} | size: {update.model_size_kb} KB")

    # Simulate Federated Learning aggregation
    import numpy as np
    device_updates = [
        {"layer_1": np.random.randn(64, 32).tolist(), "output": np.random.randn(32, 5).tolist()}
        for _ in range(5)
    ]
    global_model = connector.aggregate_federated_weights(device_updates)
    print(f"\n  Federated weights aggregated: {list(global_model.keys())}")
    print(f"\n  Analytics: {json.dumps(connector.get_fleet_analytics(), indent=2)}")
