"""
AIoT MQTT Communication Gateway
================================
Handles real-time bidirectional messaging between IoT devices,
edge nodes, and cloud infrastructure using the MQTT protocol.

Simulates 5G URLLC characteristics for low-latency AIoT pipelines.

Author: Ajaykarthi B S | Register No: 111725109004
"""

import json
import time
import logging
import threading
from typing import Callable, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

logger = logging.getLogger("aiot.mqtt")


@dataclass
class TelemetryPacket:
    """Standard AIoT telemetry data packet."""
    device_id: str
    device_type: str          # 'drone' | 'mattress' | 'phone'
    timestamp: str
    payload: dict
    network_type: str = "5G-URLLC"
    qos: int = 1

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(data: str) -> "TelemetryPacket":
        return TelemetryPacket(**json.loads(data))


class MQTTGateway:
    """
    Simulated MQTT gateway for AIoT telemetry transmission.

    In production: connects to a real MQTT broker (e.g., Azure IoT Hub,
    AWS IoT Core, Eclipse Mosquitto) via paho-mqtt.

    Simulates ultra-low latency as per 5G URLLC spec (<1ms).
    """

    TOPICS = {
        "drone":    "aiot/drone/telemetry",
        "sleep":    "aiot/sleep/biometrics",
        "security": "aiot/security/events",
        "fleet":    "aiot/drone/fleet/commands",
        "ota":      "aiot/system/ota-updates",
    }

    def __init__(self, broker_host: str = "localhost", broker_port: int = 1883):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self._subscribers: Dict[str, list] = {}
        self._message_log = []
        self._connected = False
        self._lock = threading.Lock()
        logger.info(f"[MQTT] Gateway initialized → {broker_host}:{broker_port}")

    def connect(self):
        """Establish connection to MQTT broker."""
        logger.info("[MQTT] Connecting to broker...")
        # In production: paho_client.connect(self.broker_host, self.broker_port)
        self._connected = True
        logger.info("[MQTT] ✅ Connected (simulation mode)")

    def publish(self, topic: str, packet: TelemetryPacket) -> float:
        """
        Publish telemetry packet to a topic.

        Returns simulated network latency in milliseconds.
        """
        if not self._connected:
            raise RuntimeError("Gateway not connected. Call connect() first.")

        payload_json = packet.to_json()
        simulated_latency_ms = self._simulate_5g_latency()

        with self._lock:
            self._message_log.append({
                "topic": topic,
                "timestamp": datetime.utcnow().isoformat(),
                "size_bytes": len(payload_json),
                "latency_ms": simulated_latency_ms,
            })

        # Deliver to local subscribers (simulates broker routing)
        if topic in self._subscribers:
            for callback in self._subscribers[topic]:
                threading.Thread(
                    target=callback, args=(topic, packet), daemon=True
                ).start()

        logger.debug(
            f"[MQTT] PUB → {topic} | {len(payload_json)}B | {simulated_latency_ms:.3f}ms"
        )
        return simulated_latency_ms

    def subscribe(self, topic: str, callback: Callable):
        """Subscribe to a topic with a message handler callback."""
        if topic not in self._subscribers:
            self._subscribers[topic] = []
        self._subscribers[topic].append(callback)
        logger.info(f"[MQTT] SUB ← {topic}")

    def _simulate_5g_latency(self) -> float:
        """Simulate 5G URLLC latency: typically 0.5–1.0 ms."""
        import random
        return round(random.uniform(0.5, 1.2), 3)

    def get_stats(self) -> dict:
        """Return gateway transmission statistics."""
        if not self._message_log:
            return {"total_messages": 0}
        latencies = [m["latency_ms"] for m in self._message_log]
        return {
            "total_messages": len(self._message_log),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
            "max_latency_ms": max(latencies),
            "min_latency_ms": min(latencies),
            "total_bytes": sum(m["size_bytes"] for m in self._message_log),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 60)
    print("  AIoT MQTT Gateway — 5G Simulation Demo")
    print("=" * 60)

    gw = MQTTGateway()
    gw.connect()

    def on_drone_telemetry(topic, packet):
        print(f"  [Subscriber] Received on {topic}: battery={packet.payload.get('battery_pct')}%")

    gw.subscribe(MQTTGateway.TOPICS["drone"], on_drone_telemetry)

    for i in range(5):
        pkt = TelemetryPacket(
            device_id=f"DRONE-{i:03d}",
            device_type="drone",
            timestamp=datetime.utcnow().isoformat(),
            payload={"battery_pct": 100 - i*5, "altitude_m": 50 + i, "speed_kmh": 60},
        )
        latency = gw.publish(MQTTGateway.TOPICS["drone"], pkt)
        print(f"  Published drone telemetry #{i+1} | latency: {latency}ms")
        time.sleep(0.1)

    print(f"\n  Gateway Stats: {json.dumps(gw.get_stats(), indent=2)}")
