"""
Case Study A — Autonomous Drone Delivery
========================================
Obstacle Detection & Avoidance Module

Uses computer vision (YOLO-based) to detect and classify objects
in the drone's flight path in real-time.

Sensor Inputs: LiDAR + Camera + Ultrasonic
Output: Obstacle class, confidence, avoidance vector

Author: Ajaykarthi B S | Register No: 111725109004
"""

import numpy as np
import time
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger("aiot.drone.obstacle")


class ObstacleClass(Enum):
    CLEAR        = "clear"
    POWER_LINE   = "power_line"
    BIRD         = "bird"
    AIRCRAFT     = "aircraft"
    BUILDING     = "building"
    TREE         = "tree"
    HUMAN        = "human"
    UNKNOWN      = "unknown"


@dataclass
class Obstacle:
    obstacle_class: ObstacleClass
    confidence: float        # 0.0 – 1.0
    distance_m: float        # metres
    bearing_deg: float       # degrees from drone heading
    lidar_confirmed: bool    # cross-validated by LiDAR
    avoidance_vector: Tuple[float, float, float]  # (dx, dy, dz) in metres


class DroneObstacleDetector:
    """
    Real-time multi-sensor obstacle detection for autonomous drone navigation.

    Fuses data from:
    - High-resolution camera  → computer vision (YOLO-style model)
    - LiDAR                   → precise distance measurement
    - Ultrasonic sensors       → close-range proximity (<5m)

    Runs as Edge AI on drone's onboard processor (TinyML).
    """

    DANGER_ZONE_M = 15.0    # Trigger avoidance if obstacle within 15m
    CONFIDENCE_THRESHOLD = 0.75

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.detection_log: List[Dict] = []
        self._frame_count = 0
        logger.info("[Drone] Obstacle Detector initialized (edge mode)")

    def process_frame(
        self,
        camera_frame: np.ndarray,
        lidar_point_cloud: np.ndarray,
        ultrasonic_distances: List[float],
    ) -> List[Obstacle]:
        """
        Process multi-sensor frame and detect obstacles.

        Args:
            camera_frame:         RGB image (H, W, 3)
            lidar_point_cloud:    Point cloud array (N, 3) — x, y, z
            ultrasonic_distances: Distances from 4 ultrasonic sensors (metres)

        Returns:
            List of detected Obstacle objects
        """
        self._frame_count += 1
        obstacles = []

        # 1. Camera-based detection (simulated YOLO inference)
        camera_detections = self._run_vision_model(camera_frame)

        # 2. LiDAR cross-validation
        for det in camera_detections:
            lidar_dist = self._query_lidar(det["bbox"], lidar_point_cloud)
            obs = Obstacle(
                obstacle_class=ObstacleClass(det["class"]),
                confidence=det["confidence"],
                distance_m=lidar_dist if lidar_dist else det["est_distance_m"],
                bearing_deg=det["bearing_deg"],
                lidar_confirmed=lidar_dist is not None,
                avoidance_vector=self._compute_avoidance_vector(
                    det["bearing_deg"], lidar_dist or det["est_distance_m"]
                ),
            )
            obstacles.append(obs)

        # 3. Ultrasonic close-range check
        for i, dist in enumerate(ultrasonic_distances):
            if dist < 5.0:
                obstacles.append(Obstacle(
                    obstacle_class=ObstacleClass.UNKNOWN,
                    confidence=1.0,
                    distance_m=dist,
                    bearing_deg=i * 90.0,
                    lidar_confirmed=False,
                    avoidance_vector=self._compute_avoidance_vector(i * 90.0, dist),
                ))

        self._log_detections(obstacles)
        return obstacles

    def _run_vision_model(self, frame: np.ndarray) -> List[Dict]:
        """Simulated YOLO-style computer vision inference."""
        import random
        classes = ["clear", "power_line", "bird", "aircraft", "tree"]
        n_detections = random.randint(0, 3)
        detections = []
        for _ in range(n_detections):
            cls = random.choice(classes)
            if cls == "clear":
                continue
            detections.append({
                "class": cls,
                "confidence": round(random.uniform(0.6, 0.98), 2),
                "est_distance_m": round(random.uniform(5.0, 80.0), 1),
                "bearing_deg": round(random.uniform(-45, 45), 1),
                "bbox": [100, 100, 200, 200],
            })
        return [d for d in detections if d["confidence"] >= self.CONFIDENCE_THRESHOLD]

    def _query_lidar(
        self, bbox: List[int], point_cloud: np.ndarray
    ) -> Optional[float]:
        """Extract minimum distance from LiDAR point cloud within camera bbox."""
        if point_cloud is None or len(point_cloud) == 0:
            return None
        # Simplified: return minimum Z-distance in point cloud
        return float(np.min(point_cloud[:, 2])) if len(point_cloud) > 0 else None

    def _compute_avoidance_vector(self, bearing_deg: float, dist_m: float) -> Tuple:
        """Compute 3D avoidance vector to steer around obstacle."""
        angle_rad = np.deg2rad(bearing_deg)
        # Manoeuvre: climb 10m and bank opposite to bearing
        dx = -np.sin(angle_rad) * 5.0
        dy = -np.cos(angle_rad) * 5.0
        dz = 10.0  # Climb
        return (round(dx, 2), round(dy, 2), round(dz, 2))

    def _log_detections(self, obstacles: List[Obstacle]):
        """Log detection events for telemetry stream."""
        for obs in obstacles:
            if obs.distance_m < self.DANGER_ZONE_M:
                logger.warning(
                    f"[Drone] ⚠️  OBSTACLE: {obs.obstacle_class.value} | "
                    f"dist={obs.distance_m}m | conf={obs.confidence:.2f} | "
                    f"avoid={obs.avoidance_vector}"
                )


class SwarmCoordinator:
    """
    Cloud-based AI coordinator for drone fleet management.

    Aggregates telemetry from all drones and applies swarm intelligence
    to optimize routes and propagate hazard alerts across the fleet.
    """

    def __init__(self):
        self.fleet: Dict[str, Dict] = {}
        self.hazard_zones: List[Dict] = []
        logger.info("[Swarm] Fleet coordinator initialized")

    def register_drone(self, drone_id: str, position: Tuple[float, float, float]):
        self.fleet[drone_id] = {"position": position, "status": "active", "route": []}
        logger.info(f"[Swarm] Drone {drone_id} registered at {position}")

    def report_hazard(self, drone_id: str, hazard_type: str,
                      location: Tuple[float, float, float], radius_m: float = 500):
        """
        One drone reports a hazard → all drones in the vicinity are rerouted.
        """
        hazard = {
            "reported_by": drone_id,
            "type": hazard_type,
            "location": location,
            "radius_m": radius_m,
        }
        self.hazard_zones.append(hazard)
        affected = self._reroute_affected_drones(location, radius_m)
        logger.info(
            f"[Swarm] 🌩️  Hazard '{hazard_type}' reported by {drone_id}. "
            f"Rerouted {len(affected)} drones."
        )
        return affected

    def _reroute_affected_drones(
        self, hazard_loc: Tuple, radius_m: float
    ) -> List[str]:
        """Identify and reroute all drones within hazard radius."""
        affected = []
        for drone_id, data in self.fleet.items():
            pos = np.array(data["position"])
            haz = np.array(hazard_loc)
            dist = np.linalg.norm(pos[:2] - haz[:2])
            if dist < radius_m:
                affected.append(drone_id)
                # In production: push new waypoints via MQTT
                self.fleet[drone_id]["status"] = "rerouting"
        return affected


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 60)
    print("  Case Study A: Drone Obstacle Detection Demo")
    print("=" * 60)

    detector = DroneObstacleDetector()
    coordinator = SwarmCoordinator()

    # Register fleet
    for i in range(5):
        coordinator.register_drone(f"DRONE-{i:03d}", (i*100.0, i*50.0, 100.0))

    print("\n  --- Running obstacle detection (3 frames) ---")
    for frame_no in range(3):
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        dummy_lidar = np.random.rand(1000, 3) * 100
        dummy_ultrasonic = [20.0, 18.0, 25.0, 30.0]

        obstacles = detector.process_frame(dummy_frame, dummy_lidar, dummy_ultrasonic)
        print(f"\n  Frame {frame_no+1}: {len(obstacles)} obstacle(s) detected")
        for obs in obstacles:
            print(f"    → {obs.obstacle_class.value} @ {obs.distance_m}m | avoid: {obs.avoidance_vector}")

    print("\n  --- Swarm Hazard Alert ---")
    affected = coordinator.report_hazard("DRONE-002", "weather_anomaly", (150.0, 80.0, 100.0))
    print(f"  Affected drones rerouted: {affected}")
