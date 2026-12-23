from __future__ import annotations

import math
import queue
import threading
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    width: int
    height: int
    fov_deg: float
    x_m: float
    y_m: float
    z_m: float
    pitch_deg: float
    yaw_deg: float
    calibration_status: str
    roll_deg: float = 0.0

    @property
    def intrinsic(self) -> np.ndarray:
        focal = self.width / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))
        return np.asarray(
            [[focal, 0.0, self.width / 2.0], [0.0, focal, self.height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def as_metadata(self, view_name: str) -> dict:
        return {
            "view_name": view_name,
            "width": self.width,
            "height": self.height,
            "fov_deg": self.fov_deg,
            "intrinsic": self.intrinsic.tolist(),
            "extrinsic_base_to_camera_carla": {
                "translation_m": [self.x_m, self.y_m, self.z_m],
                "rotation_deg": [self.pitch_deg, self.yaw_deg, self.roll_deg],
            },
            "calibration_status": self.calibration_status,
        }


class _FrameQueue:
    def __init__(self):
        self.queue = queue.Queue()

    def callback(self, image):
        self.queue.put(image)

    def get(self, frame: int, timeout_s: float):
        while True:
            image = self.queue.get(timeout=timeout_s)
            if image.frame < frame:
                continue
            if image.frame != frame:
                raise RuntimeError(f"sensor jumped from requested frame {frame} to {image.frame}")
            return image


class _CollisionBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._events = []

    def callback(self, event):
        impulse = event.normal_impulse
        value = {
            "carla_frame": int(event.frame),
            "other_actor_id": int(event.other_actor.id),
            "other_actor_type": str(event.other_actor.type_id),
            "normal_impulse": float(
                math.sqrt(impulse.x * impulse.x + impulse.y * impulse.y + impulse.z * impulse.z)
            ),
        }
        with self._lock:
            self._events.append(value)

    def drain_through(self, frame: int) -> list[dict]:
        with self._lock:
            ready = [event for event in self._events if event["carla_frame"] <= frame]
            self._events = [event for event in self._events if event["carla_frame"] > frame]
        return ready


def decode_rgb(image) -> np.ndarray:
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    return bgra[:, :, :3].copy()


def decode_depth_mm(image) -> np.ndarray:
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    normalized = (
        bgra[:, :, 2].astype(np.float64) + 256.0 * bgra[:, :, 1] + 65536.0 * bgra[:, :, 0]
    ) / 16777215.0
    return np.clip(np.rint(normalized * 1_000_000.0), 0, 65535).astype(np.uint16)


class SensorRig:
    def __init__(
        self,
        world,
        parent,
        carla_module,
        front: CameraSpec,
        back: CameraSpec,
        sensor_tick: float,
        third: CameraSpec | None = None,
    ):
        self.world = world
        self.parent = parent
        self.carla = carla_module
        self.specs = {"front": front, "back": back}
        if third is not None:
            self.specs["third"] = third
        self.actors = {}
        self.queues = {}
        self.collision_buffer = _CollisionBuffer()
        for view, spec in self.specs.items():
            transform = self.carla.Transform(
                self.carla.Location(x=spec.x_m, y=spec.y_m, z=spec.z_m),
                self.carla.Rotation(pitch=spec.pitch_deg, yaw=spec.yaw_deg, roll=spec.roll_deg),
            )
            modalities = (("rgb", "sensor.camera.rgb"),)
            if view != "third":
                modalities += (("depth", "sensor.camera.depth"),)
            for modality, blueprint_id in modalities:
                bp = world.get_blueprint_library().find(blueprint_id)
                bp.set_attribute("image_size_x", str(spec.width))
                bp.set_attribute("image_size_y", str(spec.height))
                bp.set_attribute("fov", str(spec.fov_deg))
                bp.set_attribute("sensor_tick", str(sensor_tick))
                if modality == "rgb" and bp.has_attribute("enable_postprocess_effects"):
                    bp.set_attribute("enable_postprocess_effects", "true")
                actor = world.spawn_actor(bp, transform, attach_to=parent)
                stream = _FrameQueue()
                actor.listen(stream.callback)
                key = f"{view}_{modality}"
                self.actors[key] = actor
                self.queues[key] = stream
        collision_bp = world.get_blueprint_library().find("sensor.other.collision")
        collision_actor = world.spawn_actor(collision_bp, self.carla.Transform(), attach_to=parent)
        collision_actor.listen(self.collision_buffer.callback)
        self.actors["collision"] = collision_actor

    def capture(self, frame: int, timeout_s: float = 5.0) -> dict:
        raw = {}
        for key, stream in self.queues.items():
            try:
                raw[key] = stream.get(frame, timeout_s)
            except queue.Empty as exc:
                raise TimeoutError(f"timed out waiting for {key} at CARLA frame {frame}") from exc
        capture = {
            "front_rgb": decode_rgb(raw["front_rgb"]),
            "back_rgb": decode_rgb(raw["back_rgb"]),
            "front_depth": decode_depth_mm(raw["front_depth"]),
            "back_depth": decode_depth_mm(raw["back_depth"]),
            "sensor_frames": {key: int(value.frame) for key, value in raw.items()},
            "sensor_timestamps": {key: float(value.timestamp) for key, value in raw.items()},
            "collision_events": self.collision_buffer.drain_through(frame),
        }
        if "third_rgb" in raw:
            capture["third_rgb"] = decode_rgb(raw["third_rgb"])
        return capture

    def metadata(self) -> dict:
        return {view: spec.as_metadata(view) for view, spec in self.specs.items()}

    def destroy(self):
        for actor in self.actors.values():
            try:
                actor.stop()
                actor.destroy()
            except RuntimeError:
                pass
        self.actors.clear()
