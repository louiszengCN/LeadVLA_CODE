from __future__ import annotations

import os

import cv2
import numpy as np


COLORS = {
    "reference": (255, 180, 40),
    "expert": (40, 220, 255),
    "policy": (220, 90, 220),
    "robot": (230, 130, 30),
    "follower": (40, 120, 255),
    "target": (80, 230, 120),
    "distractor": (220, 90, 220),
    "goal": (230, 230, 230),
}

BBOX_CONTRACT_VERSION = "half_open_xyxy_v1"


def _text(image, text, xy, color=(230, 230, 230), scale=0.48, thickness=1):
    cv2.putText(
        image, str(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def _boxed_label(
    image,
    text,
    xy=(10, 10),
    *,
    scale=0.6,
    thickness=1,
    padding=7,
):
    text = str(text)
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = (int(xy[0]), int(xy[1]))
    x1 = min(image.shape[1], x + width + 2 * padding)
    y1 = min(image.shape[0], y + height + baseline + 2 * padding)
    cv2.rectangle(image, (x, y), (x1, y1), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (x + padding, y + padding + height),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _project_world(points_xyz: np.ndarray, camera_actor, intrinsic: np.ndarray):
    if len(points_xyz) == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=bool)
    world_to_camera = np.asarray(
        camera_actor.get_transform().get_inverse_matrix(), dtype=np.float64
    )
    homogeneous = np.concatenate([points_xyz, np.ones((len(points_xyz), 1))], axis=1)
    carla_camera = (world_to_camera @ homogeneous.T).T[:, :3]
    camera = np.stack([carla_camera[:, 1], -carla_camera[:, 2], carla_camera[:, 0]], axis=1)
    finite = np.all(np.isfinite(camera), axis=1)
    valid = finite & (camera[:, 2] > 0.05)
    pixels = np.zeros_like(camera)
    pixels[finite] = (intrinsic @ camera[finite].T).T
    pixels[finite, :2] /= np.maximum(pixels[finite, 2:3], 1e-6)
    valid &= np.all(np.isfinite(pixels), axis=1)
    return np.rint(pixels[:, :2]).astype(np.int32), valid


def draw_world_polyline(image, poses, z_m, camera_actor, intrinsic, color):
    xyz = np.column_stack([poses[:, :2], np.full(len(poses), z_m)])
    pixels, valid = _project_world(xyz, camera_actor, intrinsic)
    h, w = image.shape[:2]
    for p0, p1, ok0, ok1 in zip(pixels[:-1], pixels[1:], valid[:-1], valid[1:]):
        if (
            ok0
            and ok1
            and -w <= p0[0] < 2 * w
            and -h <= p0[1] < 2 * h
            and -w <= p1[0] < 2 * w
            and -h <= p1[1] < 2 * h
        ):
            cv2.line(image, tuple(p0), tuple(p1), color, 3, cv2.LINE_AA)


def _points_bbox_observation(points, camera_actor, intrinsic, image_shape, source):
    pixels, valid = _project_world(points, camera_actor, intrinsic)
    h, w = image_shape[:2]
    observation = {
        "source": source,
        "bbox_contract_version": BBOX_CONTRACT_VERSION,
        "visible": False,
        "in_front": bool(valid.sum() >= 2),
        "in_fov": False,
        "bbox_xyxy": None,
        "bbox_area_px": 0,
        "bbox_visible_ratio": 0.0,
        "occluded": False,
        "loss_cause_gt": "out_of_fov",
    }
    if valid.sum() < 2:
        return observation
    selected = pixels[valid]
    x0, y0 = selected.min(axis=0)
    x1, y1 = selected.max(axis=0) + 1
    full_area = max(0, int(x1 - x0)) * max(0, int(y1 - y0))
    clipped_x0, clipped_x1 = np.clip([x0, x1], 0, w)
    clipped_y0, clipped_y1 = np.clip([y0, y1], 0, h)
    clipped_area = max(0, int(clipped_x1 - clipped_x0)) * max(0, int(clipped_y1 - clipped_y0))
    visible_ratio = float(clipped_area / max(full_area, 1))
    visible = clipped_area > 0
    observation.update(
        {
            "visible": visible,
            "in_fov": visible,
            "bbox_xyxy": (
                [int(clipped_x0), int(clipped_y0), int(clipped_x1), int(clipped_y1)]
                if visible
                else None
            ),
            "bbox_area_px": clipped_area,
            "bbox_visible_ratio": visible_ratio,
            "loss_cause_gt": "visible" if visible else "out_of_fov",
        }
    )
    return observation


def actor_bbox_observation(actor, camera_actor, intrinsic, image_shape):
    vertices = actor.bounding_box.get_world_vertices(actor.get_transform())
    points = np.asarray([[v.x, v.y, v.z] for v in vertices], dtype=np.float64)
    observation = _points_bbox_observation(
        points,
        camera_actor,
        intrinsic,
        image_shape,
        "projected_3d_bbox_v1",
    )
    if observation["visible"] or not actor.type_id.startswith("walker."):
        return observation

    transform = actor.get_transform()
    bbox = actor.bounding_box
    radius = float(np.clip(max(bbox.extent.x, bbox.extent.y), 0.18, 0.45))
    height = float(np.clip(2.0 * bbox.extent.z, 1.2, 2.2))
    ground_z = float(transform.location.z + bbox.location.z - bbox.extent.z)
    fallback_points = np.asarray(
        [
            [transform.location.x + dx, transform.location.y + dy, ground_z + dz]
            for dx in (-radius, radius)
            for dy in (-radius, radius)
            for dz in (0.0, height)
        ],
        dtype=np.float64,
    )
    fallback = _points_bbox_observation(
        fallback_points,
        camera_actor,
        intrinsic,
        image_shape,
        "projected_upright_walker_bbox_fallback_v1",
    )
    return fallback if fallback["visible"] else observation


def draw_actor_bbox(image, actor, camera_actor, intrinsic, color, label=None):
    observation = actor_bbox_observation(actor, camera_actor, intrinsic, image.shape)
    if not observation["visible"]:
        return False
    x0, y0, x1, y1 = observation["bbox_xyxy"]
    cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), color, 2)
    if label:
        _text(image, label, (x0, max(18, y0 - 5)), color, 0.48, 1)
    return True


class DebugRenderer:
    def __init__(self, video_path, fps: float, display: bool, map_grid, world_min, resolution):
        self.layout = os.environ.get("LEADINFRA_DEBUG_LAYOUT", "collection").strip().lower()
        if self.layout not in {"collection", "paper_quad"}:
            raise ValueError(f"unsupported debug layout {self.layout!r}")
        self.width = 1280
        self.panel_height = 480 if self.layout == "paper_quad" else 470
        self.height = 960 if self.layout == "paper_quad" else 1080
        self.display = display
        self.map_grid = map_grid
        self.world_min = np.asarray(world_min)
        self.resolution = float(resolution)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(video_path), fourcc, fps, (self.width, self.height))
        if not self.writer.isOpened():
            raise RuntimeError(f"cannot open debug video {video_path}")

    def _bev(
        self,
        route_xy,
        robot_pose,
        follower_pose,
        expert_global,
        target_point,
        distractor_poses=(),
        policy_global=None,
    ):
        panel_width = self.width // 2
        panel_height = self.panel_height
        panel = np.full((panel_height, panel_width, 3), 20, dtype=np.uint8)
        center = robot_pose[:2]
        span = 8.0

        def pix(xy):
            xy = np.asarray(xy)
            u = panel_width / 2 + (xy[..., 0] - center[0]) * (panel_width / (2 * span))
            v = panel_height / 2 - (xy[..., 1] - center[1]) * (panel_height / (2 * span))
            return np.rint(np.stack([u, v], axis=-1)).astype(np.int32)

        route_px = pix(route_xy)
        cv2.polylines(panel, [route_px], False, COLORS["reference"], 2, cv2.LINE_AA)
        cv2.polylines(panel, [pix(expert_global)], False, COLORS["expert"], 3, cv2.LINE_AA)
        if policy_global is not None:
            cv2.polylines(panel, [pix(policy_global)], False, COLORS["policy"], 3, cv2.LINE_AA)
        cv2.circle(panel, tuple(pix(robot_pose[:2])), 8, COLORS["robot"], -1)
        cv2.circle(panel, tuple(pix(follower_pose[:2])), 8, COLORS["target"], -1)
        for pose in distractor_poses:
            cv2.circle(panel, tuple(pix(pose[:2])), 8, COLORS["distractor"], -1)
        if self.layout == "collection":
            cv2.circle(panel, tuple(pix(target_point)), 8, COLORS["goal"], 2)
        if self.layout == "paper_quad":
            _boxed_label(panel, "GLOBAL ROUTE EXECUTION", scale=0.7, thickness=2)
        else:
            _text(panel, "LOCAL BEV", (12, 24), scale=0.55)
        return panel

    def render(
        self,
        capture,
        context,
        camera_actors,
        intrinsics,
        follower_actor,
        distractor_actors=(),
    ):
        front = cv2.resize(capture["front_rgb"], (640, 480))
        back = cv2.resize(capture["back_rgb"], (640, 480))
        if self.layout == "collection":
            draw_world_polyline(
                front,
                context["reference_global"],
                context["ground_z"] + 0.08,
                camera_actors["front"],
                intrinsics["front"],
                COLORS["reference"],
            )
            draw_world_polyline(
                front,
                context["expert_global"],
                context["ground_z"] + 0.12,
                camera_actors["front"],
                intrinsics["front"],
                COLORS["expert"],
            )
            if context.get("policy_global") is not None:
                draw_world_polyline(
                    front,
                    context["policy_global"],
                    context["ground_z"] + 0.16,
                    camera_actors["front"],
                    intrinsics["front"],
                    COLORS["policy"],
                )
            visible = draw_actor_bbox(
                back,
                follower_actor,
                camera_actors["back"],
                intrinsics["back"],
                COLORS["target"],
                "TARGET",
            )
            distractor_visible = [
                draw_actor_bbox(
                    back,
                    actor,
                    camera_actors["back"],
                    intrinsics["back"],
                    COLORS["distractor"],
                    f"DISTRACTOR {index + 1}",
                )
                for index, actor in enumerate(distractor_actors)
            ]
        else:
            dynamic_switch = context.get("policy_id") == "dynamic_target_switch"
            active_slot = str(context.get("active_target_slot", "A"))
            distractor_slot = "B" if active_slot == "A" else "A"
            target_observation = actor_bbox_observation(
                follower_actor,
                camera_actors["back"],
                intrinsics["back"],
                back.shape,
            )
            visible = target_observation["visible"]
            distractor_visible = [
                actor_bbox_observation(
                    actor,
                    camera_actors["back"],
                    intrinsics["back"],
                    back.shape,
                )["visible"]
                for actor in distractor_actors
            ]
            benchmark_multi = context.get("policy_id") in {
                "core_m",
                "easy_m",
                "constrained_m",
            }
            if (
                context.get("policy_id")
                in {
                    "empty_rear_wait_reacquire",
                    "target_absent_distractor_visible",
                }
                or dynamic_switch
                or benchmark_multi
            ):
                draw_actor_bbox(
                    back,
                    follower_actor,
                    camera_actors["back"],
                    intrinsics["back"],
                    COLORS["target"],
                    f"TARGET {active_slot}" if dynamic_switch else "TARGET",
                )
            if dynamic_switch or benchmark_multi:
                for actor in distractor_actors:
                    draw_actor_bbox(
                        back,
                        actor,
                        camera_actors["back"],
                        intrinsics["back"],
                        COLORS["distractor"],
                        (f"DISTRACTOR {distractor_slot}" if dynamic_switch else "DISTRACTOR"),
                    )
            if dynamic_switch:
                time_since_switch = context.get("time_since_target_switch_s")
                if time_since_switch is not None and time_since_switch < 0.6:
                    _boxed_label(
                        back,
                        f"TARGET {distractor_slot} -> TARGET {active_slot}",
                        xy=(300, 10),
                        scale=0.55,
                        thickness=2,
                    )
        context["follower_visible"] = visible
        context["target_visible"] = visible
        context["distractor_visible"] = distractor_visible
        if self.layout == "paper_quad":
            _boxed_label(front, "FRONT RGB", scale=0.72, thickness=2)
            _boxed_label(back, "REAR RGB", scale=0.72, thickness=2)
        else:
            path_legend = "blue=path yellow=expert"
            if context.get("policy_global") is not None:
                path_legend += " magenta=model"
            _text(front, f"FRONT RGB | {path_legend}", (8, 22), (80, 255, 120), 0.5)
            _text(
                back,
                f"REAR RGB | target={int(visible)} control={int(context.get('target_control_visible', visible))} "
                f"distractors={sum(distractor_visible)}/{len(distractor_visible)}",
                (8, 22),
                (80, 255, 120),
                0.5,
            )
        top = np.concatenate([front, back], axis=1)
        strip = None
        if self.layout == "collection":
            strip = np.full((130, self.width, 3), (12, 16, 20), dtype=np.uint8)
            _text(strip, f"prompt: {context['prompt']}", (10, 24), (240, 240, 240), 0.52)
            _text(
                strip, f"coord input: {context['coord_text']}", (10, 50), COLORS["reference"], 0.45
            )
        if "task_phase" in context:
            status = (
                f"phase={context['task_phase']} setup_complete={int(context['setup_complete'])} "
                f"continuous_transition=1 | distance={context['gap']:.2f}m "
                f"bearing={context['bearing_deg']:+.1f}deg"
            )
            if "active_target_slot" in context:
                switch_event = " COMMITTED" if context.get("instruction_switch_event") else ""
                status += (
                    f" | target={context['active_target_slot']} "
                    f"rev={context.get('instruction_revision', 0)} "
                    f"switch={context.get('target_switch_gate_state', 'disabled')}"
                    f"{switch_event}"
                )
            if context.get("static_planner_state"):
                clearance = context.get("static_clearance_m", {}).get("robot")
                clearance_text = "n/a" if clearance is None else f"{clearance:.2f}m"
                obstacle_index = context.get("static_obstacle_index")
                obstacle_text = (
                    context["static_planner_state"]
                    if obstacle_index is None
                    else f"#{obstacle_index}:{context['static_planner_state']}"
                )
                status += f" | obstacle={obstacle_text} clearance={clearance_text}"
            if "reaction_state" in context:
                distractor_speed = context.get("distractor_speeds", [])
                crowd_speed = (
                    "" if not distractor_speed else f"/distractor={distractor_speed[0]:.2f}m/s "
                )
                control = (
                    f"policy={context.get('policy_id', 'canonical')} reaction={context['reaction_state']} "
                    f"observe={context.get('target_observation_state', 'TRACKED')} "
                    f"missing={context.get('target_missing_duration_s', 0.0):.1f}s/"
                    f"{context.get('robot_blind_travel_m', 0.0):.2f}m "
                    f"follower={context['behavior']} "
                    f"baseline/drift={context['distance_baseline']:.2f}/{context['distance_drift']:+.2f}m "
                    f"scale={context['scale_target']:.2f}/{context['scale_executed']:.2f} | "
                    f"v_robot/target={context['robot_speed']:.2f}/{context['follower_speed']:.2f}m/s "
                    f"{crowd_speed}"
                    f"frame={context['frame']} sync={context['sync_ok']}"
                )
                if context.get("policy_scale_pred") is not None:
                    freshness = "new" if context.get("policy_fresh_prediction") else "hold"
                    control = (
                        f"model scale={context['policy_scale_pred']:.2f}/"
                        f"{context['policy_scale_executed']:.2f} "
                        f"latency={context['policy_latency_ms']:.0f}ms {freshness} | " + control
                    )
            else:
                control = (
                    f"physics=ON robot_speed={context['robot_speed']:.2f}m/s "
                    f"follower_speed={context['follower_speed']:.2f}m/s | frame={context['frame']} "
                    f"sync={context['sync_ok']} calibration={context['calibration_status']}"
                )
        else:
            status = f"CoT={context['cot_class']} | follower={context['behavior']}  gap={context['gap']:.2f}m  rel_y={context['relative_pose'][1]:+.2f}m"
            control = f"scale target/executed={context['scale_target']:.2f}/{context['scale_executed']:.2f} | frame={context['frame']} sync={context['sync_ok']} | calibration={context['calibration_status']}"
        if strip is not None:
            _text(strip, status, (10, 78), (100, 220, 255), 0.5)
            _text(strip, control, (10, 106), (180, 220, 180), 0.48)
        target_point = context.get("target_robot", context.get("target_follower"))
        bev = self._bev(
            context["route_xy"],
            context["robot_pose"],
            context["follower_pose"],
            context["expert_global"],
            target_point,
            context.get("distractor_poses", ()),
            context.get("policy_global"),
        )
        third = capture.get("third_rgb")
        if third is None:
            third = np.full((self.panel_height, self.width // 2, 3), 20, dtype=np.uint8)
            _text(
                third,
                "THIRD-PERSON VIEW NOT ATTACHED",
                (30, self.panel_height // 2),
                scale=0.6,
            )
        else:
            third = cv2.resize(third, (self.width // 2, self.panel_height))
            if self.layout == "paper_quad":
                _boxed_label(third, "THIRD-PERSON RGB", scale=0.72, thickness=2)
            else:
                _text(
                    third,
                    "THIRD-PERSON RGB (debug only)",
                    (10, 24),
                    (80, 255, 120),
                    0.52,
                )
        bottom = np.concatenate([bev, third], axis=1)
        if self.layout == "paper_quad":
            case_name = str(context.get("policy_id", "")).replace("_", " ").upper()
            legend_top = self.panel_height - 132
            legend_overlay = bev.copy()
            cv2.rectangle(
                legend_overlay,
                (8, legend_top),
                (self.width // 2 - 8, self.panel_height - 8),
                (0, 0, 0),
                -1,
            )
            cv2.addWeighted(legend_overlay, 0.72, bev, 0.28, 0.0, bev)
            _text(
                bev,
                f"CASE: {case_name}",
                (18, legend_top + 27),
                (255, 255, 255),
                0.65,
                2,
            )
            if str(context.get("policy_id", "")).startswith("formation_"):
                metric_text = (
                    f"TARGET DISTANCE: {context['gap']:.2f} m   |   "
                    f"TARGET BEARING: {context['bearing_deg']:+.1f} deg"
                )
            elif context.get("policy_id") == "dynamic_target_switch":
                metric_text = (
                    f"ACTIVE TARGET: {context.get('active_target_slot', 'A')}   |   "
                    f"ROBOT: {context['robot_speed']:.2f} m/s   |   "
                    f"TARGET: {context['follower_speed']:.2f} m/s"
                )
            else:
                metric_text = (
                    f"ROBOT SPEED: {context['robot_speed']:.2f} m/s   |   "
                    f"FOLLOWER SPEED: {context['follower_speed']:.2f} m/s"
                )
            _text(
                bev,
                metric_text,
                (18, legend_top + 53),
                (255, 255, 255),
                0.57,
                2,
            )
            cv2.line(
                bev,
                (18, legend_top + 75),
                (52, legend_top + 75),
                COLORS["reference"],
                4,
                cv2.LINE_AA,
            )
            _text(bev, "GLOBAL ROUTE", (62, legend_top + 84), scale=0.52)
            cv2.line(
                bev,
                (220, legend_top + 75),
                (254, legend_top + 75),
                COLORS["expert"],
                4,
                cv2.LINE_AA,
            )
            _text(bev, "EXPERT EXECUTION", (264, legend_top + 84), scale=0.52)
            cv2.circle(bev, (28, legend_top + 105), 7, COLORS["robot"], -1)
            _text(bev, "ROBOT", (45, legend_top + 112), scale=0.52)
            cv2.circle(bev, (220, legend_top + 105), 7, COLORS["target"], -1)
            target_legend = "TARGET FOLLOWER"
            if context.get("policy_id") == "dynamic_target_switch":
                target_legend = f"TARGET {context.get('active_target_slot', 'A')}"
            _text(bev, target_legend, (237, legend_top + 112), scale=0.52)
            if context.get("distractor_poses"):
                cv2.circle(
                    bev,
                    (440, legend_top + 105),
                    7,
                    COLORS["distractor"],
                    -1,
                )
                distractor_legend = "DISTRACTOR"
                if context.get("policy_id") == "dynamic_target_switch":
                    distractor_legend = (
                        "DISTRACTOR B"
                        if context.get("active_target_slot", "A") == "A"
                        else "DISTRACTOR A"
                    )
                _text(bev, distractor_legend, (457, legend_top + 112), scale=0.52)
            bottom = np.concatenate([bev, third], axis=1)
            frame = np.concatenate([top, bottom], axis=0)
        else:
            frame = np.concatenate([top, strip, bottom], axis=0)
        self.writer.write(frame)
        if self.display:
            cv2.imshow("LeadVLA v3 collection debug", frame)
            if cv2.waitKey(1) == 27:
                return False
        return True

    def close(self):
        self.writer.release()
        if self.display:
            cv2.destroyAllWindows()
