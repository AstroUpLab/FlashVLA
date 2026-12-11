"""MuJoCo Dynamic Semantic Grasping Environment with Synchronized RGB + Event Camera.

Features:
- 7-DoF Franka Panda + Franka Hand (kinematically aligned with Franka Research 3 + Franka Hand).
- Multiple semantically distinct objects moving across a tabletop conveyor with controllable
  velocity, trajectory type (linear / curved+accelerating), exposure blur, and lighting.
- High-FPS sub-step rendering (250-500 Hz) driving a physically-grounded RGB (motion-blurred)
  and Prophesee EVK4-style Event Camera (spatio-temporal voxel grid + time surface).
- Supports both co-located (DAVIS-style) and stereo-offset (RGB + EVK4 rig) camera placement.
- Fast 500 Hz damped least-squares Jacobian IK inner loop accepting 4-DoF top-down Cartesian
  commands [x, y, z, gripper] while recording full 7-DoF joint + EE state.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import yaml

from .event_camera import EventSensorConfig, PhysicalCameraPair, RGBSensorConfig

# Neutral top-down home joint configuration for Franka Panda / FR3 (fingers straddling world X)
PANDA_HOME_QPOS = np.array([0.0, -0.45, 0.0, -2.25, 0.0, 1.80, -0.785398], dtype=np.float64)

# Workspace bounds for safe EE Cartesian control
EE_LOW = np.array([0.30, -0.44, 0.015], dtype=np.float64)
EE_HIGH = np.array([0.66, 0.44, 0.38], dtype=np.float64)


def _find_panda_xml() -> Path:
    """Locate franka_emika_panda/panda.xml from local assets or installed mujoco_menagerie."""
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "assets" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml",
    ]
    try:
        import mujoco_menagerie  # type: ignore

        if hasattr(mujoco_menagerie, "get"):
            robot = mujoco_menagerie.get("franka_emika_panda")
            if hasattr(robot, "xml"):
                candidates.insert(0, Path(robot.xml("panda")))
            elif hasattr(robot, "path"):
                p = robot.path() if callable(robot.path) else robot.path
                candidates.insert(0, Path(p) / "panda.xml")
        pkg_dir = Path(mujoco_menagerie.__file__).resolve().parent
        candidates.append(pkg_dir / "franka_emika_panda" / "panda.xml")
    except Exception:
        pass

    try:
        from robot_descriptions import panda_mj_description  # type: ignore

        candidates.append(Path(panda_mj_description.MJCF_PATH))
    except Exception:
        pass

    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find franka_emika_panda/panda.xml. Please install mujoco-menagerie or clone "
        "google-deepmind/mujoco_menagerie into assets/mujoco_menagerie."
    )


def _lookat_xyaxes(cam_pos: np.ndarray, lookat: np.ndarray) -> np.ndarray:
    """Compute MuJoCo camera xyaxes [rx, ry, rz, ux, uy, uz] from position and target."""
    forward = lookat - cam_pos
    forward = forward / (np.linalg.norm(forward) + 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(forward, world_up)) > 0.98:
        world_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / (np.linalg.norm(right) + 1e-12)
    up = np.cross(right, forward)
    up = up / (np.linalg.norm(up) + 1e-12)
    return np.concatenate([right, up])


def _rotation_error(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """3D orientation error vector in world frame rotating R_cur toward R_des."""
    R_err = R_des @ R_cur.T
    return 0.5 * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )


@dataclass
class ObjectMotionSpec:
    name: str
    prompt: str
    half_height: float
    speed: float
    direction: float  # +1.0 (left -> right) or -1.0 (right -> left)
    trajectory: str  # "linear" or "curved_accel"
    vx_bias: float
    phase: float

    def target_vel_xy(self, t: float) -> np.ndarray:
        if self.trajectory == "curved_accel":
            vy = self.direction * self.speed * (0.75 + 0.35 * np.sin(2.4 * t + self.phase))
            vx = self.vx_bias + 0.08 * np.cos(1.8 * t + self.phase)
            return np.array([vx, vy], dtype=np.float64)
        return np.array([self.vx_bias, self.direction * self.speed], dtype=np.float64)


class DynamicSemanticGraspEnv:
    """MuJoCo tabletop dynamic grasping environment with synchronized RGB & Event streams."""

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        tier: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        if config_dict is not None:
            self.cfg = config_dict
        else:
            if config_path is None:
                config_path = Path(__file__).resolve().parents[2] / "configs" / "sim_dynamic_grasp.yaml"
            with open(config_path, "r", encoding="utf-8") as f:
                self.cfg = yaml.safe_load(f)

        self.rng = np.random.default_rng(seed)
        self.tier = tier

        sim_cfg = self.cfg["sim"]
        self.control_hz = int(sim_cfg["control_hz"])
        self.rgb_hz = int(sim_cfg.get("rgb_hz", self.control_hz))
        self.rgb_update_interval = max(1, int(round(self.control_hz / self.rgb_hz)))
        self.physics_hz = int(sim_cfg["physics_hz"])
        self.subframe_hz = int(sim_cfg["subframe_hz"])
        self.max_steps = int(sim_cfg["max_episode_steps"])
        self.img_w = int(sim_cfg["image_width"])
        self.img_h = int(sim_cfg["image_height"])

        self.dt_phys = 1.0 / self.physics_hz
        self.dt_ctrl = 1.0 / self.control_hz
        self.phys_per_ctrl = int(round(self.physics_hz / self.control_hz))
        self.phys_per_subframe = max(1, int(round(self.physics_hz / self.subframe_hz)))
        # Rolling subframe buffer so RGB shutter exposure (e.g. 32 ms) works accurately even at 50 Hz (20 ms step)
        self._rgb_sub_buf: deque = deque(maxlen=max(32, int(round(0.05 * self.subframe_hz)) + 4))
        self._rgb_time_buf: deque = deque(maxlen=max(32, int(round(0.05 * self.subframe_hz)) + 4))
        self._last_rgb_frame: Optional[np.ndarray] = None
        self._last_rgb_clean: Optional[np.ndarray] = None

        # Track D: Optional 3D Non-Planar Gravity-Accelerated Inclined Ramp mode
        self.ramp_3d_mode: bool = bool(self.cfg["task"].get("ramp_3d_mode", False))
        self.ramp_angle_rad: float = float(np.deg2rad(self.cfg["task"].get("ramp_angle_deg", 10.0)))
        self.ramp_z_center: float = float(self.cfg["task"].get("ramp_z_center", 0.115))
        self.ramp_friction: float = float(self.cfg["task"].get("ramp_friction", 0.13))

        # Build MuJoCo model using MjSpec on top of official Franka Panda XML
        self.model, self.data = self._build_scene()
        self.model.opt.timestep = self.dt_phys

        # Headless EGL renderer
        if "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"
        self.renderer = mujoco.Renderer(self.model, height=self.img_h, width=self.img_w)

        # Cache IDs
        self.arm_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)
        ]
        self.arm_qpos_adr = np.array([self.model.jnt_qposadr[jid] for jid in self.arm_joint_ids])
        self.arm_dof_adr = np.array([self.model.jnt_dofadr[jid] for jid in self.arm_joint_ids])

        self.finger_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
        ]
        self.finger_qpos_adr = np.array([self.model.jnt_qposadr[jid] for jid in self.finger_joint_ids])

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.rgb_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "rgb_cam")
        self.event_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "event_cam")

        stereo_offset = np.array(self.cfg["cameras"].get("event_stereo_offset_m", [0.0, 0.0, 0.0]))
        self.separate_event_cam = bool(np.linalg.norm(stereo_offset) > 1e-6)

        # Cache gripper finger geom IDs for grasp contact detection
        left_finger_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        right_finger_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
        self.left_finger_geoms = {
            gid for gid in range(self.model.ngeom) if self.model.geom_bodyid[gid] == left_finger_body
        }
        self.right_finger_geoms = {
            gid for gid in range(self.model.ngeom) if self.model.geom_bodyid[gid] == right_finger_body
        }

        # Object metadata
        self.single_object_mode: bool = bool(self.cfg["task"].get("single_object_mode", False))
        self.motion_semantic_mode: bool = bool(self.cfg["task"].get("motion_semantic_mode", False))
        self.object_specs_cfg: List[Dict[str, Any]] = self.cfg["task"]["objects"]
        self.obj_body_ids: Dict[str, int] = {}
        self.obj_qpos_adr: Dict[str, int] = {}
        self.obj_dof_adr: Dict[str, int] = {}
        self.obj_geom_ids: Dict[str, int] = {}
        self.obj_masses: Dict[str, float] = {}
        self.obj_half_heights: Dict[str, float] = {}
        for obj in self.object_specs_cfg:
            name = obj["name"]
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom")
            self.obj_body_ids[name] = bid
            self.obj_qpos_adr[name] = self.model.jnt_qposadr[jid]
            self.obj_dof_adr[name] = self.model.jnt_dofadr[jid]
            self.obj_geom_ids[name] = gid
            self.obj_masses[name] = float(self.model.body_mass[bid])
            if obj["shape"] == "cylinder":
                self.obj_half_heights[name] = float(obj["size"][1])
            else:
                self.obj_half_heights[name] = float(obj["size"][2])

        # Actuator ranges
        self.ctrl_low = self.model.actuator_ctrlrange[:7, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:7, 1].copy()
        self.gripper_ctrl_min = float(self.model.actuator_ctrlrange[7, 0])
        self.gripper_ctrl_max = float(self.model.actuator_ctrlrange[7, 1])

        # Fixed top-down target orientation for EE:
        # z_hand = [0, 0, -1] (pointing down), y_hand = [1, 0, 0] (fingers straddling conveyor along X
        # so objects moving along Y slide cleanly between the open fingers without colliding!)
        self.R_ee_des = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        self._q_des = PANDA_HOME_QPOS.copy()

        # Physical camera simulator
        rgb_cfg = RGBSensorConfig(**self.cfg["rgb_sensor"])
        ev_cfg = EventSensorConfig(**self.cfg["event_sensor"])
        self.camera_pair = PhysicalCameraPair(
            height=self.img_h,
            width=self.img_w,
            rgb_cfg=rgb_cfg,
            event_cfg=ev_cfg,
            seed=seed,
        )

        # Runtime episode state
        self.step_count = 0
        self.target_obj_name: str = self.object_specs_cfg[0]["name"]
        self.target_prompt: str = self.object_specs_cfg[0]["prompt"]
        self.motion_specs: Dict[str, ObjectMotionSpec] = {}
        self.last_gripper_cmd: float = 1.0
        self._ee_target_pos = np.array([0.46, 0.0, 0.24], dtype=np.float64)

        # Preallocated Jacobian buffers
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

    def _build_scene(self) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        panda_xml = _find_panda_xml()
        spec = mujoco.MjSpec.from_file(str(panda_xml))

        # World visual & lighting
        spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
        spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
        spec.visual.headlight.specular = [0.1, 0.1, 0.1]

        world = spec.worldbody
        world.add_light(
            name="overhead_light",
            pos=[0.6, 0.0, 1.8],
            dir=[0.0, 0.0, -1.0],
            diffuse=[0.80, 0.80, 0.80],
            specular=[0.18, 0.18, 0.18],
            castshadow=False,
        )
        world.add_light(
            name="front_fill_light",
            pos=[1.2, 0.3, 0.9],
            dir=[-0.6, -0.1, -0.5],
            diffuse=[0.35, 0.35, 0.35],
            specular=[0.05, 0.05, 0.05],
            castshadow=False,
        )

        # Floor & dark matte conveyor tabletop (high luminance contrast against colored objects)
        world.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0.0, 0.0, -0.45],
            size=[3.0, 3.0, 0.05],
            rgba=[0.10, 0.11, 0.13, 1.0],
        )
        # Robot pedestal
        world.add_geom(
            name="robot_pedestal",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, -0.225],
            size=[0.18, 0.18, 0.225],
            rgba=[0.14, 0.15, 0.17, 1.0],
        )
        # Dark matte conveyor belt surface (flat 2D for Track A/B, or 3D inclined ramp for Track D)
        if self.ramp_3d_mode:
            th = self.ramp_angle_rad
            # Rotate around +X by -th so -y is elevated and +y descends under real 3D gravity!
            ramp_quat = [float(np.cos(-0.5 * th)), float(np.sin(-0.5 * th)), 0.0, 0.0]
            normal_y, normal_z = float(np.sin(th)), float(np.cos(th))
            half_thick = 0.025
            ramp_pos = [0.50, -half_thick * normal_y, self.ramp_z_center - half_thick * normal_z]
            world.add_geom(
                name="conveyor_table",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=ramp_pos,
                quat=ramp_quat,
                size=[0.26, 0.85, half_thick],
                rgba=[0.06, 0.065, 0.075, 1.0],
                friction=[self.ramp_friction, 0.001, 0.0005],
                priority=1,
                condim=3,
            )
            for side_idx, x_rail in enumerate([0.26, 0.74]):
                rail_pos = [x_rail, 0.004 * normal_y, self.ramp_z_center + 0.004 * normal_z]
                world.add_geom(
                    name=f"conveyor_rail_{side_idx}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=rail_pos,
                    quat=ramp_quat,
                    size=[0.008, 0.85, 0.004],
                    rgba=[0.32, 0.35, 0.40, 1.0],
                    contype=0,
                    conaffinity=0,
                )
        else:
            world.add_geom(
                name="conveyor_table",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.50, 0.0, -0.025],
                size=[0.26, 0.85, 0.025],
                rgba=[0.06, 0.065, 0.075, 1.0],
                friction=[0.02, 0.001, 0.0005],
                priority=1,
                condim=3,
            )
            # Subtle visual lane rails (non-colliding) to indicate conveyor boundaries
            for side_idx, x_rail in enumerate([0.26, 0.74]):
                world.add_geom(
                    name=f"conveyor_rail_{side_idx}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[x_rail, 0.0, 0.004],
                    size=[0.008, 0.85, 0.004],
                    rgba=[0.32, 0.35, 0.40, 1.0],
                    contype=0,
                    conaffinity=0,
                )

        # Attach ee_site on Franka hand (between fingertips)
        hand_body = spec.body("hand") if hasattr(spec, "body") else spec.find_body("hand")
        if hand_body is None:
            raise RuntimeError("Could not locate 'hand' body in Franka Panda MJCF.")
        hand_body.add_site(
            name="ee_site",
            pos=[0.0, 0.0, 0.103],
            size=[0.008, 0.008, 0.008],
            rgba=[1.0, 0.8, 0.0, 0.0],
        )

        # Add graspable semantic objects
        for idx, obj in enumerate(self.cfg["task"]["objects"]):
            name = obj["name"]
            body = world.add_body(name=name, pos=[0.48, -0.25 + 0.25 * idx, 0.03])
            body.add_freejoint(name=f"{name}_joint")
            if obj["shape"] == "cylinder":
                gtype = mujoco.mjtGeom.mjGEOM_CYLINDER
                gsize = [obj["size"][0], obj["size"][1], 0.0]
            else:
                gtype = mujoco.mjtGeom.mjGEOM_BOX
                gsize = list(obj["size"])
            body.add_geom(
                name=f"{name}_geom",
                type=gtype,
                size=gsize,
                rgba=list(obj["color"]),
                mass=0.075,
                friction=[1.4, 0.02, 0.005],
                condim=4,
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                solref=[0.008, 1.0],
            )

        # Add RGB and Event cameras
        cam_cfg = self.cfg["cameras"]
        rgb_pos = np.array(cam_cfg["rgb_pos"], dtype=np.float64)
        lookat = np.array(cam_cfg["rgb_lookat"], dtype=np.float64)
        fovy = float(cam_cfg["fovy"])
        ev_offset = np.array(cam_cfg.get("event_stereo_offset_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        ev_pos = rgb_pos + ev_offset

        world.add_camera(
            name="rgb_cam",
            pos=rgb_pos.tolist(),
            xyaxes=_lookat_xyaxes(rgb_pos, lookat).tolist(),
            fovy=fovy,
        )
        world.add_camera(
            name="event_cam",
            pos=ev_pos.tolist(),
            xyaxes=_lookat_xyaxes(ev_pos, lookat).tolist(),
            fovy=fovy,
        )

        # Remove inherited robot-only keyframes whose qpos length no longer matches added freejoints
        for key in list(spec.keys):
            key.delete()

        model = spec.compile()
        data = mujoco.MjData(model)
        return model, data

    def reset(
        self,
        target_name: Optional[str] = None,
        speed: Optional[float] = None,
        direction: Optional[float] = None,
        trajectory: Optional[str] = None,
        exposure_ms: Optional[float] = None,
        light_scale: Optional[float] = None,
        tier: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset scene, object velocities, sensor parameters, and render initial observation."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        active_tier = tier if tier is not None else self.tier
        tier_cfg = self.cfg["task"]["tiers"].get(active_tier, {}) if active_tier else {}

        # Sensor parameters for this episode
        ep_exposure = float(
            exposure_ms
            if exposure_ms is not None
            else tier_cfg.get("exposure_ms", self.cfg["rgb_sensor"]["exposure_ms"])
        )
        ep_light = float(
            light_scale
            if light_scale is not None
            else tier_cfg.get("light_scale", self.cfg["rgb_sensor"]["light_scale"])
        )
        rgb_cfg = RGBSensorConfig(
            exposure_ms=ep_exposure,
            light_scale=ep_light,
            read_noise_std=float(self.cfg["rgb_sensor"]["read_noise_std"]),
        )
        ev_cfg = EventSensorConfig(**self.cfg["event_sensor"])

        # Motion parameters for this episode
        speed_range = tier_cfg.get("speed_range", [0.10, 0.40])
        ep_speed = (
            float(speed)
            if speed is not None
            else float(self.rng.uniform(speed_range[0], speed_range[1]))
        )
        ep_traj = trajectory if trajectory is not None else tier_cfg.get("trajectory", "linear")
        ep_dir = float(direction) if direction is not None else float(self.rng.choice([-1.0, 1.0]))

        # Pick language-specified target object
        obj_names = [o["name"] for o in self.object_specs_cfg]
        if target_name is None:
            target_idx = int(self.rng.integers(0, len(obj_names)))
            target_name = obj_names[target_idx]
        self.target_obj_name = target_name
        self.target_prompt = next(
            o["prompt"] for o in self.object_specs_cfg if o["name"] == target_name
        )

        # Reset MuJoCo state
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.last_gripper_cmd = 1.0
        self._rgb_sub_buf.clear()
        self._rgb_time_buf.clear()
        self._last_rgb_frame = None
        self._last_rgb_clean = None

        # Place Franka at home pose with gripper open
        self.data.qpos[self.arm_qpos_adr] = PANDA_HOME_QPOS
        self.data.qpos[self.finger_qpos_adr] = 0.04
        self._q_des = PANDA_HOME_QPOS.copy()
        self.data.ctrl[:7] = self._q_des
        self.data.ctrl[7] = self.gripper_ctrl_max

        # Randomize starting positions & motions of objects
        self.motion_specs = {}
        if self.motion_semantic_mode:
            assert len(self.object_specs_cfg) == 2, "motion_semantic_mode expects exactly 2 identical objects"
            subtask = tier_cfg.get("subtask", "mixed")
            if subtask == "mixed":
                subtask = str(self.rng.choice(["speed_compare", "dir_compare"]))

            # Randomly assign the two identical blocks to near vs far X-lanes (no lane shortcut!)
            lanes_x = [
                float(self.rng.uniform(0.39, 0.43)),
                float(self.rng.uniform(0.52, 0.56)),
            ]
            if self.rng.random() < 0.5:
                lanes_x = lanes_x[::-1]

            if subtask == "speed_compare":
                slow_lo, slow_hi = tier_cfg.get("slow_speed_range", [0.14, 0.22])
                fast_lo, fast_hi = tier_cfg.get("fast_speed_range", [0.44, 0.64])
                v_slow = float(self.rng.uniform(slow_lo, slow_hi))
                v_fast = float(self.rng.uniform(fast_lo, fast_hi))
                fast_idx = int(self.rng.integers(0, 2))
                slow_idx = 1 - fast_idx
                ask_fast = bool(self.rng.random() < 0.5)

                chosen_idx = fast_idx if ask_fast else slow_idx
                self.target_obj_name = self.object_specs_cfg[chosen_idx]["name"]
                self.target_prompt = (
                    "catch the faster moving block" if ask_fast else "catch the slower moving block"
                )
                ep_speed = v_fast if ask_fast else v_slow

                for i, obj in enumerate(self.object_specs_cfg):
                    name = obj["name"]
                    half_h = self.obj_half_heights[name]
                    spd_i = v_fast if i == fast_idx else v_slow
                    # Place faster block slightly further upstream so both traverse center cleanly
                    up_i = float(np.clip(0.14 + 0.45 * spd_i, 0.18, 0.44))
                    y0 = float(np.clip(-up_i * ep_dir + self.rng.uniform(-0.03, 0.03), -0.50, 0.50))
                    mspec = ObjectMotionSpec(
                        name=name,
                        prompt=self.target_prompt,
                        half_height=half_h,
                        speed=spd_i,
                        direction=ep_dir,
                        trajectory="linear",
                        vx_bias=0.0,
                        phase=0.0,
                    )
                    self.motion_specs[name] = mspec
                    qadr, dadr = self.obj_qpos_adr[name], self.obj_dof_adr[name]
                    self.data.qpos[qadr : qadr + 3] = [lanes_x[i], y0, half_h + 0.001]
                    self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    v0_xy = mspec.target_vel_xy(0.0)
                    self.data.qvel[dadr : dadr + 3] = [v0_xy[0], v0_xy[1], 0.0]
                    self.data.qvel[dadr + 3 : dadr + 6] = [0.0, 0.0, 0.0]
            else:
                # dir_compare: one block moves right (+y in image/conveyor), the other moves left (-y)
                s_lo, s_hi = tier_cfg.get("speed_range", [0.32, 0.58])
                right_idx = int(self.rng.integers(0, 2))
                ask_right = bool(self.rng.random() < 0.5)
                chosen_idx = right_idx if ask_right else (1 - right_idx)
                self.target_obj_name = self.object_specs_cfg[chosen_idx]["name"]
                # From front camera at +x looking toward origin (-x), camera_right = forward x up = +y!
                # Therefore world +y (+1.0) = screen RIGHT ("moving right"), world -y (-1.0) = screen LEFT ("moving left").
                self.target_prompt = (
                    "grasp the block moving right" if ask_right else "grasp the block moving left"
                )
                speeds_pair = [float(self.rng.uniform(s_lo, s_hi)), float(self.rng.uniform(s_lo, s_hi))]
                ep_speed = speeds_pair[chosen_idx]
                ep_dir = 1.0 if ask_right else -1.0

                for i, obj in enumerate(self.object_specs_cfg):
                    name = obj["name"]
                    half_h = self.obj_half_heights[name]
                    dir_i = 1.0 if i == right_idx else -1.0
                    spd_i = speeds_pair[i]
                    up_i = float(np.clip(0.16 + 0.44 * spd_i, 0.22, 0.44))
                    y0 = float(np.clip(-up_i * dir_i + self.rng.uniform(-0.03, 0.03), -0.50, 0.50))
                    mspec = ObjectMotionSpec(
                        name=name,
                        prompt=self.target_prompt,
                        half_height=half_h,
                        speed=spd_i,
                        direction=dir_i,
                        trajectory="linear",
                        vx_bias=0.0,
                        phase=0.0,
                    )
                    self.motion_specs[name] = mspec
                    qadr, dadr = self.obj_qpos_adr[name], self.obj_dof_adr[name]
                    self.data.qpos[qadr : qadr + 3] = [lanes_x[i], y0, half_h + 0.001]
                    self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    v0_xy = mspec.target_vel_xy(0.0)
                    self.data.qvel[dadr : dadr + 3] = [v0_xy[0], v0_xy[1], 0.0]
                    self.data.qvel[dadr + 3 : dadr + 6] = [0.0, 0.0, 0.0]
        else:
            order = self.rng.permutation(len(obj_names))
            y_offsets = np.linspace(-0.13, 0.13, len(obj_names)) if len(obj_names) > 1 else np.array([0.0])
            upstream_dist = float(np.clip(0.14 + 0.48 * ep_speed, 0.18, 0.46))
            base_y = -upstream_dist * ep_dir

            for rank, obj_idx in enumerate(order):
                obj = self.object_specs_cfg[obj_idx]
                name = obj["name"]
                half_h = self.obj_half_heights[name]
                qadr = self.obj_qpos_adr[name]
                dadr = self.obj_dof_adr[name]

                if self.single_object_mode and name != target_name:
                    self.data.qpos[qadr : qadr + 3] = [-1.5, 2.0 + 0.3 * obj_idx, -0.35]
                    self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    self.data.qvel[dadr : dadr + 6] = 0.0
                    continue

                x0 = float(self.rng.uniform(0.42, 0.54))
                if self.ramp_3d_mode:
                    th = self.ramp_angle_rad
                    ep_dir = 1.0  # Always slides downhill (+y, -z) under real 3D gravity!
                    y0 = float(self.rng.uniform(-0.42, -0.30))
                    z0 = self.ramp_surface_z(y0) + half_h / float(np.cos(th)) + 0.002
                    obj_speed = ep_speed
                    mspec = ObjectMotionSpec(
                        name=name,
                        prompt=obj["prompt"],
                        half_height=half_h,
                        speed=obj_speed,
                        direction=1.0,
                        trajectory="ramp_3d",
                        vx_bias=0.0,
                        phase=0.0,
                    )
                    self.motion_specs[name] = mspec
                    self.data.qpos[qadr : qadr + 3] = [x0, y0, z0]
                    self.data.qpos[qadr + 3 : qadr + 7] = [float(np.cos(-0.5 * th)), float(np.sin(-0.5 * th)), 0.0, 0.0]
                    # 3D tangential initial launch velocity along the inclined ramp
                    self.data.qvel[dadr : dadr + 3] = [
                        0.0,
                        obj_speed * float(np.cos(th)),
                        -obj_speed * float(np.sin(th)),
                    ]
                    self.data.qvel[dadr + 3 : dadr + 6] = [0.0, 0.0, 0.0]
                    continue

                if self.single_object_mode:
                    y0 = float(base_y + self.rng.uniform(-0.04, 0.04))
                else:
                    y0 = float(base_y + y_offsets[rank] + self.rng.uniform(-0.02, 0.02))
                y0 = float(np.clip(y0, -0.52, 0.52))
                z0 = half_h + 0.001

                obj_speed = ep_speed if name == target_name else ep_speed * float(self.rng.uniform(0.85, 1.15))
                vx_bias = float(self.rng.uniform(-0.02, 0.02)) if ep_traj == "linear" else 0.0
                phase = float(self.rng.uniform(0.0, 2.0 * np.pi))

                mspec = ObjectMotionSpec(
                    name=name,
                    prompt=obj["prompt"],
                    half_height=half_h,
                    speed=obj_speed,
                    direction=ep_dir,
                    trajectory=ep_traj,
                    vx_bias=vx_bias,
                    phase=phase,
                )
                self.motion_specs[name] = mspec

                self.data.qpos[qadr : qadr + 3] = [x0, y0, z0]
                self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                v0_xy = mspec.target_vel_xy(0.0)
                self.data.qvel[dadr : dadr + 3] = [v0_xy[0], v0_xy[1], 0.0]
                self.data.qvel[dadr + 3 : dadr + 6] = [0.0, 0.0, 0.0]

        mujoco.mj_forward(self.model, self.data)
        self._ee_target_pos = self.get_ee_pos().copy()

        # Initialize camera reference frame and warm up 1 control step with neutral hold
        # so the very first observation already has physically meaningful initial events!
        init_ev_frame = self._render_cam(self.event_cam_id if self.separate_event_cam else self.rgb_cam_id)
        self.camera_pair.reset(
            init_event_frame_u8=init_ev_frame,
            t0=float(self.data.time),
            rgb_cfg=rgb_cfg,
            event_cfg=ev_cfg,
            seed=int(self.rng.integers(0, 1_000_000)),
        )

        # Render a short 1-step initial observation burst (no arm motion yet)
        init_action = np.array(
            [self._ee_target_pos[0], self._ee_target_pos[1], self._ee_target_pos[2], 1.0],
            dtype=np.float32,
        )
        obs, _, _, _, info = self.step(init_action, count_step=False)
        info["episode_config"] = {
            "target_name": self.target_obj_name,
            "prompt": self.target_prompt,
            "speed": ep_speed,
            "direction": ep_dir,
            "trajectory": ep_traj,
            "exposure_ms": ep_exposure,
            "light_scale": ep_light,
            "tier": active_tier,
        }
        return obs, info

    def _render_cam(self, cam_id: int) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=cam_id)
        return self.renderer.render().copy()

    def ramp_surface_z(self, y: float) -> float:
        if not self.ramp_3d_mode:
            return 0.0
        return float(self.ramp_z_center - y * np.tan(self.ramp_angle_rad))

    def _apply_conveyor_forces(self) -> None:
        """Apply smooth conveyor tangential drive to objects resting on the table & not grasped."""
        self.data.xfrc_applied[:] = 0.0
        if self.ramp_3d_mode:
            # Pure real 3D MuJoCo gravity + Coulomb sliding friction on inclined ramp (ZERO artificial forces!)
            return
        t_now = float(self.data.time)

        # Find which objects are currently touched by either gripper finger
        touched_by_left = set()
        touched_by_right = set()
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            for name, obj_gid in self.obj_geom_ids.items():
                if g1 == obj_gid or g2 == obj_gid:
                    other = g2 if g1 == obj_gid else g1
                    if other in self.left_finger_geoms:
                        touched_by_left.add(name)
                    if other in self.right_finger_geoms:
                        touched_by_right.add(name)

        for name, mspec in self.motion_specs.items():
            bid = self.obj_body_ids[name]
            qadr = self.obj_qpos_adr[name]
            dadr = self.obj_dof_adr[name]
            obj_z = float(self.data.qpos[qadr + 2])
            on_table = obj_z <= (mspec.half_height + 0.015)

            # Release conveyor force if object is lifted or being pinched by closing gripper
            being_pinched = (name in touched_by_left) and (name in touched_by_right)
            closing_contact = (self.last_gripper_cmd < 0.5) and (
                (name in touched_by_left) or (name in touched_by_right)
            )
            if on_table and not being_pinched and not closing_contact:
                v_des = mspec.target_vel_xy(t_now)
                v_cur = self.data.qvel[dadr : dadr + 2]
                mass = self.obj_masses[name]
                force_xy = mass * 120.0 * (v_des - v_cur)
                max_f = 6.0 * mass * 9.81
                fnorm = float(np.linalg.norm(force_xy))
                if fnorm > max_f:
                    force_xy = force_xy * (max_f / fnorm)
                self.data.xfrc_applied[bid, 0] = force_xy[0]
                self.data.xfrc_applied[bid, 1] = force_xy[1]

    def _compute_ik_ctrl(self, target_ee_pos: np.ndarray) -> np.ndarray:
        """Fast velocity-integrated damped least-squares Jacobian IK for 7-DoF Franka arm."""
        ee_pos = self.data.site_xpos[self.ee_site_id]
        ee_mat = self.data.site_xmat[self.ee_site_id].reshape(3, 3)

        pos_err = target_ee_pos - ee_pos
        pos_norm = float(np.linalg.norm(pos_err))
        if pos_norm > 0.15:
            pos_err = pos_err * (0.15 / pos_norm)

        rot_err = _rotation_error(ee_mat, self.R_ee_des)
        # Desired 6D spatial velocity (m/s, rad/s) — tuned for crisp high-speed interception up to 0.70 m/s
        vel_6d = np.concatenate([pos_err * 20.0, rot_err * 8.0])

        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.ee_site_id)
        J = np.vstack([self._jacp[:, self.arm_dof_adr], self._jacr[:, self.arm_dof_adr]])  # (6, 7)

        damping = 0.05
        JJt = J @ J.T + (damping**2) * np.eye(6)
        J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))

        q_cur = self.data.qpos[self.arm_qpos_adr]
        null_proj = np.eye(7) - J_pinv @ J
        qdot = J_pinv @ vel_6d + null_proj @ (2.0 * (PANDA_HOME_QPOS - q_cur))
        qdot = np.clip(qdot, -3.2, 3.2)

        # Integrate persistent joint position target (eliminates steady-state gravity droop & lag)
        self._q_des = np.clip(self._q_des + qdot * self.dt_phys, self.ctrl_low, self.ctrl_high)
        # Keep _q_des softly tethered to actual q_cur so contact collisions don't wind up
        self._q_des = np.clip(self._q_des, q_cur - 0.25, q_cur + 0.25)
        return self._q_des

    def step(
        self,
        action: np.ndarray,
        count_step: bool = True,
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one 4-DoF action [x, y, z, gripper] over one control interval.

        Sub-steps physics at 500 Hz and renders high-FPS subframes (250 Hz) to synthesize
        motion-blurred RGB and physically-consistent event voxel grids.
        """
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (4,), f"Expected 4-DoF action [x, y, z, gripper], got {action.shape}"

        target_pos = np.clip(action[:3], EE_LOW, EE_HIGH)
        gripper_cmd = float(np.clip(action[3], 0.0, 1.0))
        self.last_gripper_cmd = gripper_cmd
        self._ee_target_pos = target_pos.copy()

        gripper_ctrl = self.gripper_ctrl_min + gripper_cmd * (
            self.gripper_ctrl_max - self.gripper_ctrl_min
        )

        rgb_subframes: List[np.ndarray] = []
        ev_subframes: List[np.ndarray] = []
        subframe_times: List[float] = []

        for p_idx in range(self.phys_per_ctrl):
            self._apply_conveyor_forces()
            q_ctrl = self._compute_ik_ctrl(target_pos)
            self.data.ctrl[:7] = q_ctrl
            self.data.ctrl[7] = gripper_ctrl
            mujoco.mj_step(self.model, self.data)

            if (p_idx + 1) % self.phys_per_subframe == 0 or p_idx == self.phys_per_ctrl - 1:
                rgb_subframes.append(self._render_cam(self.rgb_cam_id))
                if self.separate_event_cam:
                    ev_subframes.append(self._render_cam(self.event_cam_id))
                subframe_times.append(float(self.data.time))

        for f_rgb, t_sub in zip(rgb_subframes, subframe_times):
            self._rgb_sub_buf.append(f_rgb)
            self._rgb_time_buf.append(t_sub)

        # Event camera ALWAYS integrates ONLY the fresh control window (true 50 Hz micro-window!)
        ev_sub_arr = np.stack(ev_subframes if self.separate_event_cam else rgb_subframes, axis=0)
        ev_time_arr = np.asarray(subframe_times, dtype=np.float64)
        cam_out = self.camera_pair.step(
            rgb_subframes_u8=np.stack(rgb_subframes, axis=0),
            subframe_times=ev_time_arr,
            event_subframes_u8=ev_sub_arr if self.separate_event_cam else None,
        )

        # Physically accurate RGB exposure integration over rolling buffer at rgb_hz (e.g. 25 Hz)
        update_rgb = (self._last_rgb_frame is None) or (self.step_count % self.rgb_update_interval == 0)
        if update_rgb:
            buf_frames = np.stack(list(self._rgb_sub_buf), axis=0)
            buf_times = np.asarray(list(self._rgb_time_buf), dtype=np.float64)
            t_end = float(buf_times[-1])
            exp_s = max(self.camera_pair.rgb_cfg.exposure_ms / 1000.0, 1e-6)
            exp_mask = buf_times >= (t_end - exp_s - 1e-9)
            if not np.any(exp_mask):
                exp_mask[-1] = True
            sel = buf_frames[exp_mask].astype(np.float32) / 255.0
            lin = np.mean(np.power(sel, 2.2), axis=0) * float(self.camera_pair.rgb_cfg.light_scale)
            if self.camera_pair.rgb_cfg.read_noise_std > 0.0:
                lin = np.clip(
                    lin + self.camera_pair.rng.normal(0.0, self.camera_pair.rgb_cfg.read_noise_std, size=lin.shape).astype(np.float32),
                    0.0,
                    1.0,
                )
            else:
                lin = np.clip(lin, 0.0, 1.0)
            self._last_rgb_frame = np.clip(np.round(np.power(lin, 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
            self._last_rgb_clean = rgb_subframes[-1].copy()

        cam_out["rgb"] = self._last_rgb_frame
        cam_out["rgb_clean_last"] = self._last_rgb_clean

        if count_step:
            self.step_count += 1

        obs = self._get_obs(cam_out)
        eval_info = self._evaluate_state()

        success = bool(eval_info["target_lifted"])
        terminated = success
        truncated = self.step_count >= self.max_steps
        reward = 1.0 if success else 0.0

        info = {
            **eval_info,
            "event_stats": cam_out["event_stats"],
            "sim_time": float(self.data.time),
            "step": self.step_count,
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self, cam_out: Dict[str, Any]) -> Dict[str, Any]:
        ee_pos = self.get_ee_pos()
        qpos = self.data.qpos[self.arm_qpos_adr].copy()
        qvel = self.data.qvel[self.arm_dof_adr].copy()
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.ee_site_id)
        ee_vel = (self._jacp[:, self.arm_dof_adr] @ qvel).copy()
        gripper_width = float(np.sum(self.data.qpos[self.finger_qpos_adr]))  # 0.0 .. 0.08 m
        gripper_norm = np.clip(gripper_width / 0.08, 0.0, 1.0)

        # 7-DoF EE proprioception [ee_pos(3), ee_vel(3), gripper_norm(1)] prevents velocity overshoot!
        ee_state = np.array(
            [ee_pos[0], ee_pos[1], ee_pos[2], ee_vel[0], ee_vel[1], ee_vel[2], gripper_norm],
            dtype=np.float32,
        )
        joint_state = np.concatenate([qpos, [gripper_norm]]).astype(np.float32)

        return {
            "rgb": cam_out["rgb"],                              # (H, W, 3) uint8 (blurred + lighting)
            "rgb_clean": cam_out["rgb_clean_last"],             # (H, W, 3) uint8 (for diagnostics)
            "event_voxel": cam_out["event_voxel"],              # (2*B, H, W) float32
            "event_signed_voxel": cam_out["event_signed_voxel"],# (B, H, W) float32
            "event_time_surface": cam_out["event_time_surface"],# (3, H, W) float32
            "ee_state": ee_state,                               # (4,) float32
            "joint_state": joint_state,                         # (8,) float32
            "joint_vel": qvel.astype(np.float32),               # (7,) float32
            "task": self.target_prompt,
        }

    def get_ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_object_pos_vel(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        qadr = self.obj_qpos_adr[name]
        dadr = self.obj_dof_adr[name]
        pos = self.data.qpos[qadr : qadr + 3].copy()
        vel = self.data.qvel[dadr : dadr + 3].copy()
        return pos, vel

    def _evaluate_state(self) -> Dict[str, Any]:
        ee_pos = self.get_ee_pos()
        target_pos, target_vel = self.get_object_pos_vel(self.target_obj_name)
        ee_to_target = float(np.linalg.norm(ee_pos - target_pos))

        # Check distances to active objects (for semantic grounding diagnostic)
        dists = {}
        lifted_objs = []
        active_names = [self.target_obj_name] if self.single_object_mode else [o["name"] for o in self.object_specs_cfg]
        for name in active_names:
            pos, _ = self.get_object_pos_vel(name)
            dists[name] = float(np.linalg.norm(ee_pos[:2] - pos[:2]))
            lift_thresh = (self.ramp_surface_z(float(pos[1])) + 0.11) if self.ramp_3d_mode else 0.13
            if pos[2] > lift_thresh and float(np.linalg.norm(ee_pos - pos)) < 0.085:
                lifted_objs.append(name)

        closest_obj = min(dists, key=dists.get)
        target_lifted = (self.target_obj_name in lifted_objs) and (len(lifted_objs) == 1)
        wrong_object_lifted = (len(lifted_objs) > 0) and (self.target_obj_name not in lifted_objs)

        # Compute longitudinal error along target motion axis (+ = ahead, - = lagging behind)
        v_xy = target_vel[:2]
        v_norm = float(np.linalg.norm(v_xy))
        if v_norm > 1e-3:
            v_hat = v_xy / v_norm
            longitudinal_err_m = float(np.dot(ee_pos[:2] - target_pos[:2], v_hat))
        else:
            longitudinal_err_m = 0.0

        return {
            "target_name": self.target_obj_name,
            "target_pos": target_pos,
            "target_vel": target_vel,
            "ee_pos": ee_pos,
            "ee_to_target_m": ee_to_target,
            "ee_to_closest_m": float(dists[closest_obj]),
            "longitudinal_err_m": longitudinal_err_m,
            "closest_obj": closest_obj,
            "semantic_aligned": closest_obj == self.target_obj_name,
            "target_lifted": target_lifted,
            "wrong_object_lifted": wrong_object_lifted,
            "lifted_objs": lifted_objs,
        }

    def close(self) -> None:
        self.renderer.close()
