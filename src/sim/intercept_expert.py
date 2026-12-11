"""Analytical Predictive Interception Expert for Dynamic Semantic Grasping.

Uses ground-truth target object position and velocity from the simulator to generate
clean, smooth, high-success demonstrations across slow, fast, and accelerating trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .dynamic_grasp_env import EE_HIGH, EE_LOW, DynamicSemanticGraspEnv


@dataclass
class ExpertConfig:
    z_hover: float = 0.120
    z_lift: float = 0.24
    max_xy_vel: float = 2.8           # Max Cartesian target lead speed (m/s)
    descend_vel_z: float = 0.95       # Smooth descent speed (m/s)
    lift_vel_z: float = 0.90          # Smooth lift speed (m/s)
    approach_xy_tol: float = 0.048    # Switch from APPROACH -> DESCEND
    grasp_xy_tol: float = 0.030       # Switch from DESCEND -> GRASP
    grasp_z_tol: float = 0.016
    grasp_hold_s: float = 0.18        # Seconds to firmly pinch before lifting
    ff_lead_descend_s: float = 0.045  # Feed-forward lead time compensating IK lag during descent
    ff_lead_grasp_s: float = 0.025    # Gentle feed-forward while fingers close


class InterceptExpertPolicy:
    """4-phase frequency-invariant predictive interception controller."""

    def __init__(self, cfg: ExpertConfig | None = None) -> None:
        self.cfg = cfg or ExpertConfig()
        self.phase = "APPROACH"
        self.grasp_elapsed_s = 0.0

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.grasp_elapsed_s = 0.0

    def act(self, env: DynamicSemanticGraspEnv) -> Tuple[np.ndarray, str]:
        dt = float(env.dt_ctrl)
        ee_pos = env.get_ee_pos()
        target_name = env.target_obj_name
        obj_pos, obj_vel = env.get_object_pos_vel(target_name)
        half_h = env.obj_half_heights[target_name]
        is_ramp = bool(getattr(env, "ramp_3d_mode", False))

        obj_xy = obj_pos[:2]
        vel_xy = obj_vel[:2]
        ee_xy = ee_pos[:2]

        # Account for 1 control step + IK settling time
        lead_desc = self.cfg.ff_lead_descend_s + 0.5 * dt
        pred_short_xy = obj_xy + vel_xy * lead_desc
        err_xy = float(np.linalg.norm(ee_xy - obj_xy))
        err_pred_xy = float(np.linalg.norm(ee_xy - pred_short_xy))

        if is_ramp:
            # True 3D non-planar z(t) prediction along gravity-accelerated inclined ramp
            pred_z_desc = float(obj_pos[2] + obj_vel[2] * lead_desc)
            z_grasp = max(0.020, pred_z_desc - 0.004)
            z_hover_dyn = min(float(EE_HIGH[2]) - 0.02, max(0.11, float(obj_pos[2]) + 0.058))
            z_lift_dyn = min(float(EE_HIGH[2]) - 0.01, max(self.cfg.z_lift, env.ramp_surface_z(float(ee_xy[1])) + 0.16))
        else:
            z_grasp = max(0.018, half_h * 0.85)
            z_hover_dyn = self.cfg.z_hover
            z_lift_dyn = self.cfg.z_lift

        if self.phase == "APPROACH":
            lead_t = float(np.clip(err_xy / 0.85, 0.06, 0.30))
            cmd_xy = obj_xy + vel_xy * lead_t
            cmd_z = z_hover_dyn
            gripper = 1.0

            in_workspace = (EE_LOW[1] + 0.04 <= obj_xy[1] <= EE_HIGH[1] - 0.04)
            x_aligned = (not is_ramp) or (abs(ee_xy[0] - obj_xy[0]) < 0.014)
            if min(err_xy, err_pred_xy) < self.cfg.approach_xy_tol and in_workspace and x_aligned:
                self.phase = "DESCEND"

        elif self.phase == "DESCEND":
            cmd_xy = obj_xy + vel_xy * lead_desc
            dz_rate = 1.50 if is_ramp else self.cfg.descend_vel_z
            cmd_z = max(z_grasp, ee_pos[2] - dz_rate * dt)
            gripper = 1.0

            if err_xy > 0.080:
                self.phase = "APPROACH"
                cmd_z = z_hover_dyn
            elif (ee_pos[2] <= z_grasp + self.cfg.grasp_z_tol) and (err_xy < self.cfg.grasp_xy_tol):
                self.phase = "GRASP"
                self.grasp_elapsed_s = 0.0

        elif self.phase == "GRASP":
            cmd_xy = obj_xy + vel_xy * self.cfg.ff_lead_grasp_s
            cmd_z = max(0.020, float(obj_pos[2] + obj_vel[2] * self.cfg.ff_lead_grasp_s) - 0.004) if is_ramp else z_grasp
            gripper = 0.0
            self.grasp_elapsed_s += dt
            if self.grasp_elapsed_s >= self.cfg.grasp_hold_s:
                self.phase = "LIFT"

        else:  # LIFT
            cmd_xy = ee_xy.copy()
            cmd_z = min(z_lift_dyn, ee_pos[2] + self.cfg.lift_vel_z * dt)
            gripper = 0.0

        # Smooth XY step bounding scaled to dt (with reasonable minimum step for fast tracking)
        max_step = max(0.08, self.cfg.max_xy_vel * dt)
        delta_xy = cmd_xy - ee_xy
        dnorm = float(np.linalg.norm(delta_xy))
        if dnorm > max_step:
            cmd_xy = ee_xy + delta_xy * (max_step / dnorm)

        cmd_pos = np.clip(
            np.array([cmd_xy[0], cmd_xy[1], cmd_z], dtype=np.float64),
            EE_LOW,
            EE_HIGH,
        )
        action = np.array([cmd_pos[0], cmd_pos[1], cmd_pos[2], gripper], dtype=np.float32)
        return action, self.phase
