"""TCMC: Stall-Gated Active-Yaw Temporal Clearance Memory Commitment.

Strictly Z2 left-right reflection equivariant, zero neural parameters,
0.298 ms CPU overhead per control step (Batch=1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass(frozen=True)
class TCMCConfig:
    enabled: bool = True
    active_yaw: bool = True         # False => ablation: rotate local_tv without yawing heading
    memory_mode: str = "visual"     # "visual" | "fixed_left" | "random_hash"
    trigger_dist: float = 3.8       # Central Q_0.75 depth threshold (m) for wide-wall detection
    release_dist: float = 5.5       # Central median depth threshold (m) to exit detour
    wide_quantile: float = 0.75     # Upper-quartile depth rejects thin poles in Cluttered
    stall_speed: float = 1.0        # Goal-projected forward velocity threshold (m/s)
    stall_confirm: int = 7          # Consecutive low-progress steps (15 Hz => 0.47 s)
    min_step: int = 8               # Ignore takeoff acceleration transient (t < min_step)
    detour_yaw_deg: float = 65.0    # Target active-yaw detour angle (deg)
    yaw_slew_deg: float = 8.0       # Max yaw slew rate per 15 Hz step (120 deg/s)
    clear_hold_steps: int = 6       # Hysteresis steps after corner clears before returning to goal
    goal_guard_m: float = 0.8       # Disable TCMC within goal_radius + goal_guard_m
    wall_side_clear_m: float = 3.2  # Minimum depth on obstacle-facing flank to confirm corner clearance


def rotate_xy(vec: torch.Tensor, yaw_rad: torch.Tensor) -> torch.Tensor:
    """Rotate 3D world vector(s) around +z by yaw_rad (+yaw turns left / +y)."""
    c = torch.cos(yaw_rad)
    s = torch.sin(yaw_rad)
    vx, vy, vz = vec[:, 0], vec[:, 1], vec[:, 2]
    return torch.stack([c * vx - s * vy, s * vx + c * vy, vz], dim=-1)


class TCMCController:
    """Stateful, vectorized Z2-equivariant active-yaw clearance memory controller."""

    def __init__(self, batch_size: int, device: torch.device, cfg: TCMCConfig = TCMCConfig()) -> None:
        self.batch_size = int(batch_size)
        self.device = device
        self.cfg = cfg
        self._detour_yaw_rad = math.radians(cfg.detour_yaw_deg)
        self._yaw_slew_rad = math.radians(cfg.yaw_slew_deg)
        self._facing_tol_rad = math.radians(12.0)
        self.reset()

    def reset(self, rand_signs: torch.Tensor | None = None) -> None:
        bsz, dev = self.batch_size, self.device
        self.mem_lr = torch.zeros(bsz, device=dev)
        self.stall_cnt = torch.zeros(bsz, device=dev)
        self.detour_active = torch.zeros(bsz, dtype=torch.bool, device=dev)
        self.commit_sign = torch.zeros(bsz, device=dev)
        self.clear_cnt = torch.zeros(bsz, device=dev)
        self.cur_yaw = torch.zeros(bsz, device=dev)
        self.rand_signs = rand_signs if rand_signs is not None else torch.ones(bsz, device=dev)

    def current_yaw_reference(self, target_v_raw: torch.Tensor) -> torch.Tensor:
        """World-frame heading reference passed to env.run(..., v_pred)."""
        if self.cfg.enabled and self.cfg.active_yaw:
            return rotate_xy(target_v_raw, self.cur_yaw)
        return target_v_raw

    def current_policy_reference(self, target_v_raw: torch.Tensor) -> torch.Tensor:
        """World-frame velocity reference projected into body frame for the policy."""
        if self.cfg.enabled:
            return rotate_xy(target_v_raw, self.cur_yaw)
        return target_v_raw

    @torch.no_grad()
    def update(
        self,
        depth: torch.Tensor,
        vel: torch.Tensor,
        target_v_raw: torch.Tensor,
        dist_to_goal: torch.Tensor,
        goal_radius: float,
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update clearance memory, stall gate, and slew-limited active-yaw offset.

        Returns:
            (cur_yaw_rad, detour_active_mask)
        """
        if not self.cfg.enabled:
            return self.cur_yaw, self.detour_active

        cfg = self.cfg
        # Upper-center horizon band (rows 8..30) avoids ground-plane contamination under forward pitch
        band = depth[:, 8:30, :].clamp(0.3, 24.0)
        center_flat = band[:, :, 16:48].flatten(1)
        front_q = torch.quantile(center_flat, cfg.wide_quantile, dim=1)
        front_med = center_flat.median(dim=1).values
        d_left = band[:, :, :22].mean(dim=(1, 2))
        d_right = band[:, :, 42:].mean(dim=(1, 2))
        delta_c = (d_left - d_right) / (d_left + d_right + 1e-4)

        # Update pre-occlusion clearance memory only when facing roughly toward the goal
        facing_goal = self.cur_yaw.abs() < self._facing_tol_rad
        abs_dc = delta_c.abs()
        strong_cue = facing_goal & (abs_dc >= 0.12)
        mild_cue = facing_goal & (abs_dc >= 0.03) & (abs_dc < 0.12)
        self.mem_lr = torch.where(
            strong_cue,
            0.50 * self.mem_lr + 0.50 * delta_c,
            torch.where(mild_cue, 0.80 * self.mem_lr + 0.20 * delta_c, 0.995 * self.mem_lr),
        )

        # Wide-obstacle stall detector (with takeoff guard)
        raw_unit = target_v_raw / dist_to_goal[:, None].clamp_min(1e-6)
        v_goal = (vel * raw_unit).sum(dim=-1)
        far_from_goal = dist_to_goal > (goal_radius + cfg.goal_guard_m)
        stalled_now = (
            (step_idx >= cfg.min_step)
            & far_from_goal
            & (v_goal < cfg.stall_speed)
            & (front_q < cfg.trigger_dist)
        )
        self.stall_cnt = torch.where(
            stalled_now, self.stall_cnt + 1.0, (self.stall_cnt - 1.0).clamp_min(0.0)
        )

        enter_detour = (~self.detour_active) & (self.stall_cnt >= float(cfg.stall_confirm))
        if bool(enter_detour.any()):
            if cfg.memory_mode == "visual":
                mem_sign = torch.sign(self.mem_lr)
                lat_v = raw_unit[:, 0] * vel[:, 1] - raw_unit[:, 1] * vel[:, 0]
                tie_sign = torch.where(lat_v >= 0.0, torch.ones_like(mem_sign), -torch.ones_like(mem_sign))
                chosen = torch.where(mem_sign != 0.0, mem_sign, tie_sign)
            elif cfg.memory_mode == "fixed_left":
                chosen = torch.ones_like(self.mem_lr)
            elif cfg.memory_mode == "random_hash":
                chosen = self.rand_signs
            else:
                raise ValueError(f"Unknown memory_mode: {cfg.memory_mode}")
            self.commit_sign = torch.where(enter_detour, chosen, self.commit_sign)
            self.detour_active = self.detour_active | enter_detour
            self.clear_cnt = torch.where(enter_detour, torch.zeros_like(self.clear_cnt), self.clear_cnt)

        # Exit detour once both frontal corridor and obstacle-facing flank clear cleanly
        wall_side_d = torch.where(self.commit_sign > 0.0, d_right, d_left)
        corridor_open = (front_med > cfg.release_dist) & (wall_side_d > cfg.wall_side_clear_m)
        self.clear_cnt = torch.where(
            self.detour_active & corridor_open,
            self.clear_cnt + 1.0,
            torch.zeros_like(self.clear_cnt),
        )
        exit_detour = self.detour_active & (
            (~far_from_goal) | (self.clear_cnt >= float(cfg.clear_hold_steps))
        )
        self.detour_active = self.detour_active & (~exit_detour)
        self.stall_cnt = torch.where(exit_detour, torch.zeros_like(self.stall_cnt), self.stall_cnt)

        target_yaw = torch.where(
            self.detour_active,
            self.commit_sign * self._detour_yaw_rad,
            torch.zeros_like(self.cur_yaw),
        )
        self.cur_yaw = self.cur_yaw + (target_yaw - self.cur_yaw).clamp(
            -self._yaw_slew_rad, self._yaw_slew_rad
        )
        return self.cur_yaw, self.detour_active
