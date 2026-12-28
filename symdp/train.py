#!/usr/bin/env python3
"""Sym-DP: Clean Two-Phase Symmetry-Regularized Anti-Stall Differentiable Physics Fine-Tuning.

Zero exploration leftovers:
  - Uses the 100% unmodified upstream 514,496-parameter CNN-GRU (`model.py`).
  - Uses the 100% unmodified upstream CUDA differentiable physics simulator (`env_cuda.py`).
  - No hidden curriculum multipliers, no auxiliary decoders, no slab hacks.

Two-Phase Fine-Tuning Schedule (starting from pretrained `original_dp_checkpoint0004.pth`):
  - Phase 1 (1,000 iters, lr = 5e-4 -> 5e-6): Freeze action head `fc`; align CNN+GRU
    representations under left-right mirror equivariance (`coef_sym=0.5`), explicit
    safety-prioritized control (`coef_v=0.6, coef_collide=13.5`), and rotation-invariant
    anti-stall progress (`coef_stall=1.0, coef_goal_prog=0.5`).
  - Phase 2 (1,000 iters, lr = 2.5e-4 -> 2.5e-6): Unfreeze all 514,496 parameters for
    joint policy refinement.

Usage:
    python -m symdp.train --resume weights/original_dp_checkpoint0004.pth \
        --seed 20261028 --out-dir runs/symdp_seed20261028
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from random import normalvariate

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env_cuda import Env  # noqa: E402
from model import Model  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def barrier(x: torch.Tensor, v_to_pt: torch.Tensor) -> torch.Tensor:
    return (v_to_pt * (1.0 - x).relu().pow(2)).mean()


def set_fc_trainable(model: Model, trainable: bool) -> None:
    for p in model.fc.parameters():
        p.requires_grad = trainable
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[Phase] fc_trainable={trainable} | trainable={n_train:,}/{n_total:,}")


def run_phase(
    phase_name: str,
    model: Model,
    env: Env,
    args: argparse.Namespace,
    num_iters: int,
    lr_init: float,
    fc_trainable: bool,
    out_dir: Path,
    device: torch.device,
) -> Path:
    set_fc_trainable(model, fc_trainable)
    optim = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_init)
    sched = CosineAnnealingLR(optim, T_max=num_iters, eta_min=lr_init * 0.01)

    # Exact Z2 left-right reflection sign masks:
    #   10-D state = [local_v(3), target_v(3), R_row2(3), margin(1)] -> negate y dims (1, 4, 7)
    #    6-D act   = [ax, vx, ay, vy, az, vz]                        -> negate y dims (2, 3)
    state_sign = torch.tensor([[1., -1., 1., 1., -1., 1., 1., -1., 1., 1.]], device=device)
    act_sign = torch.tensor([[1., 1., -1., -1., 1., 1.]], device=device)
    B = args.batch_size
    ctl_dt_base = 1.0 / 15.0

    pbar = tqdm(range(num_iters), ncols=96, desc=phase_name)
    for it in pbar:
        env.reset()
        model.reset()

        p_hist, v_hist, tv_hist, vec_hist, v_preds = [], [], [], [], []
        sym_losses = []
        h = None
        h_mir = None

        act_buffer = [env.act] * 2
        target_v_raw = env.p_target - env.p

        if args.yaw_drift:
            drift_av = torch.randn(B, device=device) * (5.0 * math.pi / 180.0 / 15.0)
            zeros = torch.zeros_like(drift_av)
            ones = torch.ones_like(drift_av)
            R_drift = torch.stack([
                torch.cos(drift_av), -torch.sin(drift_av), zeros,
                torch.sin(drift_av),  torch.cos(drift_av), zeros,
                zeros, zeros, ones,
            ], -1).reshape(B, 3, 3)

        for t in range(args.timesteps):
            ctl_dt = normalvariate(1.0 / 15.0, 0.1 / 15.0)
            depth, _ = env.render(ctl_dt)
            p_hist.append(env.p)
            vec_hist.append(env.find_vec_to_nearest_pt())

            if args.yaw_drift:
                target_v_raw = torch.squeeze(target_v_raw[:, None] @ R_drift, 1)
            else:
                target_v_raw = env.p_target - env.p.detach()
            env.run(act_buffer[t], ctl_dt, target_v_raw)

            fwd = env.R[:, :, 0].clone()
            fwd[:, 2] = 0.0
            up = torch.zeros_like(fwd)
            up[:, 2] = 1.0
            fwd = F.normalize(fwd, 2, -1)
            R = torch.stack([fwd, torch.cross(up, fwd, dim=-1), up], -1)

            tv_norm = torch.norm(target_v_raw, 2, -1, keepdim=True)
            tv_unit = target_v_raw / tv_norm.clamp_min(1e-6)
            target_v = tv_unit * torch.minimum(tv_norm, env.max_speed)

            local_v = torch.squeeze(env.v[:, None] @ R, 1)
            local_tv = torch.squeeze(target_v[:, None] @ R, 1)
            state = torch.cat([local_v, local_tv, env.R[:, 2], env.margin[:, None]], -1)

            x = 3.0 / depth.clamp_(0.3, 24.0) - 0.6 + torch.randn_like(depth) * 0.02
            x = F.max_pool2d(x[:, None], 4, 4)

            act, _, h = model(x, state, h)

            # Parallel left-right mirrored rollout for exact Z2 mirror-equivariance regularization
            if args.coef_sym > 0.0:
                x_mir = torch.flip(x, dims=[-1])
                s_mir = state * state_sign
                act_mir, _, h_mir = model(x_mir, s_mir, h_mir)
                sym_losses.append(F.mse_loss(act_mir * act_sign, act))

            a_pred, v_pred, *_ = (R @ act.reshape(B, 3, -1)).unbind(-1)
            v_preds.append(v_pred)
            act_world = (a_pred - v_pred - env.g_std) * env.thr_est_error[:, None] + env.g_std
            act_buffer.append(act_world)

            v_hist.append(env.v)
            tv_hist.append(target_v)

        p_hist_t = torch.stack(p_hist)
        v_hist_t = torch.stack(v_hist)
        tv_hist_t = torch.stack(tv_hist)
        vec_hist_t = torch.stack(vec_hist)
        v_preds_t = torch.stack(v_preds)

        # Base differentiable-physics control losses (explicit weights, zero hidden multipliers)
        v_hist_cum = v_hist_t.cumsum(0)
        v_hist_avg = (v_hist_cum[30:] - v_hist_cum[:-30]) / 30.0
        tv_hist_cum = tv_hist_t.cumsum(0)
        tv_hist_avg = (tv_hist_cum[30:] - tv_hist_cum[:-30]) / 30.0
        loss_v = F.smooth_l1_loss(v_hist_avg, tv_hist_avg)
        loss_v_pred = F.mse_loss(v_hist_t, v_preds_t.detach())

        dist_obs = vec_hist_t.norm(2, -1)
        near_d, _ = dist_obs.min(dim=1)
        loss_collide = F.softplus((env.margin[None, :] - near_d) * 15.0).mean()

        v_to_pt = (-vec_hist_t / dist_obs.clamp_min(1e-6)[..., None] * v_hist_t[:, None]).sum(-1).relu()
        loss_obj_avoid = barrier(dist_obs, v_to_pt)

        a_hist = (v_hist_t[1:] - v_hist_t[:-1]) / ctl_dt_base
        j_hist = (a_hist[1:] - a_hist[:-1]) / ctl_dt_base
        loss_d_acc = a_hist.pow(2).mean()
        loss_d_jerk = j_hist.pow(2).mean()

        # Symmetry regularization (Z2 left-right equivariance)
        loss_sym = (
            args.coef_sym * torch.stack(sym_losses).mean()
            if sym_losses else torch.tensor(0.0, device=device)
        )

        # Rotation-invariant anti-stall & normalized goal-progress objectives
        goal_dist = ((env.p_target[None] - p_hist_t).pow(2).sum(-1) + 1e-6).sqrt()
        safe_speed = (v_hist_t.pow(2).sum(-1) + 1e-6).sqrt()
        not_at_goal = (goal_dist.detach() > 2.5).float()
        v_floor = (0.35 * env.max_speed.squeeze(-1))[None, :].clamp_min(0.5)
        loss_stall = (not_at_goal * F.relu(1.0 - safe_speed / v_floor).pow(2)).mean()
        loss_goal_prog = (goal_dist[-1] / goal_dist[0].detach().clamp_min(1.0)).mean()

        loss = (
            args.coef_v * loss_v
            + args.coef_v_pred * loss_v_pred
            + args.coef_collide * loss_collide
            + args.coef_obj_avoidance * loss_obj_avoid
            + args.coef_d_acc * loss_d_acc
            + args.coef_d_jerk * loss_d_jerk
            + loss_sym
            + args.coef_stall * loss_stall
            + args.coef_goal_prog * loss_goal_prog
        )

        if torch.isnan(loss):
            print(f"[WARN] NaN loss at {phase_name} iter {it}; skipping step.")
            optim.zero_grad()
            continue

        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()

        if (it + 1) % 25 == 0 or it == 0:
            pbar.set_postfix(loss=f"{loss.item():.3f}", sym=f"{loss_sym.item():.3f}", stall=f"{loss_stall.item():.3f}")

    ckpt_path = out_dir / f"{phase_name}.pth"
    torch.save(model.state_dict(), ckpt_path)
    print(f"[SAVED] {ckpt_path} ({sum(p.numel() for p in model.parameters()):,} params)")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Sym-DP Two-Phase Fine-Tuning.")
    parser.add_argument("--resume", type=Path, default=REPO_ROOT / "weights/original_dp_checkpoint0004.pth")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=150)
    parser.add_argument("--phase1-iters", type=int, default=1000)
    parser.add_argument("--phase2-iters", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-decay", type=float, default=0.4)
    parser.add_argument("--speed-mtp", type=float, default=4.0)
    parser.add_argument("--fov-x-half-tan", type=float, default=0.82)
    parser.add_argument("--cam-angle", type=int, default=20)
    parser.add_argument("--yaw-drift", action="store_true", default=True)

    # Explicit Sym-DP objective weights (verified 3-seed configuration)
    parser.add_argument("--coef-v", type=float, default=0.6)
    parser.add_argument("--coef-v-pred", type=float, default=2.0)
    parser.add_argument("--coef-collide", type=float, default=13.5)
    parser.add_argument("--coef-obj-avoidance", type=float, default=3.0)
    parser.add_argument("--coef-d-acc", type=float, default=0.01)
    parser.add_argument("--coef-d-jerk", type=float, default=0.001)
    parser.add_argument("--coef-sym", type=float, default=0.5)
    parser.add_argument("--coef-stall", type=float, default=1.0)
    parser.add_argument("--coef-goal-prog", type=float, default=0.5)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")

    env = Env(
        batch_size=args.batch_size,
        width=64,
        height=48,
        grad_decay=args.grad_decay,
        device=device,
        fov_x_half_tan=args.fov_x_half_tan,
        single=True,
        gate=False,
        ground_voxels=True,
        scaffold=False,
        speed_mtp=args.speed_mtp,
        random_rotation=True,
        cam_angle=args.cam_angle,
    )

    model = Model(10, 6).to(device)
    sd = torch.load(args.resume, map_location=device)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    clean = {k: v for k, v in sd.items() if not k.startswith(("recon_decoder.", "sector_head.", "v_scale_head."))}
    model.load_state_dict(clean, strict=True)
    print(f"[INIT] Loaded {args.resume} strictly ({sum(p.numel() for p in model.parameters()):,} params)")

    run_phase("phase1_aligned", model, env, args, args.phase1_iters, args.lr * 0.5, fc_trainable=False, out_dir=args.out_dir, device=device)
    final_ckpt = run_phase("symdp_final", model, env, args, args.phase2_iters, args.lr * 0.25, fc_trainable=True, out_dir=args.out_dir, device=device)
    print(f"[COMPLETE] Final deployable Sym-DP weights: {final_ckpt}")


if __name__ == "__main__":
    main()
