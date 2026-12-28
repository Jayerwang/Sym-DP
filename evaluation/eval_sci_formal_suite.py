#!/usr/bin/env python3
"""Formal 3-Seed SCI Evaluation Suite for Sym-DP + TCMC.

Evaluates pretrained weights in `weights/original_dp_checkpoint0004.pth` and
`weights/symdp_seed{20261028,20261029,20261030}.pth` across the 5 benchmark
scenarios:
  - Cluttered       (in-distribution 30-obstacle clutter)
  - Wide-Block      (4.0–5.2 m single monolith)
  - Full-FOV Wall   (5.2–6.4 m wide occluder)
  - Staggered-Wide  (4.0–4.8 m staggered dual walls)
  - Staggered-Tight (5.0–6.0 m tightly overlapping dual walls)

Zero dependency on scipy (exact binomial / continuity-corrected McNemar).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env_cuda import Env as OriginalEnv  # noqa: E402
from evaluation.scenes import large_obstacle, staggered_double_wall  # noqa: E402
from model import Model as OriginalModel  # noqa: E402
from symdp.tcmc import TCMCConfig, TCMCController  # noqa: E402


STATE_MIRROR_SIGN_10 = torch.tensor([[1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0]])
ACT_MIRROR_SIGN_6 = torch.tensor([[1.0, 1.0, -1.0, -1.0, 1.0, 1.0]])

SCENE_LABELS = {
    "cluttered": "Cluttered",
    "wide_block": "Wide-Block",
    "full_fov_wall": "Full-FOV Wall",
    "staggered_wide": "Staggered-Wide",
    "staggered_tight": "Staggered-Tight",
}


@dataclass(frozen=True)
class StressConfig:
    name: str = "clean"
    depth_noise_std: float = 0.0
    depth_dropout_prob: float = 0.0
    wind_scale: float = 1.0


TCMC_OFF = TCMCConfig(enabled=False)
TCMC_FULL = TCMCConfig(enabled=True, active_yaw=True, memory_mode="visual")
TCMC_NO_MEM_FIXED = TCMCConfig(enabled=True, active_yaw=True, memory_mode="fixed_left")
TCMC_NO_MEM_RAND = TCMCConfig(enabled=True, active_yaw=True, memory_mode="random_hash")
TCMC_NO_ACTIVE_YAW = TCMCConfig(enabled=True, active_yaw=False, memory_mode="visual")
TCMC_LOOSE_GATE = TCMCConfig(
    enabled=True, active_yaw=True, memory_mode="visual",
    wide_quantile=0.50, stall_speed=1.2, stall_confirm=4, min_step=0,
)


def mcnemar_two_sided_p(a_succ: np.ndarray, b_succ: np.ndarray) -> Tuple[int, int, float]:
    a = a_succ.astype(bool)
    b = b_succ.astype(bool)
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    n = n01 + n10
    if n == 0:
        return n10, n01, 1.0
    if n <= 200:
        k = min(n01, n10)
        acc = sum(math.comb(n, i) * (2.0 ** (-n)) for i in range(k + 1))
        return n10, n01, min(1.0, 2.0 * acc)
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / float(n)
    return n10, n01, float(min(1.0, max(0.0, math.erfc(math.sqrt(max(chi2, 0.0) / 2.0)))))


def format_p(p: float) -> str:
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def fmt_ms(vals: List[float], digits: int = 2) -> str:
    arr = np.asarray([v for v in vals if not math.isnan(v)], dtype=np.float64)
    if arr.size == 0:
        return "nan"
    if arr.size == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{np.mean(arr):.{digits}f} ± {np.std(arr, ddof=1):.{digits}f}"


def configure_scene(env, scene: str) -> None:
    if scene == "cluttered":
        return
    if scene in ("wide_block", "full_fov_wall"):
        diff = "medium" if scene == "wide_block" else "hard"
        large_obstacle.SCENE_CONFIG["block_half_x_range"] = large_obstacle.DIFFICULTY_PROFILES[diff]["block_half_x_range"]
        large_obstacle.SCENE_CONFIG["block_half_y_range"] = large_obstacle.DIFFICULTY_PROFILES[diff]["block_half_y_range"]
        large_obstacle._configure_large_obstacle_scene(env)
    elif scene in ("staggered_wide", "staggered_tight"):
        diff = "medium" if scene == "staggered_wide" else "hard"
        staggered_double_wall.SCENE = "staggered_double_wall"
        staggered_double_wall.PROFILE = staggered_double_wall.PROFILES[diff]
        staggered_double_wall._configure_scene(env)
    else:
        raise ValueError(f"Unknown scene: {scene}")


def build_env(scene: str, batch_size: int, device: torch.device) -> OriginalEnv:
    is_clutter = (scene == "cluttered")
    return OriginalEnv(
        batch_size=batch_size,
        width=64,
        height=48,
        grad_decay=0.4,
        device=device,
        fov_x_half_tan=0.82,
        single=True,
        gate=False,
        ground_voxels=is_clutter,
        scaffold=False,
        speed_mtp=2.5,
        random_rotation=is_clutter,
        cam_angle=20,
    )


def load_deploy_model(path: Path, device: torch.device) -> OriginalModel:
    sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    clean = {k: v for k, v in sd.items() if not k.startswith(("recon_decoder.", "sector_head.", "v_scale_head."))}
    m = OriginalModel(10, 6).to(device)
    m.load_state_dict(clean, strict=True)
    m.eval()
    return m


def apply_sensor_stress(depth: torch.Tensor, stress: StressConfig, rng: torch.Generator) -> torch.Tensor:
    out = depth
    if stress.depth_noise_std > 0.0:
        out = out + torch.randn(out.shape, generator=rng, device=out.device, dtype=out.dtype) * stress.depth_noise_std
    if stress.depth_dropout_prob > 0.0:
        drop_mask = torch.rand(out.shape, generator=rng, device=out.device, dtype=out.dtype) < stress.depth_dropout_prob
        out = torch.where(drop_mask, torch.full_like(out, 24.0), out)
    return out


def evaluate_scene_model_speed(
    env: OriginalEnv,
    model: OriginalModel,
    scene: str,
    speed: float,
    s_idx: int,
    num_episodes: int,
    timesteps: int,
    goal_radius: float,
    base_seed: int,
    tcmc_cfg: TCMCConfig,
    stress: StressConfig = StressConfig(),
) -> Tuple[Dict[str, float], np.ndarray]:
    bsz = env.batch_size
    device = env.device
    ctl_dt = 1.0 / 15.0
    tcmc = TCMCController(bsz, device, tcmc_cfg)

    all_succ, all_crash, all_to = [], [], []
    ev_succ, od_succ = [], []
    all_v_mean = []
    succ_v_mean, succ_t_goal, succ_detour_ratio = [], [], []
    succ_min_gap, succ_acc_mean, succ_jerk_mean = [], [], []
    all_max_yaw_rate_deg = []
    trig_steps_total = 0.0
    active_steps_total = 0.0

    for ep in range(num_episodes):
        ep_seed = base_seed + s_idx * 10000 + ep
        torch.manual_seed(ep_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(ep_seed)

        env.reset()
        configure_scene(env, scene)
        if stress.wind_scale != 1.0 and torch.is_tensor(getattr(env, "v_wind", None)):
            env.v_wind = env.v_wind * float(stress.wind_scale)
        env.max_speed = torch.full_like(env.max_speed, float(speed))
        model.reset()

        sensor_rng = torch.Generator(device=device).manual_seed(ep_seed + 99991)
        rand_sign_rng = torch.Generator(device=device).manual_seed(ep_seed + 77777)
        rand_signs = torch.where(
            torch.rand((bsz,), generator=rand_sign_rng, device=device) >= 0.5,
            torch.ones(bsz, device=device),
            -torch.ones(bsz, device=device),
        )
        tcmc.reset(rand_signs=rand_signs)

        h = None
        done = torch.zeros(bsz, dtype=torch.bool, device=device)
        success = torch.zeros(bsz, dtype=torch.bool, device=device)
        crashed = torch.zeros(bsz, dtype=torch.bool, device=device)
        act_buffer = [env.act] * 2
        margin = env.margin.reshape(-1)

        start_dist = torch.norm(env.p_target - env.p, 2, -1).detach().clone()
        prev_p = env.p.detach().clone()
        prev_a = env.a.detach().clone()
        prev_fwd = F.normalize(env.R[:, :2, 0].detach().clone(), 2, -1)

        spd_sum = torch.zeros(bsz, device=device)
        spd_cnt = torch.zeros(bsz, device=device)
        path_len = torch.zeros(bsz, device=device)
        min_gap = torch.full((bsz,), float("inf"), device=device)
        acc_sum = torch.zeros(bsz, device=device)
        jerk_sum = torch.zeros(bsz, device=device)
        jerk_cnt = torch.zeros(bsz, device=device)
        max_yaw_rate = torch.zeros(bsz, device=device)
        finish_step = torch.full((bsz,), float(timesteps), device=device)

        for t in range(timesteps):
            depth_raw, _ = env.render(ctl_dt)
            depth = apply_sensor_stress(depth_raw, stress, sensor_rng)
            target_v_raw = env.p_target - env.p
            env.run(act_buffer[t], ctl_dt, tcmc.current_yaw_reference(target_v_raw))

            active = ~done
            spd = torch.norm(env.v, 2, -1)
            dp = torch.norm(env.p - prev_p, 2, -1)
            acc_mag = torch.norm(env.a, 2, -1)
            jerk_mag = torch.norm(env.a - prev_a, 2, -1) / ctl_dt
            cur_fwd = F.normalize(env.R[:, :2, 0], 2, -1)
            cos_dyaw = (cur_fwd * prev_fwd).sum(dim=-1).clamp(-1.0, 1.0)
            yaw_rate_deg = torch.rad2deg(torch.acos(cos_dyaw)) / ctl_dt

            spd_sum[active] += spd[active]
            spd_cnt[active] += 1.0
            path_len[active] += dp[active]
            acc_sum[active] += acc_mag[active]
            if t > 0:
                jerk_sum[active] += jerk_mag[active]
                jerk_cnt[active] += 1.0
                max_yaw_rate[active] = torch.maximum(max_yaw_rate[active], yaw_rate_deg[active])

            prev_p = env.p.detach().clone()
            prev_a = env.a.detach().clone()
            prev_fwd = cur_fwd.detach().clone()

            vec_to_pt = env.find_vec_to_nearest_pt()
            gap = torch.norm(vec_to_pt, 2, -1).min(dim=0).values - margin
            min_gap[active] = torch.minimum(min_gap[active], gap[active].detach())
            dist = torch.norm(env.p_target - env.p, 2, -1)

            reached = dist <= goal_radius
            hit = gap < 0
            newly_done = (~done) & (reached | hit)
            success = success | (newly_done & reached & (~hit))
            crashed = crashed | (newly_done & hit)
            finish_step[newly_done] = float(t + 1)
            done = done | newly_done
            if bool(torch.all(done)):
                break

            _, detour_active = tcmc.update(depth, env.v, target_v_raw, dist, goal_radius, t)
            if tcmc_cfg.enabled:
                alive = ~done
                trig_steps_total += float((detour_active & alive).sum().item())
                active_steps_total += float(alive.sum().item())

            fwd = env.R[:, :, 0].clone()
            fwd[:, 2] = 0
            up = torch.zeros_like(fwd)
            up[:, 2] = 1
            fwd = F.normalize(fwd, 2, -1)
            R = torch.stack([fwd, torch.cross(up, fwd, dim=-1), up], -1)

            target_v_eff = tcmc.current_policy_reference(target_v_raw)
            tv_norm = torch.norm(target_v_eff, 2, -1, keepdim=True)
            tv_unit = target_v_eff / tv_norm.clamp_min(1e-6)
            target_v = tv_unit * torch.minimum(tv_norm, env.max_speed)
            local_tv = torch.squeeze(target_v[:, None] @ R, 1)
            local_v = torch.squeeze(env.v[:, None] @ R, 1)

            state = torch.cat([local_v, local_tv, env.R[:, 2], margin[:, None]], -1)
            x = 3.0 / depth.clamp(0.3, 24.0) - 0.6
            x = F.max_pool2d(x[:, None], 4, 4)

            with torch.no_grad():
                act, _, h = model(x, state, h)

            a_pred, v_pred, *_ = (R @ act.reshape(bsz, 3, -1)).unbind(-1)
            act_buffer.append((a_pred - v_pred - env.g_std) * env.thr_est_error[:, None] + env.g_std)

        timeout = ~done
        s_np = success.cpu().numpy().astype(np.float64)
        c_np = crashed.cpu().numpy().astype(np.float64)
        t_np = timeout.cpu().numpy().astype(np.float64)
        v_ep = (spd_sum / spd_cnt.clamp_min(1.0)).cpu().numpy()
        acc_ep = (acc_sum / spd_cnt.clamp_min(1.0)).cpu().numpy()
        jerk_ep = (jerk_sum / jerk_cnt.clamp_min(1.0)).cpu().numpy()
        tgoal_ep = (finish_step * ctl_dt).cpu().numpy()
        straight_travel = (start_dist - goal_radius).clamp_min(1.0).cpu().numpy()
        detour_ep = path_len.cpu().numpy() / straight_travel
        gap_ep = min_gap.cpu().numpy()
        yr_ep = max_yaw_rate.cpu().numpy()

        all_succ.append(s_np)
        all_crash.append(c_np)
        all_to.append(t_np)
        ev_succ.append(s_np[0::2])
        od_succ.append(s_np[1::2])
        all_v_mean.append(v_ep)
        all_max_yaw_rate_deg.append(yr_ep)

        mask = s_np > 0.5
        if np.any(mask):
            succ_v_mean.append(v_ep[mask])
            succ_t_goal.append(tgoal_ep[mask])
            succ_detour_ratio.append(detour_ep[mask])
            succ_min_gap.append(gap_ep[mask])
            succ_acc_mean.append(acc_ep[mask])
            succ_jerk_mean.append(jerk_ep[mask])

    succ_vec = np.concatenate(all_succ)
    ev = float(np.mean(np.concatenate(ev_succ))) * 100.0
    od = float(np.mean(np.concatenate(od_succ))) * 100.0
    if succ_v_mean:
        g_s = np.concatenate(succ_min_gap)
        v_succ = float(np.mean(np.concatenate(succ_v_mean)))
        t_goal = float(np.mean(np.concatenate(succ_t_goal)))
        detour = float(np.mean(np.concatenate(succ_detour_ratio)))
        gap_mean = float(np.mean(g_s))
        gap_p5 = float(np.percentile(g_s, 5))
        acc_mean = float(np.mean(np.concatenate(succ_acc_mean)))
        jerk_mean = float(np.mean(np.concatenate(succ_jerk_mean)))
    else:
        v_succ = t_goal = detour = gap_mean = gap_p5 = acc_mean = jerk_mean = float("nan")

    return dict(
        sr=float(np.mean(succ_vec)) * 100.0,
        cr=float(np.mean(np.concatenate(all_crash))) * 100.0,
        to=float(np.mean(np.concatenate(all_to))) * 100.0,
        ev=ev, od=od, gap=abs(ev - od),
        v_all=float(np.mean(np.concatenate(all_v_mean))),
        v_succ=v_succ, t_goal=t_goal, detour=detour,
        gap_mean=gap_mean, gap_p5=gap_p5, acc=acc_mean, jerk=jerk_mean,
        yaw_p95=float(np.percentile(np.concatenate(all_max_yaw_rate_deg), 95)),
        trig_pct=100.0 * trig_steps_total / max(active_steps_total, 1.0),
    ), succ_vec


def aggregate_speeds(sp_results: List[Dict[str, float]]) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for k in sp_results[0].keys():
        vals = [r[k] for r in sp_results if not math.isnan(r[k])]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    agg["gap"] = abs(agg["ev"] - agg["od"])
    return agg


def probe_model_symmetry(model: OriginalModel, device: torch.device) -> Dict[str, float]:
    wall_val = 3.0 / 2.0 - 0.6
    clear_val = 3.0 / 24.0 - 0.6
    x_sym = torch.full((1, 1, 12, 16), wall_val, device=device)
    x_left = x_sym.clone(); x_left[:, :, :, :4] = clear_val
    x_right = x_sym.clone(); x_right[:, :, :, -4:] = clear_val
    state_sym = torch.tensor([[0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2]], device=device)

    out: Dict[str, float] = {}
    for tag, x in [("sym", x_sym), ("left", x_left), ("right", x_right)]:
        h = None
        ay15 = 0.0
        with torch.no_grad():
            for _ in range(15):
                act, _, h = model(x, state_sym, h)
                ap, vp = act.reshape(1, 3, 2).unbind(-1)
                ay15 = float((ap[0, 1] - vp[0, 1]).item())
        out[f"{tag}_ay15"] = ay15
    out["lr_bias"] = out["left_ay15"] + out["right_ay15"]
    out["lr_ratio"] = abs(out["left_ay15"]) / max(abs(out["right_ay15"]), 1e-6)

    rng = torch.Generator(device=device).manual_seed(20261225)
    s_sign = STATE_MIRROR_SIGN_10.to(device)
    a_sign = ACT_MIRROR_SIGN_6.to(device)
    h1, h2 = None, None
    l1s = []
    with torch.no_grad():
        for _ in range(10):
            xr = torch.rand((64, 1, 12, 16), generator=rng, device=device) * 1.5 - 0.5
            sr = torch.randn((64, 10), generator=rng, device=device) * torch.tensor(
                [[2.0, 1.5, 0.5, 3.0, 2.0, 0.5, 0.2, 0.2, 0.05, 0.05]], device=device
            ) + torch.tensor([[3.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.98, 0.2]], device=device)
            a1, _, h1 = model(xr, sr, h1)
            a2, _, h2 = model(torch.flip(xr, dims=[-1]), sr * s_sign, h2)
            l1s.append(float((a2 * a_sign - a1).abs().mean().item()))
    out["mirror_l1"] = float(np.mean(l1s))
    return out


def discover_symdp_seeds(repo_root: Path, seeds: List[int]) -> List[Tuple[int, Path]]:
    found = []
    for s in seeds:
        candidates = [
            repo_root / f"weights/symdp_seed{s}.pth",
            repo_root / f"runs/symdp_seed{s}/symdp_final.pth",
        ]
        hit = next((p for p in candidates if p.is_file()), None)
        if hit is not None:
            found.append((s, hit))
        else:
            print(f"[WARN] Missing Sym-DP weight for seed {s}")
    return found


def run_main_suite(args, orig_ckpt: Path, sym_seeds: List[Tuple[int, Path]], device: torch.device) -> None:
    speeds = [float(x) for x in args.speeds.split(",") if x.strip()]
    scenes = ["cluttered", "wide_block", "full_fov_wall", "staggered_wide", "staggered_tight"]

    probe_rows = [{"group": "Original DP", "seed": "0004", **probe_model_symmetry(load_deploy_model(orig_ckpt, device), device)}]
    for s, ckpt in sym_seeds:
        probe_rows.append({"group": "Sym-DP", "seed": str(s), **probe_model_symmetry(load_deploy_model(ckpt, device), device)})

    entries = [
        ("Original DP", "0004", orig_ckpt, TCMC_OFF),
        ("Original DP + TCMC", "0004", orig_ckpt, TCMC_FULL),
    ] + [("Sym-DP", str(s), p, TCMC_OFF) for s, p in sym_seeds] + [("Sym-DP + TCMC", str(s), p, TCMC_FULL) for s, p in sym_seeds]

    seed_scene_rows, per_speed_rows = [], []
    succ_store: Dict[Tuple[str, str], Dict[str, np.ndarray]] = defaultdict(dict)

    for sc in scenes:
        env = build_env(sc, args.batch_size, device)
        print(f"\n[MAIN] {SCENE_LABELS[sc]}")
        for grp, rep, ckpt, tcmc_cfg in entries:
            m = load_deploy_model(ckpt, device)
            sp_res, parts = [], []
            for s_idx, spd in enumerate(speeds):
                res, svec = evaluate_scene_model_speed(
                    env, m, sc, spd, s_idx, args.num_episodes, args.timesteps, args.goal_radius, args.seed, tcmc_cfg
                )
                sp_res.append(res); parts.append(svec)
                per_speed_rows.append({"scene": SCENE_LABELS[sc], "group": grp, "seed": rep, "target_speed": spd, **res})
            agg = aggregate_speeds(sp_res)
            succ_store[(grp, rep)][sc] = np.concatenate(parts)
            seed_scene_rows.append({"scene": SCENE_LABELS[sc], "group": grp, "seed": rep, **agg})
            print(f"  {grp:18s} s={rep:8s}: SR={agg['sr']:6.2f}% Cr={agg['cr']:5.2f}% Gap={agg['gap']:5.2f} v_succ={agg['v_succ']:4.2f}", flush=True)

    groups_order = ["Original DP", "Original DP + TCMC", "Sym-DP", "Sym-DP + TCMC"]
    by_sc_grp, by_grp_rep = defaultdict(list), defaultdict(list)
    for r in seed_scene_rows:
        by_sc_grp[(r["scene"], r["group"])].append(r)
        by_grp_rep[(r["group"], r["seed"])].append(r)

    macro_by_grp = defaultdict(list)
    for (grp, rep), rlist in by_grp_rep.items():
        mrec = {"group": grp, "seed": rep}
        for k in ("sr", "cr", "to", "gap", "v_succ", "t_goal", "detour", "gap_mean", "gap_p5", "jerk", "yaw_p95", "trig_pct"):
            vals = [x[k] for x in rlist if not math.isnan(x[k])]
            mrec[k] = float(np.mean(vals)) if vals else float("nan")
        macro_by_grp[grp].append(mrec)

    mcnemar_rows = []
    for s, _ in sym_seeds:
        rep = str(s)
        ours_all = np.concatenate([succ_store[("Sym-DP + TCMC", rep)][sc] for sc in scenes])
        for comp_grp, comp_rep in [("Original DP", "0004"), ("Original DP + TCMC", "0004"), ("Sym-DP", rep)]:
            base_all = np.concatenate([succ_store[(comp_grp, comp_rep)][sc] for sc in scenes])
            n_o, n_b, pval = mcnemar_two_sided_p(ours_all, base_all)
            mcnemar_rows.append({
                "seed": rep, "comparison": f"Sym-DP + TCMC vs {comp_grp}", "n_trials": int(ours_all.size),
                "ours_sr": float(np.mean(ours_all)) * 100.0, "base_sr": float(np.mean(base_all)) * 100.0,
                "delta_pp": (float(np.mean(ours_all)) - float(np.mean(base_all))) * 100.0,
                "ours_only_win": n_o, "base_only_win": n_b, "mcnemar_p": pval,
            })

    md = [
        f"# Table 1: Formal 3-Seed Main Comparison ({len(sym_seeds)} seeds x 5 scenes x {args.speeds} m/s)",
        "",
        "## 5-Scene Macro Average (Mean ± Std)",
        "",
        "| Method | N | SR (%) | Crash (%) | TO (%) | Gap (pp) | `v_succ` (m/s) | `T_goal` (s) | Detour | MinGap / P5 (m) | Jerk (m/s³) | Yaw P95 (°/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for grp in groups_order:
        recs = macro_by_grp[grp]
        if recs:
            md.append(
                f"| {grp} | {len(recs)} | **{fmt_ms([x['sr'] for x in recs])}** | {fmt_ms([x['cr'] for x in recs])} "
                f"| {fmt_ms([x['to'] for x in recs])} | {fmt_ms([x['gap'] for x in recs])} "
                f"| {fmt_ms([x['v_succ'] for x in recs])} | {fmt_ms([x['t_goal'] for x in recs])} "
                f"| {fmt_ms([x['detour'] for x in recs])} "
                f"| {fmt_ms([x['gap_mean'] for x in recs])} / {fmt_ms([x['gap_p5'] for x in recs])} "
                f"| {fmt_ms([x['jerk'] for x in recs], 1)} | {fmt_ms([x['yaw_p95'] for x in recs], 1)} |"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "table1_main_3seed.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for fname, rows in [
        ("table1_seed_scene.csv", seed_scene_rows),
        ("table1_per_speed.csv", per_speed_rows),
        ("table1_mcnemar.csv", mcnemar_rows),
        ("table1_symmetry_probe.csv", probe_rows),
    ]:
        with (args.out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def run_ablation_suite(args, sym_seeds: List[Tuple[int, Path]], device: torch.device) -> None:
    speeds = [float(x) for x in args.speeds.split(",") if x.strip()]
    scenes = ["cluttered", "wide_block", "full_fov_wall", "staggered_wide", "staggered_tight"]
    variants = [
        ("Full TCMC", TCMC_FULL),
        ("w/o Mem (Fixed)", TCMC_NO_MEM_FIXED),
        ("w/o Mem (Rand)", TCMC_NO_MEM_RAND),
        ("w/o Active Yaw", TCMC_NO_ACTIVE_YAW),
        ("Loose Gate", TCMC_LOOSE_GATE),
    ]
    rows = []
    for sc in scenes:
        env = build_env(sc, args.batch_size, device)
        print(f"\n[ABLATION] {SCENE_LABELS[sc]}")
        for vname, cfg in variants:
            for s, ckpt in sym_seeds:
                m = load_deploy_model(ckpt, device)
                sp_res = [evaluate_scene_model_speed(env, m, sc, spd, i, args.num_episodes, args.timesteps, args.goal_radius, args.seed, cfg)[0] for i, spd in enumerate(speeds)]
                rows.append({"scene": SCENE_LABELS[sc], "variant": vname, "seed": str(s), **aggregate_speeds(sp_res)})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "table2_tcmc_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def run_stress_suite(args, orig_ckpt: Path, sym_seeds: List[Tuple[int, Path]], device: torch.device) -> None:
    speeds = [float(x) for x in args.speeds.split(",") if x.strip()]
    scenes = ["cluttered", "full_fov_wall", "staggered_tight"]
    stresses = [
        StressConfig("noise_0.05m", depth_noise_std=0.05),
        StressConfig("noise_0.10m", depth_noise_std=0.10),
        StressConfig("dropout_5pct", depth_dropout_prob=0.05),
        StressConfig("dropout_10pct", depth_dropout_prob=0.10),
        StressConfig("wind_2x", wind_scale=2.0),
    ]
    entries = [("Original DP", "0004", orig_ckpt, TCMC_OFF), ("Original DP + TCMC", "0004", orig_ckpt, TCMC_FULL)] + [
        ("Sym-DP + TCMC", str(s), p, TCMC_FULL) for s, p in sym_seeds
    ]
    rows = []
    for sc in scenes:
        env = build_env(sc, args.batch_size, device)
        for st in stresses:
            print(f"[STRESS] {SCENE_LABELS[sc]} | {st.name}")
            for grp, rep, ckpt, cfg in entries:
                m = load_deploy_model(ckpt, device)
                sp_res = [evaluate_scene_model_speed(env, m, sc, spd, i, args.num_episodes, args.timesteps, args.goal_radius, args.seed, cfg, st)[0] for i, spd in enumerate(speeds)]
                rows.append({"stress": st.name, "scene": SCENE_LABELS[sc], "group": grp, "seed": rep, **aggregate_speeds(sp_res)})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "table3_stress_tests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def run_latency_suite(args, orig_ckpt: Path, sym_ckpt: Path) -> None:
    results = []
    for dev_str in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_str)
        for name, ckpt, use_tcmc in [("Original DP", orig_ckpt, False), ("Sym-DP", sym_ckpt, False), ("Sym-DP + TCMC", sym_ckpt, True)]:
            m = load_deploy_model(ckpt, dev)
            tcmc = TCMCController(1, dev, TCMC_FULL if use_tcmc else TCMC_OFF)
            depth = torch.rand((1, 48, 64), device=dev) * 8.0 + 0.5
            state = torch.randn((1, 10), device=dev)
            vel = torch.tensor([[3.0, 0.0, 0.0]], device=dev)
            tv_raw = torch.tensor([[10.0, 0.0, 0.0]], device=dev)
            dist = torch.tensor([10.0], device=dev)
            h = None
            with torch.no_grad():
                for t in range(50):
                    tcmc.update(depth, vel, tv_raw, dist, 5.0, t)
                    x = F.max_pool2d((3.0 / depth.clamp(0.3, 24.0) - 0.6)[:, None], 4, 4)
                    _, _, h = m(x, state, h)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for t in range(500):
                    tcmc.update(depth, vel, tv_raw, dist, 5.0, t)
                    _ = tcmc.current_policy_reference(tv_raw)
                    x = F.max_pool2d((3.0 / depth.clamp(0.3, 24.0) - 0.6)[:, None], 4, 4)
                    _, _, h = m(x, state, h)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / 500.0
            results.append((dev_str, name, sum(p.numel() for p in m.parameters()), dt_ms, 1000.0 / dt_ms))
    md = [
        "# Table 4: Onboard Deployment Complexity & Single-Frame Latency (Batch=1)",
        "",
        "| Device | Model | Deploy Params | Latency (ms/step) | Max Rate (Hz) |",
        "| --- | --- | ---: | ---: | ---: |",
    ] + [f"| {d} | {n} | {p:,} | {ms:.3f} | {hz:.1f} |" for d, n, p, ms, hz in results]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "table4_latency.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal 3-seed Sym-DP + TCMC SCI evaluation suite.")
    parser.add_argument("--suite", choices=["all", "main", "ablation", "stress", "latency"], default="all")
    parser.add_argument("--seeds", default="20261028,20261029,20261030")
    parser.add_argument("--speeds", default="4,6,8")
    parser.add_argument("--num-episodes", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=400)
    parser.add_argument("--goal-radius", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--out-dir", type=Path, default=Path("results/sci_formal_3seeds"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_ckpt = REPO_ROOT / "weights/original_dp_checkpoint0004.pth"
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    sym_seeds = discover_symdp_seeds(REPO_ROOT, seeds)
    if not sym_seeds:
        raise FileNotFoundError("No weights/symdp_seed*.pth found. Run scripts/train_3seeds.sh first.")

    if args.suite in ("all", "main"):
        run_main_suite(args, orig_ckpt, sym_seeds, device)
    if args.suite in ("all", "latency"):
        run_latency_suite(args, orig_ckpt, sym_seeds[0][1])
    if args.suite in ("all", "ablation"):
        run_ablation_suite(args, sym_seeds, device)
    if args.suite in ("all", "stress"):
        run_stress_suite(args, orig_ckpt, sym_seeds, device)
    print(f"[DONE] Outputs saved to {args.out_dir}")


if __name__ == "__main__":
    main()
