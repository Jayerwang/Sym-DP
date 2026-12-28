#!/usr/bin/env python3
"""Render real simulated 2D trajectories & TCMC internal time-series curves
directly from the server's `results/sci_formal_3seeds/figure_trajs/*.npz` files!

Produces publication-grade SCI vector figures (.pdf, .svg, .png @ 300 DPI):
  - Fig7_Real_Trajectories_Comparison: Side-by-side real 6 m/s trajectories on
      Full-FOV Wall (large_hard) & Staggered-Tight (staggered_hard), comparing
      Original DP (Raw), Sym-DP (Raw), and Sym-DP + TCMC (Ours), showing BOTH
      even(+y) and odd(-y) starts!
  - Fig8_TCMC_Internal_TimeSeries: Real temporal evolution of clearance memory
      m_t, active yaw angle theta_t (deg), forward speed v_goal (m/s), and detour
      gate activation on a representative Full-FOV Wall & Staggered-Tight trial.

Usage on AutoDL server (takes <5 seconds):
    cd /root/autodl-tmp/mem-dp-agile-flight
    python scripts/plot_real_trajs_from_npz.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

C_ORIG = "#7F8C8D"
C_SYM = "#3498DB"
C_OURS = "#1B4F72"
C_TEAL = "#148F77"
C_RED = "#C0392B"
C_AMBER = "#D68910"


def draw_voxels(ax, voxels_trial: np.ndarray) -> None:
    for v in voxels_trial:
        cx, cy, cz, rx, ry, rz = v
        if abs(cx) > 50 or rx <= 0 or ry <= 0:
            continue
        ax.add_patch(Rectangle((cx - rx, cy - ry), 2 * rx, 2 * ry,
                               facecolor="#5D6D7E", edgecolor="#2C3E50", lw=1.0, alpha=0.88, zorder=3))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    in_dir = root / "results/sci_formal_3seeds/figure_trajs"
    out_dir = root / "results/sci_formal_3seeds/paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Fig 7: Real 2D Trajectories (Full-FOV Wall + Staggered-Tight) ──
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.12, hspace=0.22)

    scene_meta = [
        ("large_hard", "Full-FOV Wall"),
        ("staggered_hard", "Staggered-Tight"),
    ]
    model_meta = [
        ("original_dp_raw", "Original DP (Raw)"),
        ("e3b_raw", "Sym-DP (Raw)"),
        ("e3b_TCMCv2", "Sym-DP + TCMC (Ours)"),
    ]

    for r_idx, (sc, sc_title) in enumerate(scene_meta):
        for c_idx, (m_key, m_title) in enumerate(model_meta):
            ax = axes[r_idx, c_idx]
            d = np.load(in_dir / f"{sc}_{m_key}_v6.npz")
            p = d["p"]              # (T, B, 3)
            succ = d["success"]     # (B,)
            crash = d["crashed"]    # (B,)
            voxels = d["voxels"]    # (B, N, 6)
            ptgt = d["p_target"]    # (B, 3)

            # Plot obstacle of trial 0 & trial 1 (paired even/odd)
            draw_voxels(ax, voxels[0])
            ax.add_patch(Circle((ptgt[0, 0], ptgt[0, 1]), 0.6, facecolor="#27AE60", edgecolor="#196F3D", lw=1.0, zorder=5))

            # Plot up to 8 even (+y) and 8 odd (-y) trajectories
            for b in range(min(16, p.shape[1])):
                is_even = (b % 2 == 0)
                if succ[b]:
                    col = C_TEAL if is_even else C_OURS
                    ls = "-"
                    alpha = 0.78
                elif crash[b]:
                    col = C_RED
                    ls = ":"
                    alpha = 0.70
                else:
                    col = C_AMBER
                    ls = "--"
                    alpha = 0.75
                ax.plot(p[:, b, 0], p[:, b, 1], color=col, lw=1.35, ls=ls, alpha=alpha, zorder=4)
                ax.scatter([p[0, b, 0]], [p[0, b, 1]], color=col, s=14, zorder=5)
                if not succ[b]:
                    ax.scatter([p[-1, b, 0]], [p[-1, b, 1]], color=col, marker="x", s=28, zorder=6)

            ax.set_xlim(-3.0, 17.2)
            ax.set_ylim(-5.8, 5.8)
            ax.set_aspect("equal")
            ax.set_facecolor("#FAFBFC")
            ax.grid(True, linestyle=":", alpha=0.35)
            sr_pct = succ.mean() * 100.0
            ax.set_title(f"{sc_title} — {m_title}\n(Batch SR={sr_pct:.1f}%)", fontsize=9.5)
            if r_idx == 1:
                ax.set_xlabel("X Position (m)")
            if c_idx == 0:
                ax.set_ylabel("Y Position (m)")

    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(out_dir / f"Fig7_Real_Trajectories_Comparison.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"[SAVED] {out_dir / 'Fig7_Real_Trajectories_Comparison.pdf'}")

    # ── Fig 8: TCMC Internal Time-Series on Real Trials ──
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 5.8), sharex="col")
    fig.subplots_adjust(wspace=0.22, hspace=0.24)
    dt = 1.0 / 15.0

    for c_idx, (sc, sc_title) in enumerate(scene_meta):
        d = np.load(in_dir / f"{sc}_e3b_TCMCv2_v6.npz")
        p = d["p"]
        v = d["v"]
        mem = d["mem_lr"]
        yaw = d["cur_yaw_deg"]
        act = d["detour_active"]
        succ = d["success"]

        # Pick first successful trial where TCMC actually activated
        cand = [b for b in range(p.shape[1]) if succ[b] and act[:, b].sum() >= 5]
        b = cand[0] if cand else 0
        # Trim to goal arrival
        dist = np.linalg.norm(p[:, b, :] - d["p_target"][b], axis=-1)
        arr = np.where(dist <= 5.0)[0]
        T_end = int(arr[0]) + 5 if len(arr) > 0 else len(dist)
        T_end = min(T_end, p.shape[0])
        ts = np.arange(T_end) * dt

        ax1 = axes[0, c_idx]
        ax1.axhline(0.0, color="#7F8C8D", lw=0.8, ls="--")
        ax1.plot(ts, mem[:T_end, b], color=C_TEAL, lw=2.0, label="Clearance Memory $m_t$")
        ax1.fill_between(ts, -1, 1, where=act[:T_end, b] > 0, color="#AED6F1", alpha=0.28, label="TCMC Active Window")
        ax1.set_ylim(-0.6, 0.6)
        ax1.set_title(f"{sc_title} (Trial #{b}, Real 6 m/s Rollout)")
        if c_idx == 0:
            ax1.set_ylabel("Clearance Memory $m_t$")
        ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
        ax1.grid(True, alpha=0.35)

        ax2 = axes[1, c_idx]
        spd = np.linalg.norm(v[:T_end, b, :], axis=-1)
        ax2.plot(ts, yaw[:T_end, b], color=C_OURS, lw=2.1, label="Active Yaw Offset $\\theta_t$ (deg)")
        ax2.set_xlabel("Flight Time (s)")
        if c_idx == 0:
            ax2.set_ylabel("Active Yaw Offset $\\theta_t$ (°)", color=C_OURS)
        ax2.set_ylim(-75, 75)
        ax2.grid(True, alpha=0.35)

        ax2r = ax2.twinx()
        ax2r.spines["top"].set_visible(False)
        ax2r.plot(ts, spd, color=C_AMBER, lw=1.7, ls="--", label="True Speed $\\|v_t\\|$ (m/s)")
        ax2r.set_ylim(0, 7.5)
        if c_idx == 1:
            ax2r.set_ylabel("True 3D Speed $\\|v_t\\|$ (m/s)", color=C_AMBER)

        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.6, frameon=True, facecolor="white")

    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(out_dir / f"Fig8_TCMC_Internal_TimeSeries.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"[SAVED] {out_dir / 'Fig8_TCMC_Internal_TimeSeries.pdf'}")


if __name__ == "__main__":
    main()
