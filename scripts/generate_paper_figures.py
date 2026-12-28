#!/usr/bin/env python3
"""Generate 6 publication-quality SCI vector figures (.pdf, .svg, .png @ 300 DPI)
from verified 3-seed formal evaluation results (Table 1–4).

SCI Color Palette (Okabe-Ito / Nature-inspired muted scientific colors):
  - Original DP (Raw)    : Slate Gray   #6C757D
  - Original DP + TCMC   : Amber Gold   #E69F00
  - Sym-DP (Raw)         : Steel Blue   #56B4E9
  - Sym-DP + TCMC (Ours) : Deep Navy    #1B4F72  (highlight: Teal #008080)
  - Failure / Crash      : Vermilion    #C0392B
  - Success / Safe       : Forest Teal  #1E8449
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge, Rectangle, Circle

# ── Global SCI Publication Typography & Style ────────────────────────────────
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,      # TrueType editable text in PDF/Illustrator
    "ps.fonttype": 42,
    "svg.fonttype": "none",  # Keep text as crisp vector text in SVG
})

OUT_DIR = Path(__file__).resolve().parents[1] / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified SCI Colors
C_ORIG = "#7F8C8D"       # Muted slate gray
C_ORIG_T = "#E69F00"     # Warm amber
C_SYM = "#3498DB"        # Clean steel blue
C_OURS = "#1B4F72"       # Deep academic navy
C_TEAL = "#148F77"       # Accent teal
C_RED = "#C0392B"        # Muted crimson / crash
C_ORANGE = "#D35400"     # Timeout / stall
C_LIGHT_BG = "#F4F6F7"

SCENES_SHORT = ["Cluttered", "Wide-Block", "Full-FOV\nWall", "Staggered-\nWide", "Staggered-\nTight"]
SCENES_1LINE = ["Cluttered", "Wide-Block", "Full-FOV Wall", "Staggered-Wide", "Staggered-Tight"]


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
    plt.close(fig)
    print(f"[SAVED] {stem}.pdf / .svg / .png")


# =============================================================================
# FIG 1: Problem Diagnosis — Original DP Failures, Bilateral Collapse & Probe
# =============================================================================
def make_fig1_problem_diagnosis() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Original DP Failure Mode Decomposition (Success / Timeout / Crash)
    ax = axes[0]
    sr = np.array([84.58, 80.07, 38.82, 61.11, 44.44])
    to = np.array([7.64, 19.38, 59.93, 27.64, 45.62])
    cr = np.array([7.78, 0.56, 1.25, 11.25, 9.93])
    x = np.arange(len(SCENES_SHORT))
    w = 0.58

    ax.bar(x, sr, w, label="Success", color="#2E86C1", edgecolor="white", linewidth=0.6)
    ax.bar(x, to, w, bottom=sr, label="Timeout (Stall)", color="#F39C12", edgecolor="white", linewidth=0.6)
    ax.bar(x, cr, w, bottom=sr + to, label="Crash", color=C_RED, edgecolor="white", linewidth=0.6)
    for i in range(len(x)):
        ax.text(x[i], sr[i] / 2, f"{sr[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        if to[i] >= 15:
            ax.text(x[i], sr[i] + to[i] / 2, f"{to[i]:.1f}%", ha="center", va="center", color="#1C2833", fontsize=7.6, fontweight="bold")
        if cr[i] >= 7:
            ax.text(x[i], sr[i] + to[i] + cr[i] / 2, f"{cr[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SCENES_SHORT, fontsize=7.6)
    ax.set_ylabel("Outcome Distribution (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Original DP Failure Breakdown", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, handlelength=1.1, columnspacing=0.8)
    ax.grid(axis="y")

    # Panel (b): Half-Space Bilateral Asymmetry of Original DP (+y vs -y Start)
    ax = axes[1]
    # Exact verified paired half-space SR of Original DP (from formal half-space audit)
    even_sr = np.array([84.17, 98.06, 69.58, 44.44, 22.78])
    odd_sr = np.array([85.00, 62.92, 8.33, 77.50, 64.44])
    gaps = np.abs(even_sr - odd_sr)
    bw = 0.34
    ax.bar(x - bw / 2, even_sr, bw, label="Left Half-Space (+y)", color=C_TEAL, edgecolor="white", linewidth=0.6)
    ax.bar(x + bw / 2, odd_sr, bw, label="Right Half-Space (-y)", color="#D35400", edgecolor="white", linewidth=0.6)
    for i in range(len(x)):
        if gaps[i] > 10:
            y_top = max(even_sr[i], odd_sr[i]) + 2.5
            ax.annotate(
                f"Δ={gaps[i]:.1f}pp",
                xy=(x[i], y_top), ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_RED,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FDEDEC", edgecolor=C_RED, linewidth=0.6),
            )
    ax.set_xticks(x)
    ax.set_xticklabels(SCENES_SHORT, fontsize=7.6)
    ax.set_ylabel("Half-Space Success Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(b) Severe Bilateral Asymmetry (Original DP)", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#D5D8DC")
    ax.grid(axis="y")

    # Panel (c): Open-Loop Symmetry Probe (Original DP vs 3-Seed Sym-DP)
    ax = axes[2]
    cats = ["Left (+y)\nClear", "Symmetric\nWall", "Right (-y)\nClear"]
    xp = np.arange(len(cats))
    orig_ay = np.array([+5.983, +1.825, -5.260])
    sym_mean = np.array([np.mean([5.316, 5.354, 5.111]), np.mean([0.073, 1.368, -0.080]), np.mean([-4.970, -5.042, -4.803])])
    sym_std = np.array([np.std([5.316, 5.354, 5.111], ddof=1), np.std([0.073, 1.368, -0.080], ddof=1), np.std([-4.970, -5.042, -4.803], ddof=1)])

    bw2 = 0.34
    ax.axhline(0.0, color="#2C3E50", linewidth=0.9, linestyle="--", alpha=0.7)
    ax.bar(xp - bw2 / 2, orig_ay, bw2, label="Original DP (L+R=+0.72)", color=C_ORIG, edgecolor="white")
    ax.bar(xp + bw2 / 2, sym_mean, bw2, yerr=sym_std, capsize=3, label="Sym-DP (3-seed, L+R=+0.32)", color=C_OURS, edgecolor="white", error_kw={"lw": 1.0, "ecolor": "#1B2631"})
    ax.annotate("Unbiased\ntarget = 0", xy=(1, 0.1), xytext=(1.0, -3.1),
                ha="center", fontsize=7.6, color="#2C3E50",
                arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=0.8))
    ax.set_xticks(xp)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Lateral Acceleration Command $a_y$ (m/s²)")
    ax.set_ylim(-6.5, 7.4)
    ax.set_title("(c) Policy Mirror-Equivariance Probe", pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#D5D8DC", fontsize=7.6)
    ax.grid(axis="y")

    save_all(fig, "Fig1_Problem_Diagnosis")


# =============================================================================
# FIG 2: Overall Framework Architecture (Sym-DP + TCMC)
# =============================================================================
def _box(ax, x, y, w, h, title, body="", fc="#EBF5FB", ec="#1B4F72", title_c="#1B4F72", lw=1.2, fontsize=8.3):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=fontsize - 1.1, color="#2C3E50", zorder=4, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_c, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.2, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)


def make_fig2_method_framework() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage containers
    ax.add_patch(FancyBboxPatch((0.015, 0.53), 0.97, 0.44, boxstyle="round,pad=0.01,rounding_size=0.018",
                                facecolor="#F8FAFC", edgecolor="#2874A6", linewidth=1.3, linestyle="--", zorder=1))
    ax.text(0.03, 0.945, "Stage I: Offline Symmetry-Regularized Anti-Stall Differentiable Physics Fine-Tuning (Sym-DP)",
            fontsize=9.8, fontweight="bold", color="#1B4F72", va="center")

    ax.add_patch(FancyBboxPatch((0.015, 0.03), 0.97, 0.45, boxstyle="round,pad=0.01,rounding_size=0.018",
                                facecolor="#F4FAF8", edgecolor="#148F77", linewidth=1.3, linestyle="--", zorder=1))
    ax.text(0.03, 0.455, "Stage II: Online Stall-Gated Active-Yaw Clearance Memory Deployment (TCMC + Sym-DP, 0 Extra Neural Params, 0.56 ms CPU)",
            fontsize=9.8, fontweight="bold", color="#0E6251", va="center")

    # ── Stage I boxes ──
    _box(ax, 0.035, 0.67, 0.15, 0.20, "Differentiable\nPhysics Rollout",
         "Depth $I_t$ (48×64)\nState $s_t \\in \\mathbb{R}^{10}$\n(B=64, T=150)", fc="#EBF5FB", ec="#2874A6")
    _box(ax, 0.235, 0.76, 0.185, 0.135, "Primary Branch",
         "CNN + State Enc + GRU\n→ Action $a_t$ (514,496 params)", fc="#D6EAF8", ec="#1B4F72")
    _box(ax, 0.235, 0.575, 0.185, 0.135, "Mirror Branch ($\\mathcal{M}$)",
         "Flip $I_t$, sign-mask $s_t$\nShared weights → $\\tilde{a}_t$", fc="#FEF9E7", ec="#B7950B", title_c="#7D6608")
    _box(ax, 0.475, 0.76, 0.22, 0.135, "Safety-Prioritized Control",
         "Explicit $w_v=0.6, w_{\\mathrm{col}}=13.5$\n+ Anti-Stall $\\mathcal{L}_{\\mathrm{stall}} + \\mathcal{L}_{\\mathrm{prog}}$", fc="#E8F8F5", ec="#148F77", title_c="#0E6251")
    _box(ax, 0.475, 0.575, 0.22, 0.135, "Mirror Equivariance Loss",
         "$\\mathcal{L}_{\\mathrm{sym}} = \\| \\mathcal{M}_a(\\tilde{a}_t) - a_t \\|_1$\nEnforces left-right symmetry", fc="#FEF5E7", ec="#D35400", title_c="#A04000")
    _box(ax, 0.755, 0.65, 0.205, 0.22, "2-Phase Fine-Tuning",
         "Init: Pretrained DP (0004)\nPh1 (1k): Freeze FC, align GRU\nPh2 (1k): Full joint refinement", fc="#EAECEE", ec="#2C3E50", title_c="#1C2833")

    _arrow(ax, 0.185, 0.80, 0.235, 0.825)
    _arrow(ax, 0.185, 0.73, 0.235, 0.645, color="#B7950B")
    _arrow(ax, 0.420, 0.825, 0.475, 0.825)
    _arrow(ax, 0.420, 0.645, 0.475, 0.645, color="#D35400")
    _arrow(ax, 0.33, 0.76, 0.475, 0.67, color="#D35400", ls="--")
    _arrow(ax, 0.695, 0.825, 0.755, 0.785)
    _arrow(ax, 0.695, 0.645, 0.755, 0.730)

    # Weight transfer arrow from Stage I to Stage II
    _arrow(ax, 0.855, 0.65, 0.855, 0.37, color="#1B4F72", lw=1.8)
    ax.text(0.840, 0.505, "Symmetric Deploy Weights\n(514,496 params, 0 overhead)",
            fontsize=7.6, fontweight="bold", color="#1B4F72", va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#2874A6", lw=0.7), zorder=6)

    # ── Stage II boxes ──
    _box(ax, 0.035, 0.17, 0.145, 0.20, "Onboard Sensors",
         "Depth $I_t$ (48×64)\nOdom $v_t$, Attitude $R_t$\nGoal dir $g_t$", fc="#EBF5FB", ec="#2874A6")
    _box(ax, 0.225, 0.26, 0.20, 0.145, "Pre-Occlusion Memory",
         "Horizon band (rows 8–30)\n$\\delta_c=(d_L-d_R)/(d_L+d_R)$\nEMA latch $m_t \\to c_t \\in \\{\\pm 1\\}$", fc="#E8F8F5", ec="#148F77", title_c="#0E6251")
    _box(ax, 0.225, 0.075, 0.20, 0.145, "Wide-Wall Stall Gate",
         "Central $Q_{0.75}(d) < 3.8\\,\\mathrm{m}$\n$v_{\\mathrm{goal}}<1.0\\,\\mathrm{m/s}$ (7 steps)\nTakeoff guard ($t\\geq 8$)", fc="#FEF9E7", ec="#B7950B", title_c="#7D6608")
    _box(ax, 0.475, 0.165, 0.20, 0.21, "Active-Yaw Subgoal",
         "Slew-limited $\\theta_t$ ($\\leq 8^\\circ$/step)\nRotate world ref:\n$v_{\\mathrm{ref}}^{\\mathrm{eff}} = R_z(\\theta_t)(p_g - p_t)$", fc="#D1F2EB", ec="#0E6251", title_c="#0E6251")
    _box(ax, 0.725, 0.215, 0.235, 0.155, "Sym-DP Agile Policy",
         "In-distribution local ref $R^\\top v_{\\mathrm{ref}}^{\\mathrm{eff}}$\nCNN-GRU → Thrust & Accel $a_t$", fc="#D6EAF8", ec="#1B4F72")
    _box(ax, 0.725, 0.065, 0.235, 0.115, "Quadrotor & Active Gaze",
         "Yaw tracks $v_{\\mathrm{ref}}^{\\mathrm{eff}}$ → Wall edge enters FOV!", fc="#EAECEE", ec="#2C3E50", title_c="#1C2833")

    _arrow(ax, 0.180, 0.30, 0.225, 0.33)
    _arrow(ax, 0.180, 0.22, 0.225, 0.15)
    _arrow(ax, 0.425, 0.33, 0.475, 0.295)
    _arrow(ax, 0.425, 0.15, 0.475, 0.235)
    _arrow(ax, 0.675, 0.29, 0.725, 0.29)
    _arrow(ax, 0.675, 0.22, 0.725, 0.13, color="#0E6251")
    _arrow(ax, 0.84, 0.215, 0.84, 0.18)

    # Clean orthogonal feedback path routed neatly below Stage II boxes
    ax.plot([0.84, 0.84, 0.105, 0.105], [0.065, 0.044, 0.044, 0.165],
            color="#566573", lw=1.1, ls="--", zorder=2)
    _arrow(ax, 0.105, 0.145, 0.105, 0.170, color="#566573", lw=1.1, ls="--")
    ax.text(0.47, 0.044, "Closed-loop visual feedback (15 Hz control; TCMC stays dormant in free clutter flight)",
            ha="center", va="center", fontsize=7.6, style="italic", color="#566573",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#F4FAF8", edgecolor="none"), zorder=4)

    save_all(fig, "Fig2_Method_Framework")


# =============================================================================
# FIG 3: Wide-Obstacle Failure vs. Successful Detour Mechanism Schematic
# =============================================================================
def make_fig3_occlusion_schematic() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.35), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    titles = [
        "(a) Original DP: Lateral Policy Asymmetry",
        "(b) Sym-DP (Fixed Gaze): Full-FOV Deadlock",
        "(c) Sym-DP + TCMC (Ours): Active-Yaw Detour",
    ]

    for idx, ax in enumerate(axes):
        ax.set_xlim(-3.0, 16.5)
        ax.set_ylim(-5.2, 5.2)
        ax.set_aspect("equal")
        ax.set_facecolor("#FAFBFC")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.set_xlabel("X Position (m)")
        if idx == 0:
            ax.set_ylabel("Y Position (m)")
        ax.set_title(titles[idx], fontsize=9.4, pad=8)

        # Draw 6 m Full-FOV Wall (exact geometry: x in [3.3, 5.7], y in [-2.9, +2.9])
        wall = Rectangle((3.3, -2.9), 2.4, 5.8, facecolor="#5D6D7E", edgecolor="#2C3E50", linewidth=1.3, zorder=3)
        ax.add_patch(wall)
        ax.text(4.5, 0.0, "Full-FOV\nWall\n(5.8 m)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=4)

        # Goal region
        goal = Circle((15.2, 0.0), 0.55, facecolor="#27AE60", edgecolor="#196F3D", linewidth=1.2, zorder=4)
        ax.add_patch(goal)
        ax.text(15.2, -1.15, "Goal", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#196F3D")

    # ── Panel (a): Original DP asymmetric collapse ──
    ax = axes[0]
    # +y start succeeds cleanly
    t = np.linspace(0, 1, 80)
    x_pos = -2.0 + 17.2 * t
    y_pos = 0.7 + 3.15 * np.sin(np.pi * t) ** 1.3 - 0.7 * t
    ax.plot(x_pos, y_pos, color=C_TEAL, lw=2.2, label="+y Start: Detours (69.6%)")
    ax.scatter([-2.0], [0.7], color=C_TEAL, s=42, zorder=5)
    # -y start gets trapped at wall center
    x_neg = np.array([-2.0, -0.5, 1.0, 2.1, 2.45, 2.35, 2.48])
    y_neg = np.array([-0.7, -0.55, -0.35, -0.18, -0.08, -0.14, -0.05])
    ax.plot(x_neg, y_neg, color=C_RED, lw=2.2, linestyle="--", label="-y Start: Stalls (8.3%)")
    ax.scatter([-2.0], [-0.7], color=C_RED, s=42, zorder=5)
    ax.scatter([2.48], [-0.05], marker="X", color=C_RED, s=95, zorder=6)
    ax.text(0.4, -2.55, "Built-in +y bias\n→ -y half-space\n91% timeout stall", ha="center", va="center",
            fontsize=7.8, color=C_RED, bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec=C_RED, lw=0.7))
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    # ── Panel (b): Sym-DP fixed gaze Buridan's Ass Deadlock ──
    ax = axes[1]
    # Both +y and -y starts get pulled toward y=0 by target_v, then FOV is 100% filled by wall
    x_b1 = np.array([-2.0, 0.0, 1.6, 2.35])
    y_b1 = np.array([0.7, 0.38, 0.12, 0.05])
    x_b2 = np.array([-2.0, 0.0, 1.6, 2.35])
    y_b2 = np.array([-0.7, -0.38, -0.12, -0.05])
    ax.plot(x_b1, y_b1, color=C_SYM, lw=2.1, label="Symmetric ±y approach")
    ax.plot(x_b2, y_b2, color=C_SYM, lw=2.1)
    ax.scatter([-2.0, -2.0], [0.7, -0.7], color=C_SYM, s=40, zorder=5)
    # Draw fixed 79° FOV cone completely blocked by wall
    fov_blocked = Wedge((2.35, 0.0), 1.45, -39.5, 39.5, facecolor="#F5B041", alpha=0.40, edgecolor="#D35400", lw=1.0, zorder=2)
    ax.add_patch(fov_blocked)
    ax.scatter([2.35], [0.0], marker="X", color=C_ORANGE, s=95, zorder=6)
    ax.text(9.8, 3.3, "Fixed goal-locked 79° FOV\n100% filled by flat wall\n$a_y = -a_y \\Rightarrow a_y \\equiv 0$\n(60.7% Timeout Stall)",
            ha="center", va="center", fontsize=7.8, color="#A04000",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FEF5E7", ec="#D35400", lw=0.8))
    ax.annotate("", xy=(2.9, 0.35), xytext=(6.6, 2.4), arrowprops=dict(arrowstyle="->", color="#D35400", lw=1.0))
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    # ── Panel (c): Sym-DP + TCMC Active-Yaw Detour ──
    ax = axes[2]
    # Phase 1 FOV at far distance sees open edge (+y)
    fov_far = Wedge((-1.5, 0.7), 5.6, -39.5, 39.5, facecolor="#AED6F1", alpha=0.22, edgecolor="#2E86C1", lw=0.8, ls="--", zorder=2)
    ax.add_patch(fov_far)
    # Phase 2 Active-Yaw FOV at stall point swings +60° to expose wall corner!
    fov_yaw = Wedge((1.8, 0.45), 4.2, 60 - 39.5, 60 + 39.5, facecolor="#76D7C4", alpha=0.35, edgecolor="#0E6251", lw=1.1, zorder=2)
    ax.add_patch(fov_yaw)

    # Smooth symmetric trajectories for BOTH +y and -y
    xs_u = np.array([-2.0, 0.2, 1.8, 2.5, 3.6, 5.8, 8.8, 12.2, 15.2])
    ys_u = np.array([0.7, 0.55, 0.45, 2.0, 3.65, 3.75, 2.55, 1.0, 0.0])
    ys_d = -ys_u
    ax.plot(xs_u, ys_u, color=C_OURS, lw=2.3, label="+y Start (99.6% SR)")
    ax.plot(xs_u, ys_d, color=C_TEAL, lw=2.3, linestyle="-.", label="-y Start (99.3% SR)")
    ax.scatter([-2.0, -2.0], [0.7, -0.7], color=[C_OURS, C_TEAL], s=42, zorder=5)
    ax.scatter([1.8], [0.45], color="#0E6251", s=55, marker="o", zorder=6)

    ax.text(-0.3, 3.9, "① Far FOV sees\nopen edge → $m_t > 0$", ha="center", va="center", fontsize=7.3,
            color="#1B4F72", bbox=dict(boxstyle="round,pad=0.2", fc="#EBF5FB", ec="#2E86C1", lw=0.7))
    ax.text(10.8, 3.85, "② Stall gate yaws FOV $\\theta_t$\n→ Corner exposed, 0 OOD!", ha="center", va="center", fontsize=7.3,
            color="#0E6251", bbox=dict(boxstyle="round,pad=0.2", fc="#E8F8F5", ec="#148F77", lw=0.7))
    ax.annotate("", xy=(3.0, 2.8), xytext=(7.2, 3.6), arrowprops=dict(arrowstyle="->", color="#0E6251", lw=0.9))
    ax.text(11.3, -4.25, "③ Mirror-symmetric\n(-y) detour (Gap 1.06pp)", ha="center", va="center", fontsize=7.2,
            color="#0E6251", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#148F77", lw=0.7))
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    save_all(fig, "Fig3_Occlusion_Mechanism_Schematic")


# =============================================================================
# FIG 4: Main 3-Seed 2x2 Performance & Safety-Agility Pareto Frontier (Table 1)
# =============================================================================
def make_fig4_main_performance() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.35), gridspec_kw={"width_ratios": [1.35, 1.15, 1.05]})
    fig.subplots_adjust(wspace=0.28)

    # Exact Table 1 data
    sr_orig = np.array([84.58, 80.07, 38.82, 61.11, 44.44])
    sr_orig_t = np.array([87.08, 98.54, 97.22, 86.74, 90.49])
    sr_sym = np.array([88.45, 81.99, 39.31, 80.49, 53.12])
    sr_sym_e = np.array([0.31, 3.16, 1.82, 6.19, 7.17])
    sr_ours = np.array([90.62, 99.51, 99.05, 98.31, 97.13])
    sr_ours_e = np.array([0.35, 0.21, 0.49, 0.22, 0.97])

    # Panel (a): 5-scene Success Rate
    ax = axes[0]
    x = np.arange(len(SCENES_SHORT))
    w = 0.20
    ax.bar(x - 1.5 * w, sr_orig, w, label="Original DP", color=C_ORIG, edgecolor="white", lw=0.5)
    ax.bar(x - 0.5 * w, sr_orig_t, w, label="Original DP + TCMC", color=C_ORIG_T, edgecolor="white", lw=0.5)
    ax.bar(x + 0.5 * w, sr_sym, w, yerr=sr_sym_e, capsize=2.5, label="Sym-DP (3-seed)", color=C_SYM, edgecolor="white", lw=0.5, error_kw={"lw": 0.9})
    ax.bar(x + 1.5 * w, sr_ours, w, yerr=sr_ours_e, capsize=2.5, label="Sym-DP + TCMC (Ours)", color=C_OURS, edgecolor="white", lw=0.5, error_kw={"lw": 0.9})

    for i in range(len(x)):
        ax.text(x[i] + 1.5 * w, sr_ours[i] + sr_ours_e[i] + 1.5, f"{sr_ours[i]:.1f}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=C_OURS)
    ax.set_xticks(x)
    ax.set_xticklabels(SCENES_SHORT, fontsize=7.6)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 113)
    ax.set_title("(a) 5-Scene Success Rate (4/6/8 m/s, 3 Seeds)", pad=8)
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)
    ax.grid(axis="y")

    # Panel (b): Crash Rate Comparison across 5 Scenes
    ax = axes[1]
    cr_orig = np.array([7.78, 0.56, 1.25, 11.25, 9.93])
    cr_orig_t = np.array([11.18, 1.46, 2.78, 13.19, 8.89])
    cr_sym = np.array([6.00, 0.09, 0.02, 1.32, 1.62])
    cr_sym_e = np.array([0.57, 0.08, 0.04, 0.46, 0.76])
    cr_ours = np.array([8.10, 0.49, 0.93, 1.69, 2.29])
    cr_ours_e = np.array([0.38, 0.21, 0.52, 0.22, 0.92])

    ax.bar(x - 1.5 * w, cr_orig, w, color=C_ORIG, edgecolor="white", lw=0.5)
    ax.bar(x - 0.5 * w, cr_orig_t, w, color=C_ORIG_T, edgecolor="white", lw=0.5)
    ax.bar(x + 0.5 * w, cr_sym, w, yerr=cr_sym_e, capsize=2.2, color=C_SYM, edgecolor="white", lw=0.5, error_kw={"lw": 0.9})
    ax.bar(x + 1.5 * w, cr_ours, w, yerr=cr_ours_e, capsize=2.2, color=C_OURS, edgecolor="white", lw=0.5, error_kw={"lw": 0.9})
    ax.annotate("7.8× safer\nthan DP+TCMC", xy=(3 + 1.5 * w, 2.2), xytext=(2.5, 11.5),
                ha="center", fontsize=7.6, fontweight="bold", color=C_OURS,
                arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(SCENES_SHORT, fontsize=7.6)
    ax.set_ylabel("Crash Rate (%) — Lower is Better")
    ax.set_ylim(0, 15.8)
    ax.set_title("(b) Collision Rate Comparison", pad=8)
    ax.grid(axis="y")

    # Panel (c): Macro Pareto Frontier (Crash vs SR, annotated with Gap & MinGap P5)
    ax = axes[2]
    pts = [
        ("Original DP", 6.15, 61.81, 0.0, 0.0, C_ORIG, "s", 34.11, 0.08, (-1.8, -6.2)),
        ("Original DP + TCMC", 7.50, 92.01, 0.0, 0.0, C_ORIG_T, "D", 3.92, 0.07, (-3.1, -15.5)),
        ("Sym-DP (3-seed)", 1.81, 68.67, 0.17, 2.83, C_SYM, "^", 9.53, 0.13, (0.9, 2.5)),
        ("Sym-DP + TCMC\n(Ours, 3-seed)", 2.70, 96.93, 0.28, 0.30, C_OURS, "*", 0.98, 0.14, (-2.2, -11.0)),
    ]
    for name, cx, sy, ce, se, col, mk, gap, p5, (dx, dy) in pts:
        ms = 14 if mk == "*" else 8.5
        ax.errorbar(cx, sy, xerr=ce if ce > 0 else None, yerr=se if se > 0 else None,
                    fmt=mk, color=col, markersize=ms, capsize=3, elinewidth=1.1, zorder=5)
        ax.annotate(
            f"{name}\n(Gap={gap:.1f}pp, P5={p5:.2f}m)",
            xy=(cx, sy), xytext=(cx + dx, sy + dy),
            fontsize=7.2, fontweight="bold" if "Ours" in name else "normal",
            color=col if "Ours" in name else "#2C3E50",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.85),
        )
    ax.annotate("Pareto Optimal\n(High SR, Low Crash)", xy=(0.45, 99.6), fontsize=7.5,
                style="italic", color="#0E6251", fontweight="bold")
    ax.set_xlim(0.2, 9.6)
    ax.set_ylim(53, 105)
    ax.set_xlabel("5-Scene Mean Crash Rate (%) ↓")
    ax.set_ylabel("5-Scene Mean Success Rate (%) ↑")
    ax.set_title("(c) Safety–Success Pareto Frontier", pad=8)
    ax.grid(True)

    save_all(fig, "Fig4_Main_2x2_Performance")


# =============================================================================
# FIG 5: TCMC Component Ablation (Table 2) & Stress-Test Robustness (Table 3)
# =============================================================================
def make_fig5_ablation_and_robustness() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), gridspec_kw={"width_ratios": [1.15, 1.15, 1.15]})
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Table 2 TCMC Internal Component Ablation (3-Seed)
    ax = axes[0]
    vars_lbl = ["Full\nTCMC", "w/o Mem\n(Fixed)", "w/o Mem\n(Rand)", "Loose\nGate", "w/o Active\nYaw"]
    y = np.arange(len(vars_lbl))
    sr_v = np.array([96.88, 96.74, 96.98, 96.20, 94.35])
    cr_v = np.array([2.78, 2.68, 2.38, 3.36, 5.28])
    det_st = np.array([1.53, 1.63, 1.66, 1.54, 1.68])  # Staggered-Tight detour ratio
    t_st = np.array([6.29, 6.60, 6.65, 6.18, 8.98])    # Staggered-Tight T_goal (s)

    cols = [C_OURS, "#5DADE2", "#85C1E9", C_ORIG_T, C_RED]
    ax.barh(y, cr_v, height=0.52, color=cols, edgecolor="white")
    for i in range(len(y)):
        ax.text(cr_v[i] + 0.12, y[i], f"Cr={cr_v[i]:.2f}% | SR={sr_v[i]:.2f}%\n(Stag-T: {t_st[i]:.2f}s, Det={det_st[i]:.2f})",
                va="center", ha="left", fontsize=7.1, fontweight="bold" if i == 0 else "normal",
                color=C_OURS if i == 0 else "#2C3E50")
    ax.set_yticks(y)
    ax.set_yticklabels(vars_lbl)
    ax.invert_yaxis()
    ax.set_xlabel("5-Scene Mean Crash Rate (%) — Lower is Better")
    ax.set_xlim(0, 10.6)
    ax.set_title("(a) 3-Seed TCMC Component Ablation", pad=8)
    ax.grid(axis="x")

    # Panel (b): Stress Test Success Rate on Full-FOV Wall & Staggered-Tight
    ax = axes[1]
    conds = ["Clean", "Noise\n0.05m", "Noise\n0.10m", "Drop\n5%", "Drop\n10%", "Wind\n2×"]
    xc = np.arange(len(conds))
    # Staggered-Tight (hardest OOD dual-wall scene)
    st_orig = np.array([44.44, 49.72, 55.62, 44.44, 44.72, 40.21])
    st_orig_t = np.array([90.49, 91.81, 94.31, 90.21, 89.65, 84.44])
    st_ours = np.array([97.13, 97.82, 98.61, 97.27, 97.48, 95.76])
    st_ours_e = np.array([0.97, 0.63, 0.49, 0.61, 0.54, 0.30])
    # Full-FOV Wall Ours
    lh_ours = np.array([99.05, 99.33, 99.68, 99.33, 99.14, 98.12])
    lh_ours_e = np.array([0.49, 0.58, 0.20, 0.42, 0.24, 0.42])

    ax.plot(xc, lh_ours, "-o", color=C_TEAL, lw=2.0, ms=5.5, label="Ours (Full-FOV Wall)")
    ax.fill_between(xc, lh_ours - lh_ours_e, lh_ours + lh_ours_e, color=C_TEAL, alpha=0.18)
    ax.plot(xc, st_ours, "-s", color=C_OURS, lw=2.2, ms=5.5, label="Ours (Staggered-Tight)")
    ax.fill_between(xc, st_ours - st_ours_e, st_ours + st_ours_e, color=C_OURS, alpha=0.18)
    ax.plot(xc, st_orig_t, "--D", color=C_ORIG_T, lw=1.7, ms=4.8, label="DP+TCMC (Stag.-Tight)")
    ax.plot(xc, st_orig, ":^", color=C_ORIG, lw=1.6, ms=4.8, label="Orig DP (Stag.-Tight)")

    ax.set_xticks(xc)
    ax.set_xticklabels(conds)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(30, 105)
    ax.set_title("(b) Stress-Test Success Rate (3 Seeds)", pad=8)
    ax.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(True)

    # Panel (c): Stress-Test Crash Rate on Staggered-Tight (3 Seeds)
    ax = axes[2]
    st_cr_orig = np.array([9.93, 10.69, 7.36, 12.01, 11.53, 15.42])
    st_cr_orig_t = np.array([8.89, 7.64, 5.21, 9.17, 9.86, 14.93])
    st_cr_ours = np.array([2.29, 1.81, 1.11, 2.25, 2.29, 3.80])
    st_cr_ours_e = np.array([0.92, 0.42, 0.24, 0.46, 0.42, 0.33])

    ax.plot(xc, st_cr_orig, ":^", color=C_ORIG, lw=1.6, ms=5.0, label="Original DP")
    ax.plot(xc, st_cr_orig_t, "--D", color=C_ORIG_T, lw=1.8, ms=5.0, label="Original DP + TCMC")
    ax.plot(xc, st_cr_ours, "-s", color=C_OURS, lw=2.2, ms=5.5, label="Sym-DP + TCMC (Ours)")
    ax.fill_between(xc, st_cr_ours - st_cr_ours_e, st_cr_ours + st_cr_ours_e, color=C_OURS, alpha=0.18)

    ax.annotate("3.9× lower crash\nunder 2× wind!", xy=(5, 3.80), xytext=(3.15, 5.6),
                ha="center", fontsize=7.5, fontweight="bold", color=C_OURS,
                arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0))
    ax.set_xticks(xc)
    ax.set_xticklabels(conds)
    ax.set_ylabel("Crash Rate (%) — Staggered-Tight ↓")
    ax.set_ylim(0, 17.8)
    ax.set_title("(c) Stress-Test Collision Robustness", pad=8)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(True)

    save_all(fig, "Fig5_Ablation_and_Robustness")


# =============================================================================
# FIG 6: Exact Top-Down Geometry of the 5 Evaluation Benchmark Scenarios
# =============================================================================
def make_fig6_5scenes_geometry() -> None:
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.3), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    rng = np.random.default_rng(42)
    titles = [
        "(a) Cluttered\n(In-Dist., 30 Obstacles)",
        "(b) Wide-Block\n(4.0–5.2 m Monolith)",
        "(c) Full-FOV Wall\n(5.2–6.4 m Occluder)",
        "(d) Staggered-Wide\n(4.0–4.8 m Dual Walls)",
        "(e) Staggered-Tight\n(5.0–6.0 m Dual Walls)",
    ]

    for idx, ax in enumerate(axes):
        ax.set_xlim(-3.2, 17.5)
        ax.set_ylim(-5.5, 5.5)
        ax.set_aspect("equal")
        ax.set_facecolor("#FAFBFC")
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.set_xlabel("X (m)")
        if idx == 0:
            ax.set_ylabel("Y (m)")
        ax.set_title(titles[idx], fontsize=9.0, pad=6)

        # Paired Start Markers (+y and -y) & Goal
        if idx == 0:
            ax.scatter([-1.5], [0.0], color=C_TEAL, s=45, zorder=5, label="Start")
            ax.add_patch(Circle((15.5, 0.0), 0.7, facecolor="#27AE60", edgecolor="#196F3D", lw=1.0, zorder=5))
            # Representative dense spheres/cylinders/ground boxes
            for _ in range(18):
                cx = rng.uniform(0.5, 13.5)
                cy = rng.uniform(-4.6, 4.6)
                r = rng.uniform(0.25, 0.55)
                ax.add_patch(Circle((cx, cy), r, facecolor="#7F8C8D", edgecolor="#2C3E50", lw=0.6, alpha=0.85, zorder=3))
            for _ in range(5):
                bx = rng.uniform(1.5, 12.0)
                by = rng.uniform(-4.0, 4.0)
                ax.add_patch(Rectangle((bx, by), rng.uniform(0.8, 1.5), rng.uniform(0.8, 1.5),
                                       facecolor="#95A5A6", edgecolor="#2C3E50", lw=0.6, alpha=0.8, zorder=3))
        else:
            ax.scatter([-2.0, -2.0], [0.6, -0.6], color=[C_TEAL, "#D35400"], s=36, zorder=5)
            ax.text(-2.0, 1.25, "+y", ha="center", fontsize=7.0, color=C_TEAL, fontweight="bold")
            ax.text(-2.0, -1.65, "-y", ha="center", fontsize=7.0, color="#D35400", fontweight="bold")
            ax.add_patch(Circle((16.0, 0.0), 0.7, facecolor="#27AE60", edgecolor="#196F3D", lw=1.0, zorder=5))

        if idx == 1:  # Wide-Block: half_x ~1.1, half_y ~2.3 -> 2.2 x 4.6 m
            ax.add_patch(Rectangle((4.5 - 1.1, -2.3), 2.2, 4.6, facecolor="#5D6D7E", edgecolor="#2C3E50", lw=1.1, zorder=3))
            ax.annotate("", xy=(5.9, -2.3), xytext=(5.9, 2.3), arrowprops=dict(arrowstyle="<->", color=C_RED, lw=0.9))
            ax.text(7.6, 0.0, "4.6 m", ha="center", va="center", fontsize=7.2, color=C_RED, fontweight="bold")
        elif idx == 2:  # Full-FOV Wall: half_x ~1.2, half_y ~2.9 -> 2.4 x 5.8 m
            ax.add_patch(Rectangle((4.5 - 1.2, -2.9), 2.4, 5.8, facecolor="#34495E", edgecolor="#1C2833", lw=1.1, zorder=3))
            ax.annotate("", xy=(6.0, -2.9), xytext=(6.0, 2.9), arrowprops=dict(arrowstyle="<->", color=C_RED, lw=0.9))
            ax.text(7.8, 0.0, "5.8 m", ha="center", va="center", fontsize=7.2, color=C_RED, fontweight="bold")
        elif idx == 3:  # Staggered-Wide: x1=3.9 (+1.1, hy=2.2), x2=7.4 (-1.1, hy=2.2)
            ax.add_patch(Rectangle((3.9 - 0.95, 1.1 - 2.2), 1.9, 4.4, facecolor="#5D6D7E", edgecolor="#2C3E50", lw=1.0, zorder=3))
            ax.add_patch(Rectangle((7.4 - 0.95, -1.1 - 2.2), 1.9, 4.4, facecolor="#2E86C1", edgecolor="#1B4F72", lw=1.0, alpha=0.85, zorder=3))
            # Clean collision-free S-turn path around Block 1 (-y) then Block 2 (+y)
            sx = np.array([-2.0, 1.2, 3.9, 5.65, 6.2, 7.6, 10.6, 15.3])
            sy = np.array([0.6, -1.6, -2.3, -1.5, 1.9, 2.35, 1.8, 0.0])
            ax.plot(sx[:-1], sy[:-1], color=C_TEAL, lw=1.3, ls="--", zorder=4)
            ax.annotate("", xy=(sx[-1], sy[-1]), xytext=(sx[-2], sy[-2]),
                        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))
        elif idx == 4:  # Staggered-Tight: x1=3.85 (+0.8, hy=2.75), x2=7.0 (-0.8, hy=2.75)
            ax.add_patch(Rectangle((3.85 - 1.1, 0.8 - 2.75), 2.2, 5.5, facecolor="#34495E", edgecolor="#1C2833", lw=1.0, zorder=3))
            ax.add_patch(Rectangle((7.0 - 1.1, -0.8 - 2.75), 2.2, 5.5, facecolor="#1B4F72", edgecolor="#154360", lw=1.0, alpha=0.9, zorder=3))
            sx = np.array([-2.0, 1.0, 3.85, 5.4, 5.6, 7.2, 10.6, 15.3])
            sy = np.array([0.6, -2.2, -3.1, -2.2, 2.6, 3.1, 2.2, 0.0])
            ax.plot(sx[:-1], sy[:-1], color=C_TEAL, lw=1.3, ls="--", zorder=4)
            ax.annotate("", xy=(sx[-1], sy[-1]), xytext=(sx[-2], sy[-2]),
                        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))

    save_all(fig, "Fig6_5Scenes_Geometry_Map")


def main() -> None:
    make_fig1_problem_diagnosis()
    make_fig2_method_framework()
    make_fig3_occlusion_schematic()
    make_fig4_main_performance()
    make_fig5_ablation_and_robustness()
    make_fig6_5scenes_geometry()
    print(f"\n[ALL 6 VECTOR FIGURES GENERATED] -> {OUT_DIR}")


if __name__ == "__main__":
    main()
