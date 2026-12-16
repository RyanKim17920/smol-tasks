"""Generate Figure 6: Controlled 150M (20/30/40 TPP WSD) Reference Comparison + 70M-to-4B Capability Emergence."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/ryankim/Desktop/CODING/papers/smol-tasks")
RDIR = ROOT / "results/paper_final"
FDIR = ROOT / "paper/figures"
FDIR.mkdir(parents=True, exist_ok=True)

BG = "#fbfaf7"
INK = "#1a1a1a"
QUIET = "#5f5f5f"
GRID = "#e8e6df"

BLUE = "#2d5d8c"
RED = "#a2443a"
GREEN = "#3b7445"
OCHRE = "#8f6210"
PURPLE = "#6b4c8a"
SLATE = "#6b7280"

mpl.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#b8b4aa",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})

tpps = [20, 30, 40]
v_nll, m_nll, v_pm, m_pm = [], [], [], []
for t in tpps:
    dv = json.load(open(RDIR / f"ref150m_vanilla2017_lr6e4_{t}tpp.json"))
    dm = json.load(open(RDIR / f"ref150m_modern2026_{t}tpp.json"))
    v_nll.append(dv["final_val_nll"])
    m_nll.append(dm["final_val_nll"])
    v_pm.append(dv["final_all18"]["_mean"] * 100)
    m_pm.append(dm["final_all18"]["_mean"] * 100)

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})
fig.subplots_adjust(left=0.055, right=0.895, top=0.84, bottom=0.17, wspace=0.30)

# --- Panel A: Controlled 150M Val NLL across 20/30/40 TPP ---
ax = axes[0]
ax.plot(tpps, v_nll, "-o", color=RED, lw=2.3, ms=6.2, label="Classic Pre-LN (6e-4)")
ax.plot(tpps, m_nll, "-s", color=BLUE, lw=2.5, ms=6.2, label="Modern-2026-Dense")
for x, yv, ym in zip(tpps, v_nll, m_nll):
    ax.text(x, yv + 0.015, f"{yv:.3f}", ha="center", va="bottom", fontsize=8.6, color=RED, fontweight="bold")
    ax.text(x, ym - 0.018, f"{ym:.3f}", ha="center", va="top", fontsize=8.6, color=BLUE, fontweight="bold")
ax.axhline(m_nll[0], color=BLUE, ls=":", lw=1.0, alpha=0.55)
ax.annotate(
    ">2x token\nefficiency",
    xy=(40, m_nll[0]),
    xytext=(31.5, 3.055),
    fontsize=8.6,
    color=BLUE,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
)
ax.set_title("A. Controlled 150M Val NLL (WSD)", loc="left", fontweight="bold", pad=8)
ax.set_xlabel("Training Horizon (Tokens / Param)")
ax.set_ylabel("Validation NLL (1.05M tok)")
ax.set_xticks(tpps)
ax.set_xticklabels(["20 TPP\n(3.0B)", "30 TPP\n(4.5B)", "40 TPP\n(6.0B)"])
ax.set_xlim(17, 43)
ax.set_ylim(2.91, 3.24)
ax.grid(True, axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper right", fontsize=8.3)

# --- Panel B: Controlled 150M All-18 SMOL-TASKS PM across 20/30/40 TPP ---
ax = axes[1]
ax.plot(tpps, v_pm, "-o", color=RED, lw=2.3, ms=6.2, label="Classic Pre-LN (6e-4)")
ax.plot(tpps, m_pm, "-s", color=BLUE, lw=2.5, ms=6.2, label="Modern-2026-Dense")
ax.axhline(37.3, color=QUIET, ls="--", lw=1.0, alpha=0.65)
ax.text(17.8, 37.45, "Pythia-160M (300B tok)", fontsize=8.2, color=QUIET)
for x, yv, ym in zip(tpps, v_pm, m_pm):
    ax.text(x, yv - 0.25, f"{yv:.1f}%", ha="center", va="top", fontsize=8.6, color=RED, fontweight="bold")
    dy = 0.22 if x < 40 else -0.32
    va = "bottom" if x < 40 else "top"
    ax.text(x, ym + dy, f"{ym:.1f}%", ha="center", va=va, fontsize=8.6, color=BLUE, fontweight="bold")
ax.set_title("B. Controlled 150M All-18 SMOL-TASKS", loc="left", fontweight="bold", pad=8)
ax.set_xlabel("Training Horizon (Tokens / Param)")
ax.set_ylabel("All-18 Prob. Mass (%)")
ax.set_xticks(tpps)
ax.set_xticklabels(["20 TPP\n(3.0B)", "30 TPP\n(4.5B)", "40 TPP\n(6.0B)"])
ax.set_xlim(17, 43)
ax.set_ylim(33.5, 38.2)
ax.grid(True, axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# --- Panel C: 3-Stage Capability Emergence Ladder (70M -> 4B) ---
ax = axes[2]
pts = [
    (70, "70M", "pythia_70m.json"),
    (135, "135M", "smollm2_135m.json"),
    (360, "360M", "smollm2_360m.json"),
    (600, "0.6B", "qwen3_0.6b.json"),
    (1700, "1.7B", "qwen3_1.7b.json"),
    (4000, "4B", "qwen3_4b_all18.json"),
]
xs = [p[0] for p in pts]
loaded = [{r["task_name"]: r["prob_mass"] * 100 for r in json.load(open(RDIR / p[2]))["results"]} for p in pts]

series = [
    ("physical_affordance", "Physical affordance", GREEN, "-", "o", 0.0),
    ("negation_retraction", "Negation retraction", BLUE, "-", "s", 1.8),
    ("realistic_retrieval", "Indirect retrieval", OCHRE, "-", "^", -1.8),
    ("split_elimination", "Split elimination", PURPLE, "-", "D", 0.0),
    ("spatial_frame", "Spatial frame", SLATE, "--", "v", 0.0),
]

for key, label, col, ls, mk, dy in series:
    ys = [d[key] for d in loaded]
    ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=2.1, ms=5.2)
    ax.text(xs[-1] * 1.15, ys[-1] + dy, label, va="center", ha="left", fontsize=8.5, color=col, fontweight="bold")

ax.set_xscale("log")
ax.set_xticks(xs)
ax.set_xticklabels([p[1] for p in pts])
ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_title("C. Capability Emergence (70M to 4B)", loc="left", fontweight="bold", pad=8)
ax.set_xlabel("Model Scale (Parameters, log)")
ax.set_ylabel("Task Prob. Mass (%)")
ax.set_xlim(55, 5200)
ax.set_ylim(18, 99)
ax.grid(True, axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.savefig(FDIR / "fig6_ref_trajectory.pdf", dpi=300)
fig.savefig(FDIR / "fig6_ref_trajectory.png", dpi=220)
print("Saved updated fig6_ref_trajectory.pdf and .png")
