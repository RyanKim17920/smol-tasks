"""Generate Figure 6: Controlled 65M @ 20 TPP Reference Trajectory + 3-Stage Capability Emergence Ladder."""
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

v = json.load(open(RDIR / "ref65m_vanilla2017_20tpp.json"))
m = json.load(open(RDIR / "ref65m_modern2026_20tpp.json"))

# Drop step 0 (10.92 NLL) for NLL panel so 3.3-4.2 range is crisp
toks_nll = [r["tokens"] / 1e6 for r in v["trajectory"][1:]]
v_nll = [r["val_nll"] for r in v["trajectory"][1:]]
m_nll = [r["val_nll"] for r in m["trajectory"][1:]]

toks_pm = [r["tokens"] / 1e6 for r in v["trajectory"]]
v_pm = [r["online_mean"] * 100 for r in v["trajectory"]]
m_pm = [r["online_mean"] * 100 for r in m["trajectory"]]

fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), gridspec_kw={"width_ratios": [1.0, 1.05, 1.25]})
fig.subplots_adjust(left=0.055, right=0.905, top=0.84, bottom=0.17, wspace=0.30)

# --- Panel A: Controlled 65M Val NLL ---
ax = axes[0]
ax.axvspan(1040, 1300, color="#eae6dc", alpha=0.65, lw=0)
ax.plot(toks_nll, v_nll, "-o", color=RED, lw=2.2, ms=5.5, label="Vanilla-2017")
ax.plot(toks_nll, m_nll, "-s", color=BLUE, lw=2.4, ms=5.5, label="Modern-2026-Dense")
ax.axhline(v_nll[-1], color=RED, ls=":", lw=1.1, alpha=0.6)
ax.annotate(
    "3.3x token\nefficiency",
    xy=(390, m_nll[1]),
    xytext=(470, 3.44),
    fontsize=8.8,
    color=BLUE,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1),
)
ax.annotate(
    "3.363\n(-0.390)",
    xy=(1300, m_nll[-1]),
    xytext=(920, 3.30),
    fontsize=8.8,
    color=BLUE,
    fontweight="bold",
)
ax.annotate(
    "3.753",
    xy=(1300, v_nll[-1]),
    xytext=(1210, 3.84),
    fontsize=8.8,
    color=RED,
    fontweight="bold",
)
ax.text(1170, 4.21, "WSD\ndecay", ha="center", va="top", fontsize=8.0, color=QUIET)
ax.set_title("A. Controlled 65M Validation NLL", loc="left", fontweight="bold", pad=8)
ax.set_xlabel("Fresh FineWeb-Edu Tokens (M)")
ax.set_ylabel("Validation NLL (1.05M tok)")
ax.set_xlim(140, 1370)
ax.set_ylim(3.25, 4.26)
ax.grid(True, axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=8.3, bbox_to_anchor=(0.14, 0.99))

# --- Panel B: Controlled 65M Online SMOL-TASKS PM ---
ax = axes[1]
ax.axvspan(1040, 1300, color="#eae6dc", alpha=0.65, lw=0)
ax.plot(toks_pm, v_pm, "-o", color=RED, lw=2.2, ms=5.5, label="Vanilla-2017")
ax.plot(toks_pm, m_pm, "-s", color=BLUE, lw=2.4, ms=5.5, label="Modern-2026-Dense")
ax.axhline(25.0, color=QUIET, ls="--", lw=1.0, alpha=0.55)
ax.text(60, 25.5, "Chance (~25%)", fontsize=8.2, color=QUIET)
ax.annotate(
    "Plateau spike\ncaught",
    xy=(975, v_pm[4]),
    xytext=(580, 27.2),
    fontsize=8.5,
    color=RED,
    arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
)
ax.annotate(
    "35.2% (+2.9%)",
    xy=(1300, m_pm[-1]),
    xytext=(840, 35.6),
    fontsize=8.8,
    color=BLUE,
    fontweight="bold",
)
ax.annotate(
    "32.4%",
    xy=(1300, v_pm[-1]),
    xytext=(1140, 30.6),
    fontsize=8.8,
    color=RED,
    fontweight="bold",
)
ax.set_title("B. Online SMOL-TASKS Trajectory", loc="left", fontweight="bold", pad=8)
ax.set_xlabel("Fresh FineWeb-Edu Tokens (M)")
ax.set_ylabel("Online Prob. Mass (%)")
ax.set_xlim(-40, 1380)
ax.set_ylim(22.5, 37.5)
ax.grid(True, axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# --- Panel C: 3-Stage Capability Emergence Ladder (70M -> 1.7B) ---
ax = axes[2]
ladder = [
    ("Pythia-70M", 70, "pythia_70m.json"),
    ("SmolLM2-135M", 135, "smollm2_135m.json"),
    ("SmolLM2-360M", 360, "smollm2_360m.json"),
    ("Qwen3-0.6B", 600, "qwen3_0.6b.json"),
    ("SmolLM2-1.7B", 1700, "smollm2_1.7b.json"),
    ("Qwen3-1.7B", 1700, "qwen3_1.7b.json"),
]
# Use 5 clean distinct scale points (Pythia-70M, SmolLM2-135M, SmolLM2-360M, Qwen3-0.6B, Qwen3-1.7B)
pts = [
    (70, "70M", "pythia_70m.json"),
    (135, "135M", "smollm2_135m.json"),
    (360, "360M", "smollm2_360m.json"),
    (600, "0.6B", "qwen3_0.6b.json"),
    (1700, "1.7B", "qwen3_1.7b.json"),
]
xs = [p[0] for p in pts]
loaded = [{r["task_name"]: r["prob_mass"] * 100 for r in json.load(open(RDIR / p[2]))["results"]} for p in pts]

series = [
    ("physical_affordance", "Physical affordance", GREEN, "-", "o", 0.0),
    ("negation_retraction", "Negation retraction", BLUE, "-", "s", 1.5),
    ("realistic_retrieval", "Indirect retrieval", OCHRE, "-", "^", -1.5),
    ("split_elimination", "Split elimination", PURPLE, "-", "D", 0.0),
    ("spatial_frame", "Spatial frame", SLATE, "--", "v", 0.0),
]

for key, label, col, ls, mk, dy in series:
    ys = [d[key] for d in loaded]
    ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=2.1, ms=5.2)
    ax.text(xs[-1] * 1.12, ys[-1] + dy, label, va="center", ha="left", fontsize=8.6, color=col, fontweight="bold")

ax.set_xscale("log")
ax.set_xticks(xs)
ax.set_xticklabels([p[1] for p in pts])
ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_title("C. Capability Emergence (70M to 1.7B)", loc="left", fontweight="bold", pad=8)
ax.set_xlabel("Model Scale (Parameters, log)")
ax.set_ylabel("Task Prob. Mass (%)")
ax.set_xlim(58, 2200)
ax.set_ylim(18, 98)
ax.grid(True, axis="y", color=GRID, lw=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.savefig(FDIR / "fig6_ref_trajectory.pdf", dpi=300)
fig.savefig(FDIR / "fig6_ref_trajectory.png", dpi=220)
print("Saved fig6_ref_trajectory.pdf and .png")
