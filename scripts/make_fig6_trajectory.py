"""Generate Figure 6: Controlled 150M (20/30/40 TPP WSD) Reference Comparison + 70M-to-7B Capability Emergence."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/paper_final"
R256 = ROOT / "results/paper_v2_256"
FDIR = ROOT / "paper/figures"
FDIR.mkdir(parents=True, exist_ok=True)

BG = "#ffffff"
INK = "#1a1a1a"
QUIET = "#555555"
GRID = "#ededed"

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
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "font.size": 11,
    "axes.titlesize": 11.8,
    "axes.labelsize": 10.8,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
})

tpps = [20, 30, 40]
rp_doc = json.load(open(R256 / "diagnostics/ref_baselines_v2_paired_se.json"))
r4608 = json.load(open(R256 / "diagnostics/ref_baselines_v2_4608.json"))
ONLINE6_TASKS = {
    "split_elimination",
    "realistic_retrieval",
    "negation_retraction",
    "container_state",
    "reversal_curse",
    "physical_affordance",
}


def _strat_se(per_task: dict, subset: set[str] | None = None) -> float:
    keys = [k for k in per_task if subset is None or k in subset]
    return float(np.sqrt(sum(per_task[k]["pm_se"] ** 2 for k in keys)) / len(keys)) * 100.0


rv2 = rp_doc["summaries"]
v_nll, m_nll, v_pm, m_pm, v_on, m_on = [], [], [], [], [], []
v_all_se, m_all_se, v_on_se, m_on_se = [], [], [], []
for t in tpps:
    dv = json.load(open(RDIR / f"ref150m_vanilla2017_lr6e4_{t}tpp.json"))
    dm = json.load(open(RDIR / f"ref150m_modern2026_{t}tpp.json"))
    v_nll.append(dv["final_val_nll"])
    m_nll.append(dm["final_val_nll"])
    v_pm.append(rv2[f"ref150m_vanilla2017_{t}tpp"]["all18_pm"] * 100)
    m_pm.append(rv2[f"ref150m_modern2026_{t}tpp"]["all18_pm"] * 100)
    v_on.append(rv2[f"ref150m_vanilla2017_{t}tpp"]["online6_pm"] * 100)
    m_on.append(rv2[f"ref150m_modern2026_{t}tpp"]["online6_pm"] * 100)
    v_pt = r4608[f"ref150m_vanilla2017_{t}tpp"]["per_task"]
    m_pt = r4608[f"ref150m_modern2026_{t}tpp"]["per_task"]
    v_all_se.append(_strat_se(v_pt))
    m_all_se.append(_strat_se(m_pt))
    v_on_se.append(_strat_se(v_pt, ONLINE6_TASKS))
    m_on_se.append(_strat_se(m_pt, ONLINE6_TASKS))

fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), gridspec_kw={"width_ratios": [1.0, 1.05, 1.42]})
fig.subplots_adjust(left=0.06, right=0.87, top=0.86, bottom=0.18, wspace=0.33)

# --- Panel A: Controlled 150M Val NLL across 20/30/40 TPP ---
ax = axes[0]
ax.plot(tpps, v_nll, "-o", color=RED, lw=2.5, ms=6.8, label="Classic Pre-LN (6e-4)")
ax.plot(tpps, m_nll, "-s", color=BLUE, lw=2.6, ms=6.8, label="Modern 2026 Dense")
for x, yv, ym in zip(tpps, v_nll, m_nll):
    ax.text(x, yv + 0.014, f"{yv:.3f}", ha="center", va="bottom", fontsize=9.4, color=RED, fontweight="bold")
    ax.text(x, ym - 0.016, f"{ym:.3f}", ha="center", va="top", fontsize=9.4, color=BLUE, fontweight="bold")
ax.axhline(m_nll[0], color=BLUE, ls=":", lw=1.1, alpha=0.6)
ax.annotate(
    ">2x token\nefficiency",
    xy=(40, m_nll[0]),
    xytext=(29.0, 3.058),
    fontsize=9.2,
    color=BLUE,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
)
ax.set_title("A. 150M Val NLL (WSD)", loc="left", fontweight="bold", pad=9)
ax.set_xlabel("Training Horizon (TPP)")
ax.set_ylabel("Validation NLL (1.05M tok)")
ax.set_xticks(tpps)
ax.set_xticklabels(["20\n(3.0B)", "30\n(4.5B)", "40\n(6.0B)"])
ax.set_xlim(17, 43)
ax.set_ylim(2.90, 3.25)
ax.grid(True, axis="y", color=GRID, lw=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper right", fontsize=9.0)

# --- Panel B: Controlled 150M All-18 & Online-6 SMOL-TASKS PM with ±1 marginal stratified SE ---
ax = axes[1]
ax.errorbar(tpps, m_pm, yerr=m_all_se, fmt="-s", color=BLUE, lw=2.4, ms=6.2, capsize=3.2, label="Modern All-18")
ax.errorbar(tpps, v_pm, yerr=v_all_se, fmt="-o", color=RED, lw=2.2, ms=6.0, capsize=3.2, label="Classic All-18")
ax.errorbar(tpps, m_on, yerr=m_on_se, fmt="--s", color=BLUE, lw=1.7, ms=5.0, alpha=0.78, capsize=2.6, label="Modern Online-6")
ax.errorbar(tpps, v_on, yerr=v_on_se, fmt="--o", color=RED, lw=1.6, ms=4.8, alpha=0.78, capsize=2.6, label="Classic Online-6")
pythia160_pm = json.load(open(R256 / "pythia_160m.json"))["summary"]["overall"]["prob_mass"] * 100
ax.axhline(pythia160_pm, color=QUIET, ls=":", lw=1.2, alpha=0.8)
ax.text(17.5, pythia160_pm - 0.68, f"Pythia-160M All-18 ({pythia160_pm:.1f}%)", fontsize=8.2, color=QUIET, fontweight="bold", va="top")
ax.set_title("B. 150M Frozen SMOL-TASKS", loc="left", fontweight="bold", pad=9)
ax.set_xlabel("Training Horizon (TPP)")
ax.set_ylabel("Prob. Mass (% ± SE)")
ax.set_xticks(tpps)
ax.set_xticklabels(["20\n(3.0B)", "30\n(4.5B)", "40\n(6.0B)"])
ax.set_xlim(17, 43)
ax.set_ylim(31.2, 40.2)
ax.set_yticks([32, 34, 36, 38, 40])
ax.grid(True, axis="y", color=GRID, lw=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=7.8, columnspacing=0.8, handletextpad=0.4)

# --- Panel C: 3-Stage Capability Emergence Ladder (70M -> 4B monotonic frontier + 7B OLMo-3 marker) ---
ax = axes[2]
pts = [
    (70, "70M", "pythia_70m.json"),
    (135, "135M", "smollm2_135m.json"),
    (360, "360M", "smollm2_360m.json"),
    (600, "0.6B", "qwen3_0.6b.json"),
    (1700, "1.7B", "qwen3_1.7b.json"),
    (4000, "4B", "qwen3_4b.json"),
]
olmo7 = {r["task_name"]: r["prob_mass"] * 100 for r in json.load(open(R256 / "olmo3_7b.json"))["results"]}
xs = [p[0] for p in pts]
loaded = [{r["task_name"]: r["prob_mass"] * 100 for r in json.load(open(R256 / p[2]))["results"]} for p in pts]

series = [
    ("physical_affordance", "Physical afford.", GREEN, "-", "o", 0.0),
    ("negation_retraction", "Negation retract.", BLUE, "-", "s", +1.8),
    ("realistic_retrieval", "Realistic retrieval", OCHRE, "-", "^", +2.6),
    ("split_elimination", "Split elimination", PURPLE, "-", "D", -2.6),
    ("spatial_frame", "Spatial frame", SLATE, "--", "v", 0.0),
]

for key, label, col, ls, mk, dy in series:
    ys = [d[key] for d in loaded]
    ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=2.3, ms=5.8)
    ax.scatter([7000], [olmo7[key]], marker=mk, facecolor=BG, edgecolor=col, lw=1.4, s=36, zorder=5)
    ax.text(7000 * 1.18, olmo7[key] + dy, label, va="center", ha="left", fontsize=9.0, color=col, fontweight="bold")

ax.axvline(5300, color="#cccccc", ls=":", lw=1.0)
ax.text(7000, 19.2, "OLMo-3", ha="center", va="bottom", fontsize=8.0, color=QUIET, style="italic")
ax.set_xscale("log")
ax.set_xticks([p[0] for p in pts] + [7000])
ax.set_xticklabels([p[1] for p in pts] + ["7B"], fontsize=8.3)
ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_title("C. Capability Emergence (70M–7B)", loc="left", fontweight="bold", pad=9)
ax.set_xlabel("Model Scale (Parameters, log)")
ax.set_ylabel("Task Prob. Mass (%)")
ax.set_xlim(52, 9800)
ax.set_ylim(18, 100)
ax.grid(True, axis="y", color=GRID, lw=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.savefig(FDIR / "fig6_ref_trajectory.pdf", dpi=300)
fig.savefig(FDIR / "fig6_ref_trajectory.png", dpi=220)
print("Saved updated fig6_ref_trajectory.pdf and .png")
