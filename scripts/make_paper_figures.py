"""
Generate all 5 publication-grade editorial figures for the SMOL-TASKS paper.
Follows the `x-post-skill` editorial style (warm paper / crisp white background,
muted three-strength palette, minimal axes, direct value callouts, no cluttered legends).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/ryankim/Desktop/CODING/papers/smol-tasks")
RDIR = ROOT / "results/paper_final"
DDIR = RDIR / "diagnostics"
FDIR = ROOT / "paper/figures"
FDIR.mkdir(parents=True, exist_ok=True)

# Editorial palette (x-post-skill / STYLE.md)
BG = "#fbfaf7"
INK = "#1a1a1a"
QUIET = "#5f5f5f"
NEUTRAL = "#d9d6ce"
GRID = "#ececec"

BLUE = "#2d5d8c"
BLUE_FILL = "#b9cde2"
RED = "#a2443a"
RED_FILL = "#e6bdb6"
GREEN = "#3b7445"
GREEN_FILL = "#bcd8b9"
OCHRE = "#8f6210"
OCHRE_FILL = "#e6cf9c"

mpl.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
    "axes.edgecolor": QUIET,
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK,
    "xtick.color": QUIET,
    "ytick.color": QUIET,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FDIR / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(FDIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  [fig] Saved {FDIR / stem}.png & .pdf")


def make_fig1_surprisal() -> None:
    d = json.load(open(DDIR / "surprisal_detailed.json"))
    summ = d["summary"]
    tr_s = d["trace"]["smol"]
    tr_r = d["trace"]["ruler_pk"]

    fig = plt.figure(figsize=(11.8, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[1, 0])
    ax_max = fig.add_subplot(gs[0, 1])
    ax_auc = fig.add_subplot(gs[1, 1])

    # Panel A: Full ~1,000-token NLL trace (RULER passkey vs SMOL-TASKS clue at exact same offset)
    n_r = np.array(tr_r["nlls"])
    n_s = np.array(tr_s["nlls"])
    a_r, b_r = tr_r["ins_span"]
    a_s, b_s = tr_s["ins_span"]
    # Plot background filler in warm neutral, then overlay inserted spans
    ax_top.plot(np.arange(len(n_r)), n_r, color="#cbc7be", lw=0.75, alpha=0.85, zorder=1)
    ax_top.axvspan(a_r, b_r, color="#f0d8d5", alpha=0.65, zorder=0)
    ax_top.plot(np.arange(a_r, b_r), n_r[a_r:b_r], color=RED, lw=1.6, zorder=3)
    # Skip the leading `\n\n---\n\n` archive separator tokens (3 tokens) when plotting clue interior
    s0 = a_s + 3
    s_len = min(len(n_s) - s0, b_s - s0)
    ax_top.plot(np.arange(a_r + 3, a_r + 3 + s_len), n_s[s0:s0 + s_len], color=BLUE, lw=1.2, alpha=0.9, zorder=2)

    peak_idx = a_r + int(np.argmax(n_r[a_r:b_r]))
    peak_val = float(n_r[peak_idx])
    smol_peak_rel = int(np.argmax(n_s[s0:s0 + s_len]))
    smol_peak = float(n_s[s0 + smol_peak_rel])
    ax_top.scatter([peak_idx], [peak_val], color=RED, s=36, zorder=4)
    ax_top.annotate(
        f"RULER passkey spike ({peak_val:.1f} nats)",
        xy=(peak_idx, peak_val), xytext=(peak_idx + 145, 15.3),
        color=RED, fontsize=8.8, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=RED, lw=1.0),
    )
    ax_top.annotate(
        f"SMOL-TASKS clue max ({smol_peak:.1f} nats)",
        xy=(a_r + 3 + smol_peak_rel, smol_peak),
        xytext=(540, 11.2),
        color=BLUE, fontsize=8.6, fontweight="bold",
        bbox=dict(facecolor=BG, edgecolor="none", pad=1.0),
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.0),
    )
    ax_top.axhline(13.0, color=QUIET, ls="--", lw=1.0, alpha=0.7, zorder=1)
    ax_top.text(20, 13.3, "Normal prose ceiling (~13 nats)", fontsize=7.9, style="italic", color=QUIET)
    ax_top.set_title("A. Token-by-Token NLL Trace Across 1K Real-Prose Archive (SmolLM2-360M)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax_top.set_ylabel("Token NLL (nats)", fontsize=9.0)
    ax_top.set_xlabel("Token offset in 1K archive (inserted needle window shaded)", fontsize=8.6, style="italic")
    ax_top.set_ylim(0, 16.8)
    ax_top.grid(axis="y", color=GRID, lw=0.7)

    # Panel B: Token-level zoom inside the RULER passkey window vs SMOL-TASKS top tokens
    r_toks = tr_r["ins_tokens"]
    r_vals = tr_r["ins_nlls"]
    # Keep non-whitespace-only tokens for crisp labeling
    clean_r = [(t.replace("\n", "\\n").strip() or "␣", v) for t, v in zip(r_toks, r_vals) if t.strip() and t.strip() != "---"][:20]
    rx = np.arange(len(clean_r))
    rv = [v for _, v in clean_r]
    rl = [t for t, _ in clean_r]
    bar_cols = [RED if v >= 12.0 else RED_FILL for v in rv]
    ax_zoom.bar(rx, rv, color=bar_cols, width=0.72)
    ax_zoom.axhline(summ["filler"]["max_mean"], color=QUIET, ls="--", lw=1.1)
    ax_zoom.text(0.1, summ["filler"]["max_mean"] - 1.05, f"Filler max ({summ['filler']['max_mean']:.2f} nats)", fontsize=8.0, style="italic", color=QUIET)
    ax_zoom.axhline(summ["smol"]["max_mean"], color=BLUE, ls=":", lw=1.3)
    ax_zoom.text(len(clean_r) - 0.3, summ["smol"]["max_mean"] + 0.4, f"SMOL-TASKS max ({summ['smol']['max_mean']:.2f})", ha="right", fontsize=8.0, fontweight="bold", color=BLUE)
    ax_zoom.set_xticks(rx)
    ax_zoom.set_xticklabels(rl, rotation=42, ha="right", fontsize=7.6)
    ax_zoom.set_ylabel("Token NLL (nats)", fontsize=9.0)
    ax_zoom.set_title("B. Zoom: Token-Level NLL Inside Inserted RULER Passkey", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax_zoom.set_ylim(0, 16.5)
    ax_zoom.grid(axis="y", color=GRID, lw=0.7)

    # Panel C1 (Top-Right): Excess Peak Surprisal Above 2026 Filler Baseline (zero-based, 8.3x contrast)
    f_ref = summ["filler"]["max_mean"]
    cats = ["SMOL-TASKS\n(natural clue)", "RULER\n(passkey)"]
    deltas = [summ["smol"]["max_mean"] - f_ref, summ["ruler_pk"]["max_mean"] - f_ref]
    ses = [summ["smol"]["max_se"], summ["ruler_pk"]["max_se"]]
    cols = [BLUE, RED]
    cx = np.arange(len(cats))
    ax_max.axhline(0.0, color=QUIET, lw=1.0)
    bars = ax_max.bar(cx, deltas, yerr=ses, capsize=3.5, color=cols, width=0.52, error_kw=dict(ecolor=INK, lw=1.1))
    labels = [f"+{deltas[0]:.2f} nats\n(within filler noise)", f"+{deltas[1]:.2f} nats\n(8.3x outlier)"]
    for bar, v, se, lb, col in zip(bars, deltas, ses, labels, [BLUE, RED]):
        ax_max.text(bar.get_x() + bar.get_width() / 2, v + se + 0.12, lb, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)
    ax_max.set_xticks(cx); ax_max.set_xticklabels(cats, fontsize=8.5)
    ax_max.set_ylabel("Excess peak NLL over filler (nats)", fontsize=8.8)
    ax_max.set_title("C. Excess Peak Surprisal (24 Items)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax_max.set_ylim(-0.2, 3.35)
    ax_max.grid(axis="y", color=GRID, lw=0.7)

    # Panel C2 (Bottom-Right): Blind Surprisal-Detector AUROC (No Query!)
    acats = ["SMOL-TASKS\n(natural clue)", "RULER\n(passkey)"]
    avals = [summ["smol"]["auroc_max"], summ["ruler_pk"]["auroc_max"]]
    ax_auc.axhline(0.50, color=QUIET, ls="--", lw=1.2)
    ax_auc.text(0.50, 0.515, "Random (0.50)", ha="center", fontsize=8.0, style="italic", color=QUIET, bbox=dict(facecolor=BG, edgecolor="none", pad=1.0))
    abars = ax_auc.bar([0, 1], avals, color=[BLUE, RED], width=0.52)
    for bar, v, col in zip(abars, avals, [BLUE, RED]):
        ax_auc.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=col)
    ax_auc.set_xticks([0, 1]); ax_auc.set_xticklabels(acats, fontsize=8.6)
    ax_auc.set_ylabel("Blind Detector AUROC", fontsize=9.0)
    ax_auc.set_title("D. Query-Free Needle Localization by Surprisal", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax_auc.set_ylim(0.35, 1.02)
    ax_auc.grid(axis="y", color=GRID, lw=0.7)

    _save(fig, "fig1_surprisal_spike")


def make_fig2_premise_ablated() -> None:
    abl = json.load(open(DDIR / "premise_ablated_qwen3_0.6b.json"))
    full_d = json.load(open(RDIR / "qwen3_0.6b.json"))
    full_map = {r["task_name"]: r["prob_mass"] for r in full_d["results"]}

    # Sort by full_pm - close_pm (reasoning gain from premises)
    tasks = sorted(abl.keys(), key=lambda t: full_map[t] - abl[t]["close_prob_mass"])
    y = np.arange(len(tasks))

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    for i, t in enumerate(tasks):
        c = abl[t]["chance"] * 100
        cl = abl[t]["close_prob_mass"] * 100
        fl = full_map[t] * 100
        # Chance tick
        ax.plot([c, c], [i - 0.28, i + 0.28], color=QUIET, lw=1.4, ls="--", zorder=1)
        # Connecting stem
        ax.plot([cl, fl], [i, i], color=BLUE_FILL if fl >= cl else RED_FILL, lw=3.0, zorder=2)
        # Dots
        ax.scatter([cl], [i], color=RED, s=52, zorder=3, label="Closing sentence only (premises removed)" if i == 0 else "")
        ax.scatter([fl], [i], color=BLUE, s=62, zorder=4, label="Full prompt (Qwen3-0.6B-Base)" if i == 0 else "")
        ax.text(max(cl, fl) + 1.6, i, f"{fl:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=BLUE, bbox=dict(facecolor=BG, edgecolor="none", pad=0.6))
        ax.text(min(cl, fl) - 1.6, i, f"{cl:.1f}%", va="center", ha="right", fontsize=8.0, color=RED, bbox=dict(facecolor=BG, edgecolor="none", pad=0.6))

    ax.set_yticks(y)
    ax.set_yticklabels([t.replace("_", " ") for t in tasks], fontsize=9.2)
    ax.set_xlabel("Normalized Gold Probability Mass (%)", fontsize=9.8, style="italic")
    ax.set_xlim(5, 68)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_title("Premise-Ablated Leak Audit: Closing Sentence Only (red) vs. Full Prompt (blue)", loc="left", fontsize=11, fontweight="bold", pad=12)
    ax.text(67, 0.3, "Dashed tick = task chance", ha="right", va="bottom", fontsize=8.5, style="italic", color=QUIET)

    _save(fig, "fig2_premise_ablated")


def make_fig3_correlations() -> None:
    models = [
        ("Pythia-70M", "pythia_70m", QUIET),
        ("GPT-2 124M", "gpt2_124m", QUIET),
        ("OPT-125M", "opt_125m", QUIET),
        ("Pythia-160M", "pythia_160m", QUIET),
        ("Mamba-130M", "mamba_130m", GREEN),
        ("SmolLM2-135M", "smollm2_135m", BLUE),
        ("Mamba-370M", "mamba_370m", GREEN),
        ("LFM2-350M", "lfm2_350m", GREEN),
        ("SmolLM2-360M", "smollm2_360m", BLUE),
        ("Karat-24K", "karat24k_release", OCHRE),
        ("Qwen3-0.6B", "qwen3_0.6b", BLUE),
    ]
    online_t = {"split_elimination", "realistic_retrieval", "negation_retraction", "container_state", "reversal_curse", "physical_affordance"}
    data = {k: json.load(open(RDIR / f"{k}.json")) for _, k, _ in models}

    x_on = np.array([np.mean([r["prob_mass"] for r in data[k]["results"] if r["task_name"] in online_t]) * 100 for _, k, _ in models])
    y_all = np.array([data[k]["summary"]["overall"]["prob_mass"] * 100 for _, k, _ in models])
    r_on = float(np.corrcoef(x_on, y_all)[0, 1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Online vs All-18 scatter
    m_, b_ = np.polyfit(x_on, y_all, 1)
    xs = np.linspace(x_on.min() - 1.5, x_on.max() + 1.5, 50)
    ax1.plot(xs, m_ * xs + b_, color=NEUTRAL, lw=1.8, ls="--", zorder=1)
    offsets = {
        "Pythia-70M": (6, -10), "GPT-2 124M": (-54, 6), "OPT-125M": (6, -10),
        "Pythia-160M": (-62, 6), "Mamba-130M": (6, -2), "SmolLM2-135M": (-70, 6),
        "Mamba-370M": (6, -10), "LFM2-350M": (6, -6), "SmolLM2-360M": (-75, 4),
        "Karat-24K": (7, -4), "Qwen3-0.6B": (-62, -12),
    }
    for (lbl, k, col), xo, ya in zip(models, x_on, y_all):
        sz = 82 if lbl == "Karat-24K" else 54
        ax1.scatter([xo], [ya], color=col, s=sz, zorder=3, edgecolor=BG, lw=0.8)
        dx, dy = offsets.get(lbl, (6, 4))
        ax1.annotate(lbl, (xo, ya), xytext=(dx, dy), textcoords="offset points", fontsize=8.2,
                     fontweight="bold" if lbl in ("Karat-24K", "Qwen3-0.6B") else "normal", color=col)
    ax1.text(0.05, 0.90, f"Pearson r = {r_on:.3f}", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=BLUE)
    ax1.set_xlabel("Online 6-Task Proxy Mean (%)", fontsize=9.5, style="italic")
    ax1.set_ylabel("Full 18-Task Suite Mean (%)", fontsize=9.5)
    ax1.set_title("A. Fast Online Proxy vs. Full 18-Task Suite", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(color=GRID, lw=0.8)

    # Panel B: Metric correlation heatmap
    v_pm = y_all
    v_ch = np.array([data[k]["summary"]["overall"]["acc_choice"] * 100 for _, k, _ in models])
    v_gr = np.array([data[k]["summary"]["overall"]["acc_greedy"] * 100 for _, k, _ in models])
    v_bpb = np.array([-data[k]["summary"]["overall"]["bpb_gold"] for _, k, _ in models])
    mat = np.corrcoef(np.vstack([v_pm, v_ch, v_gr, v_bpb]))
    labels = ["Prob Mass", "Choice Acc", "Greedy Acc", "−Gold BPB"]
    im = ax2.imshow(mat, vmin=0.70, vmax=1.0, cmap="Blues")
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10, fontweight="bold",
                     color="#ffffff" if val > 0.89 else INK)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(labels, fontsize=8.8, rotation=20, ha="right")
    ax2.set_yticks(range(4)); ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.set_title("B. Cross-Metric Correlation (11 Models)", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax2.spines["left"].set_visible(False); ax2.spines["bottom"].set_visible(False)

    _save(fig, "fig3_correlations")


def make_fig4_length_and_recency() -> None:
    models = [
        ("Qwen3-0.6B-Base", "qwen3_0.6b", BLUE),
        ("SmolLM2-360M", "smollm2_360m", "#4e8098"),
        ("LFM2-350M", "lfm2_350m", GREEN),
        ("SmolLM2-135M", "smollm2_135m", RED),
    ]
    lengths = ["short", "1k", "2k", "4k", "8k", "16k"]
    x_map = {lt: i for i, lt in enumerate(lengths)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Accuracy vs Context Length (short to 16K)
    ann_cfg = {
        "Qwen3-0.6B-Base": (4, 0.0, 1.35, "center"),
        "SmolLM2-360M":    (2, 0.0, 1.35, "center"),
        "LFM2-350M":       (2, 0.0, -1.55, "center"),
        "SmolLM2-135M":    (4, 0.14, 0.0, "left"),
    }
    for lbl, tag, col in models:
        d = json.load(open(DDIR / f"long_depth_{tag}.json"))
        xs, ys = [], []
        for lt in ["short", "1k", "2k", "4k", "8k"]:
            rows = [r["prob_mass"] * 100 for r in d["results"] if r["length_tier"] == lt]
            if rows:
                xs.append(x_map[lt]); ys.append(float(np.mean(rows)))
        ax1.plot(xs, ys, color=col, lw=2.2, marker="o", ms=5.2)
        ai, dx, dy, ha = ann_cfg[lbl]
        ax1.text(xs[ai] + dx, ys[ai] + dy, f"{lbl} ({ys[-1]:.1f}%)", va="center", ha=ha, fontsize=8.1, fontweight="bold", color=col)

    # Overlay Karat-24K (248M) at short, 1k, 4k, 16k
    k_short = json.load(open(RDIR / "karat24k_release.json"))
    k_long = json.load(open(DDIR / "karat24k_release_long.json"))
    long_tasks = {"realistic_retrieval", "negation_retraction", "container_state", "reversal_curse"}
    k_xs = [x_map["short"]]
    k_ys = [float(np.mean([r["prob_mass"] * 100 for r in k_short["results"] if r["task_name"] in long_tasks]))]
    for lt in ["1k", "4k", "16k"]:
        if lt in k_long["summary"]["by_length"]:
            k_xs.append(x_map[lt])
            k_ys.append(k_long["summary"]["by_length"][lt]["prob_mass"] * 100)
    ax1.plot(k_xs, k_ys, color=OCHRE, lw=2.6, marker="D", ms=5.8, zorder=5)
    ax1.text(k_xs[-1] + 0.12, k_ys[-1], f"Karat-24K\n({k_ys[-1]:.1f}%)", va="center", ha="left", fontsize=8.4, fontweight="bold", color=OCHRE)

    ax1.axhline(26.5, color=QUIET, ls="--", lw=1.1)
    ax1.text(0.05, 27.2, "Chance (~26.5%)", fontsize=8.2, style="italic", color=QUIET)
    ax1.set_xticks(range(len(lengths))); ax1.set_xticklabels(["Short", "1K", "2K", "4K", "8K", "16K"], fontsize=9.0)
    ax1.set_xlim(-0.2, 6.25)
    ax1.set_ylabel("Mean Prob Mass across 4 Long Tasks (%)", fontsize=9.5)
    ax1.set_xlabel("Context length tier", fontsize=9.5, style="italic")
    ax1.set_title("A. Context-Length Retention (Short to 16K Real 2026 Prose)", loc="left", fontsize=10.2, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID, lw=0.8)

    # Panel B: Recency / Clue-Depth Profile (binned across 1K-8K)
    bins = [(0.0, 0.25, "0–25%\n(Early)"), (0.25, 0.50, "25–50%"), (0.50, 0.75, "50–75%"), (0.75, 1.01, "75–100%\n(Recent)")]
    bx = np.arange(len(bins))
    b_lbl = {"Qwen3-0.6B-Base": "Qwen3-0.6B", "SmolLM2-360M": "SmolLM2-360M", "LFM2-350M": "LFM2-350M", "SmolLM2-135M": "SmolLM2-135M"}
    b_off = {"Qwen3-0.6B-Base": 0.7, "SmolLM2-360M": 0.0, "LFM2-350M": -0.7, "SmolLM2-135M": 0.0}
    for lbl, tag, col in models:
        d = json.load(open(DDIR / f"long_depth_{tag}.json"))
        by_bin = [[] for _ in bins]
        for r in d["results"]:
            if r["length_tier"] == "short":
                continue
            for it in r.get("items", []):
                gd = it.get("gold_depth", -1)
                if gd < 0:
                    continue
                for bi, (lo, hi, _) in enumerate(bins):
                    if lo <= gd < hi:
                        by_bin[bi].append(it["prob_mass"] * 100)
                        break
        means = [float(np.mean(b)) if b else np.nan for b in by_bin]
        ax2.plot(bx, means, color=col, lw=2.2, marker="s", ms=5.2)
        ax2.text(bx[-1] + 0.1, means[-1] + b_off.get(lbl, 0.0), f"{b_lbl[lbl]} ({means[-1]:.1f}%)", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)

    ax2.axhline(26.5, color=QUIET, ls="--", lw=1.1)
    ax2.set_xticks(bx); ax2.set_xticklabels([b[2] for b in bins], fontsize=8.8)
    ax2.set_xlim(-0.2, 4.45)
    ax2.set_xlabel("Normalized gold clue depth in prompt (1K–8K)", fontsize=9.5, style="italic")
    ax2.set_ylabel("Mean Prob Mass (%)", fontsize=9.5)
    ax2.set_title("B. Clue-Depth & Recency Profile (1K–8K)", loc="left", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=GRID, lw=0.8)

    _save(fig, "fig4_length_and_recency")


def make_fig5_scaling_and_redundancy() -> None:
    models = [
        ("Pythia-70M (Pile)", "pythia_70m", NEUTRAL),
        ("OPT-125M (Pile/CC)", "opt_125m", NEUTRAL),
        ("GPT-2 124M (WebText)", "gpt2_124m", NEUTRAL),
        ("Mamba-130M (Pile)", "mamba_130m", NEUTRAL),
        ("Pythia-160M (Pile)", "pythia_160m", NEUTRAL),
        ("Mamba-370M (Pile)", "mamba_370m", "#c9c6be"),
        ("SmolLM2-135M (FineWeb)", "smollm2_135m", BLUE_FILL),
        ("LFM2-350M (2025 Hybrid)", "lfm2_350m", GREEN_FILL),
        ("SmolLM2-360M (FineWeb)", "smollm2_360m", BLUE_FILL),
        ("Karat-24K 248M (Looped KDA)", "karat24k_release", OCHRE),
        ("Qwen3-0.6B-Base (2025)", "qwen3_0.6b", BLUE),
    ]
    data = {k: json.load(open(RDIR / f"{k}.json")) for _, k, _ in models}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(wspace=0.38)

    # Panel A: Model & Data-Era Scaling Bars
    y = np.arange(len(models))
    vals = [data[k]["summary"]["overall"]["prob_mass"] * 100 for _, k, _ in models]
    cols = [c for _, _, c in models]
    bars = ax1.barh(y, vals, color=cols, height=0.68)
    for bar, v, (lbl, _, col) in zip(bars, vals, models):
        txt_col = OCHRE if "Karat" in lbl else (BLUE if "Qwen3" in lbl else INK)
        ax1.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=txt_col)
    ax1.set_yticks(y); ax1.set_yticklabels([m[0] for m in models], fontsize=8.6)
    ax1.set_xlim(25, 53)
    ax1.set_xlabel("All-18 Task Mean Prob Mass (%)", fontsize=9.5, style="italic")
    ax1.set_title("A. Scaling Across Scale, Architecture & Data Era", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", color=GRID, lw=0.8)

    # Panel B: 18x18 Task Redundancy Matrix
    all_tasks = sorted({r["task_name"] for r in data["qwen3_0.6b"]["results"]})
    tmat = np.array([[next(r["prob_mass"] for r in data[k]["results"] if r["task_name"] == t) for _, k, _ in models] for t in all_tasks])
    tc = np.corrcoef(tmat)
    im = ax2.imshow(tc, vmin=-0.5, vmax=1.0, cmap="RdBu_r")
    short_names = [t.replace("multihop_", "mh_").replace("_retraction", "_ret").replace("_elimination", "_elim").replace("_membership", "_mem").replace("_affordance", "_aff").replace("_transfer", "_xfr").replace("realistic_retrieval", "real_ret").replace("conditional_modus", "cond_mod").replace("transitive_order", "trans_ord").replace("container_state", "cont_st").replace("reversal_curse", "rev_curse").replace("rule_induction", "rule_ind").replace("spatial_frame", "spatial").replace("number_pattern", "num_pat") for t in all_tasks]
    ax2.set_xticks(range(len(all_tasks))); ax2.set_xticklabels(short_names, rotation=55, ha="right", fontsize=7.5)
    ax2.set_yticks(range(len(all_tasks))); ax2.set_yticklabels(short_names, fontsize=7.5)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Cross-model Pearson r", fontsize=8.5)
    ax2.set_title("B. 18×18 Task Correlation Matrix (11 Models)", loc="left", fontsize=10.5, fontweight="bold", pad=10)

    _save(fig, "fig5_scaling_and_redundancy")


if __name__ == "__main__":
    print("Generating all 5 paper figures...")
    make_fig1_surprisal()
    make_fig2_premise_ablated()
    make_fig3_correlations()
    make_fig4_length_and_recency()
    make_fig5_scaling_and_redundancy()
    print("Done!")
