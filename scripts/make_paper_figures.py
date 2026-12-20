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

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/paper_final"
R256 = ROOT / "results/paper_v2_256"
DDIR = RDIR / "diagnostics"
FDIR = ROOT / "paper/figures"
FDIR.mkdir(parents=True, exist_ok=True)

# Clean publication palette (pure white native page background)
BG = "#ffffff"
INK = "#1a1a1a"
QUIET = "#555555"
NEUTRAL = "#d4d2cc"
GRID = "#ededed"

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
    al = d["aligned_24"]
    pi = d["per_item_24"]
    roc = d["roc_24"]

    fig = plt.figure(figsize=(13.0, 3.60))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.05, 1.05, 1.00], wspace=0.28)
    ax_sig = fig.add_subplot(gs[0, 0])
    ax_exc = fig.add_subplot(gs[0, 1])
    ax_roc = fig.add_subplot(gs[0, 2])

    # ── Panel A: High-Res Aligned Surprisal Seismograph (Raw Texture + 24-Item Sliding-Max Envelope) ──
    offs = np.array(al["offsets"])
    mask = (offs >= -300) & (offs <= 300)
    ox = offs[mask]
    sm_m = np.array(al["smol_mean"])[mask]
    sm_se = np.array(al["smol_se"])[mask]
    ru_m = np.array(al["ruler_mean"])[mask]
    ru_se = np.array(al["ruler_se"])[mask]
    raw_y = np.array([np.nan if v is None else v for v in al["raw_bg"]["ruler_raw"]])[mask]

    # Highlight inserted needle window [0, 28]
    ax_sig.axvspan(0, 28, color="#f3d8d5", alpha=0.55, zorder=0)

    # Layer 1: Raw token-by-token prose seismograph underneath (high-res signal texture)
    ax_sig.fill_between(ox, 0, np.nan_to_num(raw_y, nan=0.0), color="#e2ded5", alpha=0.55, zorder=1)
    ax_sig.plot(ox, raw_y, color="#b8b3a8", lw=0.60, alpha=0.80, zorder=2)

    # Layer 2: 24-item 16-token sliding-max envelope (mean ± SE)
    ax_sig.fill_between(ox, ru_m - ru_se, ru_m + ru_se, color=RED_FILL, alpha=0.45, zorder=3)
    ax_sig.plot(ox, ru_m, color=RED, lw=2.0, zorder=4)
    ax_sig.fill_between(ox, sm_m - sm_se, sm_m + sm_se, color=BLUE_FILL, alpha=0.45, zorder=5)
    ax_sig.plot(ox, sm_m, color=BLUE, lw=2.0, zorder=6)

    # Mark exact peak of the 24-item RULER envelope
    ru_pk_idx = int(np.argmax(ru_m))
    ax_sig.scatter([ox[ru_pk_idx]], [ru_m[ru_pk_idx]], color=RED, s=42, edgecolor=BG, lw=0.8, zorder=7)
    ax_sig.annotate(
        f"RULER passkey spike\n{ru_m[ru_pk_idx]:.2f} nats (24-item peak)",
        xy=(ox[ru_pk_idx] + 4, ru_m[ru_pk_idx]), xytext=(72, 14.85),
        color=RED, fontsize=8.8, fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="-", color=RED, lw=1.1),
    )
    ax_sig.annotate(
        "SMOL-TASKS clue\n(blends into prose envelope)",
        xy=(16, float(sm_m[ox == 16][0])), xytext=(-285, 14.35),
        color=BLUE, fontsize=8.8, fontweight="bold", va="center",
        bbox=dict(facecolor=BG, edgecolor="none", pad=1.0),
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax_sig.text(
        -290, 1.15, "Raw token-level NLL (1K prose)",
        fontsize=9.2, style="italic", color=QUIET, zorder=8,
        bbox=dict(facecolor=BG, edgecolor=NEUTRAL, lw=0.6, alpha=0.95, pad=2.0),
    )
    ax_sig.set_xlim(-300, 300)
    ax_sig.set_ylim(0, 16.8)
    ax_sig.set_xticks([-300, -200, -100, 0, 100, 200, 300])
    ax_sig.set_xticklabels(["-300", "-200", "-100", "0\n(Needle)", "+100", "+200", "+300"], fontsize=9.0)
    ax_sig.set_ylabel("Token NLL / 16-Tok Peak (nats)", fontsize=9.5)
    ax_sig.set_xlabel("Token offset relative to inserted needle (24-item envelope + raw trace)", fontsize=9.5, style="italic", labelpad=7)
    ax_sig.set_title("A. Aligned Surprisal Seismograph Around Needle", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax_sig.grid(axis="y", color=GRID, lw=0.7)

    # ── Panel B: Excess Peak Surprisal Over Filler (24 Individual Items + Mean ± SE) ──
    f_ref = float(summ["filler"]["max_mean"])
    rng = np.random.default_rng(7)
    s_ex = np.array(pi["smol_max"]) - np.array(pi["filler_mean"])
    r_ex = np.array(pi["ruler_max"]) - np.array(pi["filler_mean"])
    deltas = [summ["smol"]["max_mean"] - f_ref, summ["ruler_pk"]["max_mean"] - f_ref]
    # Paired SE of per-item excess vector (exact item-paired uncertainty)
    ses = [float(np.std(s_ex, ddof=1) / np.sqrt(len(s_ex))), float(np.std(r_ex, ddof=1) / np.sqrt(len(r_ex)))]
    cols = [BLUE, RED]
    fills = [BLUE_FILL, RED_FILL]
    cx = np.array([0, 1])

    ax_exc.axhline(0.0, color=QUIET, lw=1.0)
    ax_exc.bar(cx, deltas, color=fills, edgecolor=cols, lw=1.4, width=0.52, alpha=0.75, zorder=2)
    # Strip plot of all 24 items
    ax_exc.scatter(np.zeros_like(s_ex) + rng.uniform(-0.15, 0.15, len(s_ex)), s_ex, color=BLUE, s=16, alpha=0.68, edgecolor=BG, lw=0.35, zorder=3)
    ax_exc.scatter(np.ones_like(r_ex) + rng.uniform(-0.15, 0.15, len(r_ex)), r_ex, color=RED, s=16, alpha=0.68, edgecolor=BG, lw=0.35, zorder=3)
    ax_exc.errorbar(cx, deltas, yerr=ses, fmt="none", ecolor=INK, elinewidth=1.4, capsize=4.0, zorder=4)

    ax_exc.text(0, max(float(s_ex.max()), deltas[0] + ses[0]) + 0.25, f"+{deltas[0]:.2f} nats\n(filler noise)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=BLUE)
    ax_exc.text(1, max(float(r_ex.max()), deltas[1] + ses[1]) + 0.25, f"+{deltas[1]:.2f} nats\n({deltas[1]/deltas[0]:.1f}× higher)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=RED)
    ax_exc.set_xticks(cx)
    ax_exc.set_xticklabels(["SMOL-TASKS\n(natural clue)", "RULER\n(passkey)"], fontsize=9.0)
    ax_exc.set_ylabel("Excess Peak NLL (nats)", fontsize=9.4)
    ax_exc.set_title("B. Excess Over Filler", loc="left", fontsize=10.2, fontweight="bold", pad=8)
    ax_exc.set_ylim(-2.1, 4.9)
    ax_exc.grid(axis="y", color=GRID, lw=0.7)

    # ── Panel C: Empirical Blind-Detector ROC Curves (No Query!) ──
    rf, rt, r_auc = np.array(roc["ruler_pk"]["fpr"]), np.array(roc["ruler_pk"]["tpr"]), roc["ruler_pk"]["auc"]
    sf, st, s_auc = np.array(roc["smol"]["fpr"]), np.array(roc["smol"]["tpr"]), roc["smol"]["auc"]

    ax_roc.plot([0, 1], [0, 1], color=QUIET, ls="--", lw=1.1, zorder=1)
    ax_roc.fill_between(rf, rf, rt, where=(rt >= rf), color=RED_FILL, alpha=0.35, zorder=2)
    ax_roc.plot(rf, rt, color=RED, lw=2.2, zorder=4)
    ax_roc.fill_between(sf, sf, st, where=(st >= sf), color=BLUE_FILL, alpha=0.35, zorder=2)
    ax_roc.plot(sf, st, color=BLUE, lw=2.1, zorder=5)

    ax_roc.text(0.23, 0.86, f"RULER\nAUROC = {r_auc:.2f}", color=RED, fontsize=8.6, fontweight="bold", ha="left", va="center")
    ax_roc.text(0.47, 0.26, f"SMOL-TASKS\nAUROC = {s_auc:.2f}", color=BLUE, fontsize=8.8, fontweight="bold", ha="left", va="center")
    ax_roc.text(0.74, 0.61, "Random chance", color=QUIET, fontsize=8.2, style="italic", ha="center", va="center", rotation=42,
                bbox=dict(facecolor=BG, edgecolor="none", alpha=0.85, pad=0.8))
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("False Positive Rate", fontsize=9.4, style="italic")
    ax_roc.set_ylabel("True Positive Rate", fontsize=9.4)
    ax_roc.set_title("C. Blind Detector ROC", loc="left", fontsize=10.2, fontweight="bold", pad=8)
    ax_roc.grid(color=GRID, lw=0.7)

    _save(fig, "fig1_surprisal_spike")


TASK_PRETTY = {
    "conditional_modus": "Conditional Modus",
    "container_state": "Container State",
    "multihop_3hop": "3-Hop Tracing",
    "multihop_4hop": "4-Hop Tracing",
    "multihop_6hop": "6-Hop Tracing",
    "multihop_8hop": "8-Hop Tracing",
    "multihop_bridge": "Multi-Hop Bridge",
    "negation_retraction": "Negation Retraction",
    "number_pattern": "Number Pattern",
    "physical_affordance": "Physical Affordance",
    "realistic_retrieval": "Realistic Retrieval",
    "reversal_curse": "Reversal Curse",
    "rule_induction": "Rule Induction",
    "set_membership": "Set Membership",
    "spatial_frame": "Spatial Frame",
    "split_elimination": "Split Elimination",
    "transitive_order": "Transitive Order",
}


def make_fig2_premise_ablated() -> None:
    aud = json.load(open(DDIR / "audit_v2_256.json"))["premise_ablated"]
    full_d = json.load(open(R256 / "qwen3_0.6b.json"))
    full_map = {r["task_name"]: r["prob_mass"] for r in full_d["results"]}

    tasks = sorted(aud.keys(), key=lambda t: full_map[t] - aud[t]["close_pm"])
    y = np.arange(len(tasks))

    fig, ax = plt.subplots(figsize=(11.2, 3.45))
    for i, t in enumerate(tasks):
        c = aud[t]["chance"] * 100
        cl = aud[t]["close_pm"] * 100
        fl = full_map[t] * 100
        ax.plot([c, c], [i - 0.38, i + 0.38], color="#333333", lw=1.4, ls="--", zorder=1.5)
        ax.plot([cl, fl], [i, i], color=BLUE_FILL if fl >= cl else RED_FILL, lw=2.6, zorder=2)
        near = abs(fl - cl) < 2.2
        dy_cl = -0.25 if near else 0.0
        dy_fl = +0.25 if near else 0.0
        ax.scatter([cl], [i + dy_cl], facecolor=BG, edgecolor=RED, lw=1.5, s=36, zorder=4, label="Closing sentence only (premises removed)" if i == 0 else "")
        ax.scatter([fl], [i + dy_fl], color=BLUE, s=40, edgecolor=BG, lw=0.5, zorder=3, label="Full prompt (Qwen3-0.6B)" if i == 0 else "")
        if fl >= cl:
            right_x = max(fl, c) + 1.5
            left_x = min(cl, c) - 1.5
            ax.text(left_x, i, f"{cl:.1f}%", va="center", ha="right", fontsize=8.8, color=RED,
                    bbox=dict(facecolor=BG, edgecolor="none", pad=0.6), zorder=5)
            ax.text(right_x, i, f"{fl:.1f}%", va="center", ha="left", fontsize=9.0, fontweight="bold", color=BLUE,
                    bbox=dict(facecolor=BG, edgecolor="none", pad=0.6), zorder=5)
        else:
            ax.text(cl + 1.5, i, f"{cl:.1f}%", va="center", ha="left", fontsize=8.8, color=RED,
                    bbox=dict(facecolor=BG, edgecolor="none", pad=0.6), zorder=5)
            ax.text(fl - 1.5, i, f"{fl:.1f}%", va="center", ha="right", fontsize=9.0, fontweight="bold", color=BLUE,
                    bbox=dict(facecolor=BG, edgecolor="none", pad=0.6), zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels([TASK_PRETTY.get(t, t) for t in tasks], fontsize=9.8)
    ax.set_xlabel("Normalized Gold Probability Mass (%)", fontsize=10.2, style="italic")
    ax.set_xlim(12, 64)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, fontsize=9.6)
    ax.text(63, 0.08, "Dashed tick = exact task chance", ha="right", va="bottom", fontsize=8.8, style="italic", color=QUIET)

    _save(fig, "fig2_premise_ablated")


def make_fig3_correlations() -> None:
    models = [
        ("Pythia-70M", "pythia_70m", QUIET),
        ("Pythia-160M", "pythia_160m", QUIET),
        ("GPT-2 124M", "gpt2_124m", QUIET),
        ("OPT-125M", "opt_125m", QUIET),
        ("Mamba-130M", "mamba_130m", GREEN),
        ("SmolLM2-135M", "smollm2_135m", BLUE),
        ("Mamba-370M", "mamba_370m", GREEN),
        ("LFM2-350M", "lfm2_350m", GREEN),
        ("SmolLM2-360M", "smollm2_360m", BLUE),
        ("LFM2-1.2B", "lfm2_1.2b", GREEN),
        ("OLMo-2-1B", "olmo2_1b", OCHRE),
        ("Qwen3-0.6B", "qwen3_0.6b", BLUE),
        ("SmolLM2-1.7B", "smollm2_1.7b", BLUE),
        ("Qwen3-1.7B", "qwen3_1.7b", BLUE),
        ("Gemma-3-4B", "gemma3_4b", OCHRE),
        ("SmolLM3-3B", "smollm3_3b", BLUE),
        ("OLMo-3-7B", "olmo3_7b", OCHRE),
        ("Nanbeige4-3B", "nanbeige4_3b", OCHRE),
        ("Qwen3-4B", "qwen3_4b", BLUE),
    ]
    online_t = {"split_elimination", "realistic_retrieval", "negation_retraction", "container_state", "reversal_curse", "physical_affordance"}
    data = {k: json.load(open(R256 / f"{k}.json")) for _, k, _ in models}

    x_on = np.array([np.mean([r["prob_mass"] for r in data[k]["results"] if r["task_name"] in online_t]) * 100 for _, k, _ in models])
    y_all = np.array([data[k]["summary"]["overall"]["prob_mass"] * 100 for _, k, _ in models])
    r_on = float(np.corrcoef(x_on, y_all)[0, 1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    m_, b_ = np.polyfit(x_on, y_all, 1)
    xs = np.linspace(x_on.min() - 2.0, x_on.max() + 2.0, 50)
    ax1.plot(xs, m_ * xs + b_, color=NEUTRAL, lw=1.8, ls="--", zorder=1)
    label_pos = {
        "Pythia-70M": (35.0, 32.5),
        "GPT-2 124M": (29.5, 40.0),
        "SmolLM2-135M": (42.5, 36.8),
        "SmolLM2-360M": (37.5, 44.8),
        "LFM2-1.2B": (50.2, 39.2),
        "Qwen3-0.6B": (42.0, 49.0),
        "SmolLM2-1.7B": (58.5, 46.2),
        "Qwen3-1.7B": (50.0, 55.2),
        "Gemma-3-4B": (64.8, 50.6),
        "Nanbeige4-3B": (55.5, 58.2),
        "Qwen3-4B": (59.0, 60.5),
    }
    marker_map = {QUIET: "o", GREEN: "s", BLUE: "^", OCHRE: "D"}
    for (lbl, k, col), xo, ya in zip(models, x_on, y_all):
        sz = 54 if lbl in ("Qwen3-4B", "Pythia-70M", "Qwen3-0.6B") else 38
        z_ord = 4.6 if lbl in label_pos else 3.2
        ax1.scatter([xo], [ya], color=col, marker=marker_map[col], s=sz, zorder=z_ord, edgecolor=BG, lw=0.95)
        if lbl in label_pos:
            tx, ty = label_pos[lbl]
            ax1.annotate(
                lbl, (xo, ya), xytext=(tx, ty), fontsize=8.2,
                fontweight="normal",
                color=col, va="center", zorder=5,
                arrowprops=dict(arrowstyle="-", color=col if lbl == "Gemma-3-4B" else NEUTRAL, lw=0.9),
            )
    from matplotlib.lines import Line2D
    fam_handles = [
        Line2D([0], [0], marker="o", color="w", label="Legacy (Pythia/GPT-2/OPT)", markerfacecolor=QUIET, markersize=6.2),
        Line2D([0], [0], marker="s", color="w", label="SSM / Hybrid (Mamba/LFM2)", markerfacecolor=GREEN, markersize=6.2),
        Line2D([0], [0], marker="^", color="w", label="SmolLM2/3 & Qwen3", markerfacecolor=BLUE, markersize=6.2),
        Line2D([0], [0], marker="D", color="w", label="OLMo / Gemma / Nanbeige", markerfacecolor=OCHRE, markersize=6.2),
    ]
    ax1.legend(handles=fam_handles, frameon=True, facecolor=BG, edgecolor=GRID, loc="lower right", fontsize=7.6, borderpad=0.35, labelspacing=0.25, handletextpad=0.3)
    ax1.text(0.05, 0.90, f"Pearson r = {r_on:.3f} ({len(models)} models, N=256)", transform=ax1.transAxes, fontsize=9.8, fontweight="bold", color=BLUE)
    ax1.set_xlim(28, 73)
    ax1.set_ylim(31.5, 62.5)
    ax1.set_xlabel("Online 6-Task Proxy Mean (%)", fontsize=9.5, style="italic")
    ax1.set_ylabel("Full 17-Task Suite Mean (%)", fontsize=9.5)
    ax1.set_title("A. Fast Online Proxy vs. Full 17-Task Suite", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(color=GRID, lw=0.8)

    v_pm = y_all
    v_ch = np.array([data[k]["summary"]["overall"]["acc_choice"] * 100 for _, k, _ in models])
    v_gr = np.array([data[k]["summary"]["overall"]["acc_greedy"] * 100 for _, k, _ in models])
    v_bpb = np.array([-data[k]["summary"]["overall"]["bpb_gold"] for _, k, _ in models])
    mat = np.corrcoef(np.vstack([v_pm, v_ch, v_gr, v_bpb]))
    labels = ["Prob Mass", "Choice Acc", "Greedy Acc", "−Gold BPB"]
    ax2.imshow(mat, vmin=0.85, vmax=1.0, cmap="Blues")
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            ax2.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9.6, fontweight="bold",
                     color="#ffffff" if val > 0.93 else INK)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(labels, fontsize=8.8, rotation=20, ha="right")
    ax2.set_yticks(range(4)); ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.set_title(f"B. Cross-Metric Correlation ({len(models)} Models)", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax2.spines["left"].set_visible(False); ax2.spines["bottom"].set_visible(False)

    _save(fig, "fig3_correlations")


def make_fig4_length_and_recency() -> None:
    models = [
        ("Qwen3-0.6B", "qwen3_0.6b", BLUE),
        ("SmolLM2-360M", "smollm2_360m", OCHRE),
        ("LFM2-350M", "lfm2_350m", GREEN),
        ("SmolLM2-135M", "smollm2_135m", RED),
    ]
    lengths = ["short", "1k", "2k", "4k", "8k"]
    x_map = {lt: i for i, lt in enumerate(lengths)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.65))
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Prob Mass vs Context Length (Short to 8K) — right-margin labels, N=128 per task
    end_off_a = {
        "Qwen3-0.6B": +0.3,
        "SmolLM2-360M": -0.35,
        "LFM2-350M": +0.45,
        "SmolLM2-135M": -0.15,
    }
    d256 = R256 / "diagnostics"
    for lbl, tag, col in models:
        d = json.load(open(d256 / f"long_depth128_{tag}.json"))
        xs, ys = [], []
        for lt in lengths:
            rows = [r["prob_mass"] * 100 for r in d["results"] if r["length_tier"] == lt]
            if rows:
                xs.append(x_map[lt]); ys.append(float(np.mean(rows)))
        ax1.plot(xs, ys, color=col, lw=2.3, marker="o", ms=5.5)
        ax1.text(xs[-1] + 0.14, ys[-1] + end_off_a[lbl], f"{lbl} ({ys[-1]:.1f}%)", va="center", ha="left", fontsize=8.4, fontweight="bold", color=col)

    long_tasks = ("realistic_retrieval", "negation_retraction", "container_state", "reversal_curse")
    cdir = ROOT / "corpus/v1_authored/short"
    long_chance = float(np.mean([
        np.mean([1.0 / (1 + len(json.loads(line)["distractors"])) for line in open(cdir / f"{tk}.jsonl") if line.strip()]) * 100
        for tk in long_tasks
    ]))
    ax1.plot([-0.2, 4.06], [long_chance, long_chance], color=QUIET, ls="--", lw=1.1, zorder=1)
    ax1.text(0.05, long_chance - 0.55, f"Chance ({long_chance:.1f}%)", ha="left", va="top", fontsize=8.3, style="italic", color=QUIET)
    ax1.set_xticks(range(len(lengths))); ax1.set_xticklabels(["Short", "1K", "2K", "4K", "8K"], fontsize=9.2)
    ax1.set_xlim(-0.2, 5.55)
    ax1.set_ylim(23.2, 48.0)
    ax1.set_yticks([25, 30, 35, 40, 45])
    ax1.set_ylabel("Mean Prob Mass across 4 Long Tasks (%)", fontsize=9.5)
    ax1.set_xlabel("Context length tier", fontsize=9.5, style="italic")
    ax1.set_title("A. Context-Length Retention (N=128/task, Short to 8K)", loc="left", fontsize=10.2, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID, lw=0.8)

    # Panel B: Recency / Clue-Depth Profile (binned across 1K-8K, N=128/task)
    bins = [(0.0, 0.25, "0–25%\n(Early)"), (0.25, 0.50, "25–50%"), (0.50, 0.75, "50–75%"), (0.75, 1.01, "75–100%\n(Recent)")]
    bx = np.arange(len(bins))
    b_off = {"Qwen3-0.6B": +0.6, "SmolLM2-360M": -0.3, "LFM2-350M": -0.4, "SmolLM2-135M": 0.0}
    for lbl, tag, col in models:
        d = json.load(open(d256 / f"long_depth128_{tag}.json"))
        by_bin = [[] for _ in bins]
        for r in d["results"]:
            if r["length_tier"] == "short":
                continue
            for it in r.get("per_item", []):
                gd = it.get("depth", -1)
                if gd < 0:
                    continue
                for bi, (lo, hi, _) in enumerate(bins):
                    if lo <= gd < hi:
                        by_bin[bi].append(it["pm"] * 100)
                        break
        means = [float(np.mean(b)) if b else np.nan for b in by_bin]
        ax2.plot(bx, means, color=col, lw=2.3, marker="s", ms=5.4)
        ax2.text(bx[-1] + 0.12, means[-1] + b_off[lbl], f"{lbl} ({means[-1]:.1f}%)", va="center", ha="left", fontsize=8.3, fontweight="bold", color=col)

    ax2.plot([-0.2, 3.06], [long_chance, long_chance], color=QUIET, ls="--", lw=1.1, zorder=1)
    ax2.text(0.05, long_chance - 0.55, f"Chance ({long_chance:.1f}%)", ha="left", va="top", fontsize=8.3, style="italic", color=QUIET)
    ax2.set_xticks(bx); ax2.set_xticklabels([b[2] for b in bins], fontsize=8.8)
    ax2.set_xlim(-0.2, 4.65)
    ax2.set_ylim(23.2, 45.5)
    ax2.set_yticks([25, 30, 35, 40, 45])
    ax2.set_xlabel("Normalized gold clue depth in prompt (1K–8K)", fontsize=9.5, style="italic")
    ax2.set_ylabel("Mean Prob Mass (%)", fontsize=9.5)
    ax2.set_title("B. Clue-Depth & Recency Profile (1K–8K)", loc="left", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=GRID, lw=0.8)

    _save(fig, "fig4_length_and_recency")


def make_fig5_scaling_and_redundancy() -> None:
    models = [
        ("Pythia-70M (Pile)", "pythia_70m", NEUTRAL),
        ("Pythia-160M (Pile)", "pythia_160m", NEUTRAL),
        ("GPT-2-124M (WebText)", "gpt2_124m", NEUTRAL),
        ("OPT-125M (Pile+Web)", "opt_125m", NEUTRAL),
        ("Mamba-130M (SSM)", "mamba_130m", NEUTRAL),
        ("SmolLM2-135M (FineWeb)", "smollm2_135m", BLUE),
        ("Mamba-370M (SSM)", "mamba_370m", NEUTRAL),
        ("LFM2-350M (Hybrid)", "lfm2_350m", GREEN_FILL),
        ("SmolLM2-360M (FineWeb)", "smollm2_360m", BLUE),
        ("LFM2-1.2B (Hybrid)", "lfm2_1.2b", GREEN_FILL),
        ("OLMo-2-1B (Dolma)", "olmo2_1b", OCHRE),
        ("Qwen3-0.6B (2025)", "qwen3_0.6b", BLUE),
        ("SmolLM2-1.7B (FineWeb)", "smollm2_1.7b", BLUE),
        ("Qwen3-1.7B (2025)", "qwen3_1.7b", BLUE),
        ("Gemma-3-4B (2025)", "gemma3_4b", OCHRE),
        ("SmolLM3-3B (2025)", "smollm3_3b", BLUE),
        ("OLMo-3-7B (2025)", "olmo3_7b", OCHRE),
        ("Nanbeige4-3B (2025)", "nanbeige4_3b", OCHRE),
        ("Qwen3-4B (2025)", "qwen3_4b", BLUE),
    ]
    data = {k: json.load(open(R256 / f"{k}.json")) for _, k, _ in models}
    models.sort(key=lambda m: data[m[1]]["summary"]["overall"]["prob_mass"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.8), gridspec_kw={"width_ratios": [0.95, 1.38]})
    fig.subplots_adjust(wspace=0.42)

    # Panel A: Model & Data-Era Scaling Bars (all 18 public models)
    y = np.arange(len(models))
    vals = [data[k]["summary"]["overall"]["prob_mass"] * 100 for _, k, _ in models]
    cols = [c for _, _, c in models]
    bars = ax1.barh(y, vals, color=cols, height=0.72)
    for bar, v, (lbl, _, col) in zip(bars, vals, models):
        txt_col = BLUE if "Qwen3-4B" in lbl or "SmolLM3" in lbl else INK
        ax1.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=10.2, fontweight="bold", color=txt_col)
    cdir = ROOT / "corpus/v1_authored/short"
    all_chances = [
        np.mean([1.0 / (1 + len(json.loads(line)["distractors"])) for line in open(p) if line.strip()]) * 100
        for p in sorted(cdir.glob("*.jsonl"))
    ]
    chance_all18 = float(np.mean(all_chances))
    ax1.axvline(chance_all18, color=QUIET, ls="--", lw=1.1, zorder=1)
    ax1.text(chance_all18, len(models) - 0.15, f"Chance ({chance_all18:.1f}%)", va="bottom", ha="center", fontsize=9.2, style="italic", color=QUIET,
             bbox=dict(facecolor=BG, edgecolor="none", alpha=0.90, pad=1.0))
    ax1.set_yticks(y); ax1.set_yticklabels([m[0] for m in models], fontsize=10.4)
    ax1.set_ylim(-0.7, len(models) + 0.55)
    ax1.set_xlim(0, 69)
    ax1.set_xticks([0, 15, 30, 45, 60])
    ax1.set_xlabel("All-17 Task Mean Prob Mass (%)", fontsize=11.0, style="italic")
    ax1.set_title(f"A. Scaling Across {len(models)} Public Models (70M–7B)", loc="left", fontsize=12.0, fontweight="bold", pad=12)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor=NEUTRAL, label="Legacy Pile / WebText / SSM"),
            Patch(facecolor=BLUE, label="Curated FineWeb / Qwen3 / SmolLM3"),
            Patch(facecolor=GREEN_FILL, label="Hybrid (LFM2)"),
            Patch(facecolor=OCHRE, label="OLMo / Gemma-3 / Nanbeige4"),
        ],
        frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.11), ncol=2, fontsize=9.6, columnspacing=1.0,
    )

    # Panel B: 18x18 Task Redundancy Matrix across all 18 public models (large legible Title Case labels)
    short_pretty = {
        "analogical_transfer": "Analogical",
        "conditional_modus": "Cond. Modus",
        "container_state": "Container",
        "multihop_3hop": "3-Hop",
        "multihop_4hop": "4-Hop",
        "multihop_6hop": "6-Hop",
        "multihop_8hop": "8-Hop",
        "multihop_bridge": "Bridge",
        "negation_retraction": "Negation",
        "number_pattern": "Num. Pattern",
        "physical_affordance": "Physical",
        "realistic_retrieval": "Retrieval",
        "reversal_curse": "Reversal",
        "rule_induction": "Rule Induct.",
        "set_membership": "Set Member.",
        "spatial_frame": "Spatial",
        "split_elimination": "Split Elim.",
        "transitive_order": "Transitive",
    }
    all_tasks = sorted({r["task_name"] for r in data["qwen3_0.6b"]["results"]})
    tmat = np.array([[next(r["prob_mass"] for r in data[k]["results"] if r["task_name"] == t) for _, k, _ in models] for t in all_tasks])
    tc = np.corrcoef(tmat)
    im = ax2.imshow(tc, vmin=-0.5, vmax=1.0, cmap="RdBu_r")
    lbls = [short_pretty[t] for t in all_tasks]
    ax2.set_xticks(range(len(all_tasks))); ax2.set_xticklabels(lbls, rotation=48, ha="right", fontsize=10.2)
    ax2.set_yticks(range(len(all_tasks))); ax2.set_yticklabels(lbls, fontsize=10.2)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Cross-model Pearson r", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9.5)
    ax2.set_title(f"B. 17×17 Task Correlation Matrix ({len(models)} Models)", loc="left", fontsize=12.0, fontweight="bold", pad=12, y=1.01)

    _save(fig, "fig5_scaling_and_redundancy")


def make_fig0_pipeline() -> None:
    """Crisp 4-stage vector schematic of the SMOL-TASKS construction, audit, weaving, and scoring pipeline."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(13.0, 3.10))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 3.10)
    ax.axis("off")

    CARD_BG = "#ffffff"
    CARD_Y = 0.50
    CARD_H = 2.46
    xs = [0.14, 3.38, 6.66, 9.90]
    ws = [2.88, 2.92, 2.88, 2.94]
    accents = [QUIET, BLUE, OCHRE, GREEN]
    fills = ["#efede8", "#eaf0f6", "#f7f0e2", "#e8f2ea"]
    titles = [
        "1. Exact Task Spec",
        "2. Natural Prose & Gate",
        "3. 2026 Archive Weaving",
        "4. Zero-Format Scoring",
    ]

    for x, w, acc, fl, ttl in zip(xs, ws, accents, fills, titles):
        ax.add_patch(Rectangle(
            (x, CARD_Y), w, CARD_H,
            facecolor=CARD_BG, edgecolor=INK, linewidth=0.95, zorder=2,
        ))
        ax.add_patch(Rectangle(
            (x, CARD_Y + CARD_H - 0.42), w, 0.42,
            facecolor=fl, edgecolor="none", zorder=2.5,
        ))
        ax.plot([x, x + w], [CARD_Y + CARD_H - 0.42, CARD_Y + CARD_H - 0.42], color=INK, lw=0.75, zorder=3)
        ax.text(x + 0.14, CARD_Y + CARD_H - 0.21, ttl, fontsize=10.0, fontweight="bold", color=INK, va="center", zorder=4)

    for i in range(3):
        x0 = xs[i] + ws[i] + 0.05
        x1 = xs[i + 1] - 0.05
        ym = CARD_Y + CARD_H * 0.50
        ax.add_patch(FancyArrowPatch(
            (x0, ym), (x1, ym),
            arrowstyle="-|>,head_length=5.5,head_width=3.4",
            color=INK, lw=1.15, zorder=5,
        ))

    # ── Stage 1: Concrete Ground-Truth Rule Spec ──
    x1 = xs[0] + 0.14
    ax.text(x1, 2.26, "Split Elimination (3 lots)", fontsize=8.4, color=INK, zorder=4)
    rows_s1 = [
        ("Kenya", "held at customs (2×)", RED, "#fbeee9"),
        ("Brazil", "ruined by leak (2×)", RED, "#fbeee9"),
        ("Peru", r"cleared testing (2×) $\to$ Gold", GREEN, "#eaf4ec"),
    ]
    for ri, (ent, desc, col, bgc) in enumerate(rows_s1):
        ry = 1.82 - ri * 0.46
        ax.add_patch(Rectangle((x1, ry - 0.14), 0.62, 0.28, facecolor=bgc, edgecolor=col, lw=0.85, zorder=3))
        ax.text(x1 + 0.31, ry, ent, fontsize=8.0, fontweight="bold" if col == GREEN else "normal", color=col, ha="center", va="center", zorder=4)
        ax.text(x1 + 0.72, ry, desc, fontsize=8.0, fontweight="bold" if col == GREEN else "normal", color=col if col == GREEN else INK, va="center", zorder=4)

    # ── Stage 2: Natural Prose Vignette + 9-Point Gate ──
    x2 = xs[1] + 0.14
    ax.add_patch(Rectangle((x2 - 0.02, 1.56), ws[1] - 0.24, 0.84, facecolor=BG, edgecolor=QUIET, lw=0.7, zorder=3))
    ax.text(x2 + 0.06, 1.98, "\"Roastery dispatch scheduled Kenya,\nBrazil, and Peru... Kenya held; Brazil\nruined; Peru cleared. Printing the\nholiday bag labels for the lot from ___\"", fontsize=7.6, color=INK, va="center", linespacing=1.26, zorder=4)
    checks = [
        ("• 100% symmetry", "• 2× mention parity"),
        ("• High 4-gram div.", "• Ablated ≈ chance"),
    ]
    for ci, (c_left, c_right) in enumerate(checks):
        cy = 1.18 - ci * 0.36
        ax.text(x2, cy, c_left, fontsize=8.0, color=BLUE, va="center", zorder=4)
        ax.text(x2 + 1.32, cy, c_right, fontsize=8.0, color=BLUE, va="center", zorder=4)

    ax.add_patch(FancyArrowPatch(
        (xs[1] + ws[1] * 0.72, CARD_Y - 0.06),
        (xs[1] + ws[1] * 0.22, CARD_Y - 0.06),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=RED, lw=1.1, ls="--", zorder=5,
    ))
    ax.text(xs[1] + ws[1] * 0.47, 0.14, "Any gate fails: reject and rewrite", fontsize=8.0, color=RED, ha="center", va="center", zorder=5)

    # ── Stage 3: Domain-Matched 2026 Archive Stream ──
    x3 = xs[2] + 0.14
    ax.text(x3, 2.26, "Post-cutoff 2026 prose:", fontsize=8.2, color=INK, zorder=4)
    doc_specs = [
        ("Wiki", NEUTRAL, INK, 0.46),
        ("News", NEUTRAL, INK, 0.48),
        ("Clue", BLUE_FILL, BLUE, 0.48),
        ("arXiv", NEUTRAL, INK, 0.50),
        ("News", NEUTRAL, INK, 0.48),
    ]
    dx = x3
    for d_lbl, d_bg, d_ec, dw in doc_specs:
        ax.add_patch(Rectangle((dx, 1.60), dw, 0.46, facecolor=d_bg, edgecolor=d_ec, lw=1.0 if d_lbl == "Clue" else 0.75, zorder=3))
        ax.text(dx + dw / 2, 1.83, d_lbl, fontsize=7.8, fontweight="bold" if d_lbl == "Clue" else "normal", color=d_ec if d_lbl == "Clue" else INK, ha="center", va="center", zorder=4)
        dx += dw + 0.05
    ax.text(x3, 1.24, "4 depth regimes (1K–32K audited; ≤4M):", fontsize=7.9, color=OCHRE, zorder=4)
    ax.text(x3, 0.90, "uniform · middle · early · Dirichlet", fontsize=8.0, color=INK, zorder=4)

    # ── Stage 4: Zero-Format Continuation Scoring ──
    x4 = xs[3] + 0.14
    ax.text(x4, 2.26, r"Exact $\ell_i = \log P_\theta(c_i \mid x)$:", fontsize=8.3, color=INK, zorder=4)
    bar_specs = [
        ("Peru (gold)", 0.72, GREEN),
        ("Kenya", 0.17, NEUTRAL),
        ("Brazil", 0.11, NEUTRAL),
    ]
    for bi, (blbl, bval, bcol) in enumerate(bar_specs):
        by = 1.86 - bi * 0.34
        ax.text(x4, by, blbl, fontsize=8.0, fontweight="bold" if bi == 0 else "normal", color=GREEN if bi == 0 else QUIET, va="center", zorder=4)
        bx0 = x4 + 0.94
        bmax = 1.52
        ax.add_patch(Rectangle((bx0, by - 0.10), bmax, 0.20, facecolor=GRID, edgecolor="none", zorder=2.8))
        ax.add_patch(Rectangle((bx0, by - 0.10), bmax * bval, 0.20, facecolor=bcol, edgecolor="none", zorder=3.2))
        ax.text(bx0 + bmax * bval + 0.06, by, f"{int(bval*100)}%", fontsize=7.9, fontweight="bold" if bi == 0 else "normal", color=GREEN if bi == 0 else QUIET, va="center", zorder=4)

    ax.text(x4, 0.84, "Prob Mass · Choice · Greedy · Gold BPB", fontsize=7.6, color=GREEN, zorder=4)

    _save(fig, "fig0_pipeline")


def make_fig7_arch_diff() -> None:
    """Deterministic Vaswani + Raschka-inspired bottom-to-top architecture comparison
    built on `chartcraft.arch_diagram.ArchCanvas` with 100% PyTorch-exact dataflow
    (verified against train_ref_baseline.py), post-attention headwise sigmoid gating,
    true Block AttnRes depth reads/flushes, and per-tensor Muon [M] / AdamW [A] tags.
    """
    import sys as _sys
    _papers_root = str(ROOT.parent)
    if _papers_root not in _sys.path:
        _sys.path.insert(0, _papers_root)
    from chartcraft.arch_diagram import ArchCanvas, PALETTE

    c = ArchCanvas(width=14.0, height=11.15)
    ax = c.ax

    # ── Top Headers (clean, zero tiny italic subtitles!) ──
    L_CX = 2.60
    R_CX = 9.55
    ax.text(L_CX, 10.90, "Classic Pre-LN GPT-2", fontsize=11.8, fontweight="bold", color=PALETTE["ink"], ha="center", va="center")
    ax.text(R_CX, 10.90, "Modern 2026 Dense", fontsize=11.8, fontweight="bold", color="#1d4ed8", ha="center", va="center")

    # Subtle vertical divider
    ax.plot([5.15, 5.15], [0.75, 11.05], color=PALETTE["divider"], lw=1.0, ls="--", zorder=1)

    # Shared horizontal landmark Y-levels (Raschka-style side-by-side alignment!)
    Y_IN   = 1.02
    Y_EMB  = 1.74
    Y_FNRM = 9.04
    Y_HEAD = 9.64
    Y_LOSS = 10.42

    # ═══════════════════════════════════════════════════════════════════
    # LEFT STACK: Classic Pre-LN GPT-2 (Every learnable block = AdamW border)
    # ═══════════════════════════════════════════════════════════════════
    c.node(L_CX, Y_IN, 2.75, 0.36, "Input Token IDs (GPT-2 BPE)", style="white", fs=8.0, opt="none")
    c.arrow(L_CX, Y_IN + 0.19, L_CX, Y_EMB - 0.24)
    c.node(L_CX, Y_EMB, 3.25, 0.46, "Token Embedding\n+ Learned Positional Embedding", style="io", fs=7.9, opt="adamw")
    c.arrow(L_CX, Y_EMB + 0.24, L_CX, 2.44)

    # Repeated Transformer Block (x L) with Vaswani left bracket
    c.region(0.84, 2.46, 3.58, 5.66, fc="#ffffff", ec="#94a3b8", ls="-", lw=0.95, radius=0.10, z=1.5)
    c.bracket(0.46, 2.46, 8.12, r"$\times\, L$", side="left", color=PALETTE["muted"], fs=9.4)

    # Attention sublayer
    c.node(L_CX, 2.86, 2.50, 0.36, "Pre-LayerNorm", style="neutral", fs=8.0, opt="adamw")
    c.arrow(L_CX, 3.05, L_CX, 3.38)
    c.node(L_CX, 3.60, 2.90, 0.42, r"Linear $W_Q, W_K, W_V$ (Full MHA)", style="neutral", fs=7.9, opt="adamw")
    c.arrow(L_CX, 3.82, L_CX, 4.16)
    c.node(L_CX, 4.42, 2.90, 0.50, "Causal Scaled Dot-Product\nAttention (Full Sequence)", style="neutral", fs=7.9, opt="none")
    c.arrow(L_CX, 4.68, L_CX, 4.98)
    c.node(L_CX, 5.18, 2.50, 0.36, r"Output Projection ($W_O$)", style="neutral", fs=7.9, opt="adamw")
    c.arrow(L_CX, 5.37, L_CX, 5.64)
    c.op(L_CX, 5.80, "+", style="white")
    c.ortho_arrow([(L_CX, 2.30), (1.06, 2.30), (1.06, 5.80), (L_CX - 0.16, 5.80)], color="#5c6470", lw=1.05)

    # FFN sublayer
    c.arrow(L_CX, 5.96, L_CX, 6.26)
    c.node(L_CX, 6.46, 2.50, 0.36, "Pre-LayerNorm", style="neutral", fs=8.0, opt="adamw")
    c.arrow(L_CX, 6.65, L_CX, 6.94)
    c.node(L_CX, 7.22, 2.90, 0.54, r"Feed-Forward MLP ($4d$)" + "\nLinear $\\to$ GELU $\\to$ Linear", style="neutral", fs=7.9, opt="adamw")
    c.arrow(L_CX, 7.50, L_CX, 7.72)
    c.op(L_CX, 7.88, "+", style="white")
    c.ortho_arrow([(L_CX, 6.10), (1.06, 6.10), (1.06, 7.88), (L_CX - 0.16, 7.88)], color="#5c6470", lw=1.05)

    # Output Head & Loss (aligned horizontally with Modern stack!)
    c.arrow(L_CX, 8.04, L_CX, Y_FNRM - 0.19)
    c.node(L_CX, Y_FNRM, 2.50, 0.36, "Final LayerNorm", style="neutral", fs=8.0, opt="adamw")
    c.arrow(L_CX, Y_FNRM + 0.19, L_CX, Y_HEAD - 0.19)
    c.node(L_CX, Y_HEAD, 2.75, 0.36, "LM Head (Tied Emb.)", style="io", fs=8.0, opt="adamw")
    c.arrow(L_CX, Y_HEAD + 0.19, L_CX, Y_LOSS - 0.21)
    c.node(L_CX, Y_LOSS, 3.05, 0.40, "Logits · Standard Cross-Entropy", style="white", fs=8.0, bold=True, opt="none")

    # ═══════════════════════════════════════════════════════════════════
    # RIGHT STACK: Modern 2026 Dense (Fill = Role, Border = Optimizer!)
    # ═══════════════════════════════════════════════════════════════════
    AX_X = 8.20   # Main attention/FFN spine center
    G_X  = 11.20  # Parallel Headwise Sigmoid Gate track
    BANK_X = 12.72  # 4-Block AttnRes Bank (cleanly OUTSIDE x L container!)

    # Input & Embeddings
    c.node(AX_X, Y_IN, 2.75, 0.36, "Input Token IDs (GPT-2 BPE)", style="white", fs=8.0, opt="none")
    c.arrow(AX_X, Y_IN + 0.19, AX_X, Y_EMB - 0.24)
    c.node(AX_X, Y_EMB, 3.35, 0.46, "Token Embedding\n(No Learned Positional Emb.)", style="io", fs=7.9, bold=True, opt="adamw")
    # Seed completed_blocks = [x] into the 4-Block AttnRes bank
    c.ortho_arrow([(AX_X, Y_EMB + 0.24), (AX_X, 2.16), (BANK_X, 2.16), (BANK_X, 3.38)], color="#a85d14", lw=1.25)
    ax.text(10.55, 2.24, "initialize bank & accumulator", fontsize=6.9, style="italic", color="#a85d14", ha="center", va="bottom", zorder=4)

    # Repeated Transformer Block (x L) cleanly enclosing all intra-block ops
    c.region(5.48, 2.46, 6.52, 5.66, fc="#fbfcfe", ec="#94a3b8", ls="-", lw=0.95, radius=0.10, z=1.5)
    c.bracket(13.48, 2.46, 8.12, r"$\times\, L$", side="right", color=PALETTE["muted"], fs=9.4)

    # ── External 4-Block AttnRes Bank (AdamW border!) ──
    c.node(BANK_X, 5.74, 1.06, 4.70, "4-Block\nAttnRes\nBank\n\n(flush\nevery\nL/4)", style="gate", fs=7.4, bold=True, opt="adamw")

    # 1) Pre-Attention AttnRes Mix read -> Pre-RMSNorm (AdamW border)
    c.node(AX_X, 2.76, 2.95, 0.34, "Pre-RMSNorm (from AttnRes Mix)", style="norm", fs=7.6, bold=True, opt="adamw")
    c.ortho_arrow([(BANK_X - 0.54, 4.00), (12.08, 4.00), (12.08, 2.76), (AX_X + 1.49, 2.76)], color="#a85d14", lw=1.2)
    ax.text(10.88, 2.84, "AttnRes read", fontsize=6.7, fontweight="bold", color="#a85d14", ha="center", va="bottom", zorder=4)

    # Split from Pre-RMSNorm into Q, K, V, and parallel Gate g
    y_split = 3.10
    ax.plot([AX_X, AX_X], [2.94, y_split], color=PALETTE["line"], lw=1.05, zorder=3.2)
    Q_X, K_X, V_X = 6.45, 8.22, 9.82
    ax.plot([Q_X, G_X], [y_split, y_split], color=PALETTE["line"], lw=1.05, zorder=3.2)
    c.arrow(Q_X, y_split, Q_X, 3.30)
    c.arrow(K_X, y_split, K_X, 3.30)
    c.arrow(V_X, y_split, V_X, 3.58)
    c.arrow(G_X, y_split, G_X, 4.10, color="#a85d14", lw=1.15)

    # Q, K, V projections (2D Muon solid cobalt border!) + QK-Norm
    c.node(Q_X, 3.50, 1.52, 0.38, r"$W_Q \to$ QK-Norm", style="attn", fs=7.3, bold=True, opt="muon")
    c.node(K_X, 3.50, 1.78, 0.38, r"$W_K$ (GQA) $\to$ QK-Norm", style="attn", fs=7.0, bold=True, opt="muon")
    c.node(V_X, 3.84, 1.16, 0.48, r"$W_V$" + "\n(4:1 GQA)", style="attn", fs=7.3, bold=True, opt="muon")

    # Partial-RoPE / Global SSMax (AdamW border) and Partial-RoPE / Global NoPE (param-free)
    c.arrow(Q_X, 3.70, Q_X, 3.92)
    c.arrow(K_X, 3.70, K_X, 3.92)
    c.node(Q_X, 4.14, 1.54, 0.42, "3:1 Partial-RoPE\n/ Global SSMax", style="gate", fs=6.9, bold=True, opt="adamw")
    c.node(K_X, 4.14, 1.54, 0.42, "3:1 Partial-RoPE\n/ Global NoPE", style="attn", fs=6.9, bold=True, opt="none")

    # Feed Q, K, V into Scaled Dot-Product Attention (param-free)
    c.arrow(Q_X, 4.36, Q_X, 4.58)
    c.arrow(K_X, 4.36, K_X, 4.58)
    c.arrow(V_X, 4.09, V_X, 4.58)
    c.node(AX_X, 4.82, 4.25, 0.44, "Scaled Dot-Product Attention (4:1 GQA)\n3:1 Local Sliding Window / Global Causal", style="attn", fs=7.4, bold=True, opt="none")

    # Parallel Headwise Sigmoid Gate branch (2D W_g -> Muon border!) -> multiplies AFTER attention, BEFORE W_O!
    c.node(G_X, 4.42, 1.28, 0.60, r"$\sigma(W_g h)$" + "\nHeadwise\nGate", style="gate", fs=7.1, bold=True, opt="muon")
    c.arrow(AX_X, 5.05, AX_X, 5.26)
    c.op(AX_X, 5.42, r"$\otimes$", style="gate", fs=11.0)
    c.ortho_arrow([(G_X, 4.73), (G_X, 5.42), (AX_X + 0.16, 5.42)], color="#a85d14", lw=1.15)

    # Output Projection W_O (2D Muon border!) -> direct horizontal dashed accumulate into bank!
    c.arrow(AX_X, 5.58, AX_X, 5.76)
    c.node(AX_X, 5.95, 2.55, 0.34, r"Output Projection ($W_O$)", style="attn", fs=7.8, bold=True, opt="muon")
    c.ortho_arrow([(AX_X + 1.29, 5.95), (BANK_X - 0.54, 5.95)], color="#a85d14", lw=1.15, ls="--")
    ax.text(10.82, 6.02, "accumulate attn", fontsize=6.7, style="italic", color="#a85d14", ha="center", va="bottom", zorder=4)

    # 2) Pre-MLP AttnRes Mix read -> Pre-RMSNorm (AdamW border)
    c.node(AX_X, 6.56, 2.95, 0.34, "Pre-RMSNorm (from AttnRes Mix)", style="norm", fs=7.6, bold=True, opt="adamw")
    c.ortho_arrow([(BANK_X - 0.54, 6.56), (AX_X + 1.49, 6.56)], color="#a85d14", lw=1.2)
    ax.text(10.92, 6.63, "AttnRes read", fontsize=6.7, fontweight="bold", color="#a85d14", ha="center", va="bottom", zorder=4)

    # Symmetric Y-fork from Pre-RMSNorm into SiLU(W_gate h) and W_up h (both 2D Muon border!)
    y_ffn_split = 6.88
    ax.plot([AX_X, AX_X], [6.74, y_ffn_split], color=PALETTE["line"], lw=1.05, zorder=3.2)
    ax.plot([6.80, 9.60], [y_ffn_split, y_ffn_split], color=PALETTE["line"], lw=1.05, zorder=3.2)
    c.arrow(6.80, y_ffn_split, 6.80, 7.06)
    c.arrow(9.60, y_ffn_split, 9.60, 7.06)

    c.node(6.80, 7.25, 1.72, 0.36, r"$\mathrm{SiLU}(W_{\mathrm{gate}} h)$", style="norm", fs=7.4, bold=True, opt="muon")
    c.node(9.60, 7.25, 1.45, 0.36, r"$W_{\mathrm{up}} h$", style="norm", fs=7.4, bold=True, opt="muon")
    c.op(AX_X, 7.25, r"$\otimes$", style="norm", r=0.135, fs=10.5)
    c.arrow(7.68, 7.25, AX_X - 0.15, 7.25)
    c.arrow(8.86, 7.25, AX_X + 0.15, 7.25)

    # SwiGLU W_down (2D Muon border!) -> direct horizontal dashed accumulate into bank!
    c.arrow(AX_X, 7.40, AX_X, 7.62)
    c.node(AX_X, 7.82, 3.05, 0.34, r"SwiGLU $W_{\mathrm{down}}$ ($\frac{19}{6}d$, param-matched)", style="norm", fs=7.4, bold=True, opt="muon")
    c.ortho_arrow([(AX_X + 1.54, 7.82), (BANK_X - 0.54, 7.82)], color="#a85d14", lw=1.15, ls="--")
    ax.text(10.96, 7.89, "accumulate MLP", fontsize=6.7, style="italic", color="#a85d14", ha="center", va="bottom", zorder=4)

    # Final AttnRes Mix read after x L loop -> Final RMSNorm -> LM Head -> Logits + z-loss
    c.node(AX_X, 8.46, 2.75, 0.32, "Final AttnRes Mix Read", style="gate", fs=7.5, bold=True, opt="adamw")
    c.ortho_arrow([(BANK_X, 8.10), (BANK_X, 8.46), (AX_X + 1.39, 8.46)], color="#a85d14", lw=1.25)
    c.arrow(AX_X, 8.63, AX_X, Y_FNRM - 0.19)
    c.node(AX_X, Y_FNRM, 2.55, 0.36, "Final RMSNorm", style="norm", fs=8.0, bold=True, opt="adamw")
    c.arrow(AX_X, Y_FNRM + 0.19, AX_X, Y_HEAD - 0.19)
    c.node(AX_X, Y_HEAD, 2.85, 0.36, "LM Head (Tied Emb.)", style="io", fs=8.0, bold=True, opt="adamw")
    c.arrow(AX_X, Y_HEAD + 0.19, AX_X, Y_LOSS - 0.21)
    c.node(AX_X, Y_LOSS, 3.55, 0.40, r"Logits · Cross-Entropy + $10^{-4}$ z-loss", style="gate", fs=8.0, bold=True, opt="none")

    # ── Clean Two-Row Orthogonal Legend Strip (Row 1 = Fill Role, Row 2 = Border Optimizer) ──
    c.legend([
        ("neutral", "Classic / Shared"),
        ("attn",    "Hybrid GQA & QK-Norm"),
        ("norm",    "RMSNorm & SwiGLU"),
        ("gate",    "Gate / RoPE / AttnRes / z-loss"),
        ("io",      "Embeddings & Tied LM Head"),
    ], y=0.46, x_start=0.55, gap=2.25, fs=7.5)

    # Row 2: Border = Optimizer legend!
    from matplotlib.patches import FancyBboxPatch as _FBP
    opt_leg = [
        (0.55,  "border_muon",  "Solid Blue Border: Muon (2D hidden matrices)"),
        (5.45,  "border_adamw", "Dashed Purple Border: AdamW (Emb/Head, 1D norms, SSMax, AttnRes)"),
        (11.35, "border_none",  "Thin Gray: Param-free op"),
    ]
    for ox, bkey, olbl in opt_leg:
        bec, blw, bls = PALETTE[bkey]
        ax.add_patch(_FBP((ox, 0.065), 0.34, 0.15, boxstyle="round,pad=0.01,rounding_size=0.03",
                          facecolor="#ffffff", edgecolor=bec, linewidth=blw, linestyle=bls, zorder=4))
        ax.text(ox + 0.42, 0.14, olbl, fontsize=7.4, fontweight="normal",
                color=PALETTE["ink"], ha="left", va="center", zorder=4)

    c.save(FDIR / "fig7_arch_diff", dpi=300, strict_overlaps=True)
    print(f"  [fig] Saved {FDIR / 'fig7_arch_diff.png'} & .pdf")


if __name__ == "__main__":
    print("Generating all 7 paper figures...")
    make_fig0_pipeline()
    make_fig1_surprisal()
    make_fig2_premise_ablated()
    make_fig3_correlations()
    make_fig4_length_and_recency()
    make_fig5_scaling_and_redundancy()
    make_fig7_arch_diff()
    print("Done!")
