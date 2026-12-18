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

    fig = plt.figure(figsize=(12.8, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.15, 0.90, 0.95], wspace=0.28)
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
        color=RED, fontsize=8.3, fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="-", color=RED, lw=1.1),
    )
    ax_sig.annotate(
        "SMOL-TASKS clue\n(blends into prose envelope)",
        xy=(16, float(sm_m[ox == 16][0])), xytext=(-285, 14.35),
        color=BLUE, fontsize=8.2, fontweight="bold", va="center",
        bbox=dict(facecolor=BG, edgecolor="none", pad=1.0),
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax_sig.text(
        -290, 1.15, "Raw token-level NLL (1K prose)",
        fontsize=7.8, style="italic", color=QUIET, zorder=8,
        bbox=dict(facecolor=BG, edgecolor=NEUTRAL, lw=0.6, alpha=0.95, pad=2.0),
    )
    ax_sig.set_xlim(-300, 300)
    ax_sig.set_ylim(0, 16.8)
    ax_sig.set_xticks([-300, -200, -100, 0, 100, 200, 300])
    ax_sig.set_xticklabels(["-300", "-200", "-100", "0\n(Needle)", "+100", "+200", "+300"], fontsize=8.3)
    ax_sig.set_ylabel("Token NLL / 16-Tok Peak (nats)", fontsize=8.9)
    ax_sig.set_xlabel("Token offset relative to inserted needle (24-item envelope + raw trace)", fontsize=8.4, style="italic")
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

    ax_exc.text(0, max(float(s_ex.max()), deltas[0] + ses[0]) + 0.25, f"+{deltas[0]:.2f} nats\n(filler noise)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=BLUE)
    ax_exc.text(1, max(float(r_ex.max()), deltas[1] + ses[1]) + 0.25, f"+{deltas[1]:.2f} nats\n(8.3x higher)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=RED)
    ax_exc.set_xticks(cx)
    ax_exc.set_xticklabels(["SMOL-TASKS\n(natural clue)", "RULER\n(passkey)"], fontsize=8.3)
    ax_exc.set_ylabel("Excess Peak NLL (nats)", fontsize=8.9)
    ax_exc.set_title("B. Excess Over Filler", loc="left", fontsize=9.8, fontweight="bold", pad=8)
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

    ax_roc.text(0.24, 0.89, f"RULER\nAUROC = {r_auc:.3f}", color=RED, fontsize=8.3, fontweight="bold", ha="left", va="center")
    ax_roc.text(0.47, 0.28, f"SMOL-TASKS\nAUROC = {s_auc:.3f}", color=BLUE, fontsize=8.3, fontweight="bold", ha="left", va="center")
    ax_roc.text(0.75, 0.63, "Random chance", color=QUIET, fontsize=7.6, style="italic", ha="center", va="center", rotation=42,
                bbox=dict(facecolor=BG, edgecolor="none", alpha=0.85, pad=0.8))
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("False Positive Rate", fontsize=8.8, style="italic")
    ax_roc.set_ylabel("True Positive Rate", fontsize=8.9)
    ax_roc.set_title("C. Blind Detector ROC", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax_roc.grid(color=GRID, lw=0.7)

    _save(fig, "fig1_surprisal_spike")


TASK_PRETTY = {
    "analogical_transfer": "Analogical Transfer",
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

    fig, ax = plt.subplots(figsize=(8.6, 4.75))
    for i, t in enumerate(tasks):
        c = aud[t]["chance"] * 100
        cl = aud[t]["close_pm"] * 100
        fl = full_map[t] * 100
        ax.plot([c, c], [i - 0.30, i + 0.30], color="#222222", lw=1.6, ls="--", zorder=2.5)
        ax.plot([cl, fl], [i, i], color=BLUE_FILL if fl >= cl else RED_FILL, lw=2.8, zorder=2)
        dy_cl = -0.14 if abs(fl - cl) < 1.0 else 0.0
        dy_fl = +0.14 if abs(fl - cl) < 1.0 else 0.0
        ax.scatter([cl], [i + dy_cl], color=RED, s=48, zorder=3, label="Closing sentence only (premises removed)" if i == 0 else "")
        ax.scatter([fl], [i + dy_fl], color=BLUE, s=56, zorder=4, label="Full prompt (Qwen3-0.6B)" if i == 0 else "")
        right_x = max(cl, fl, c) + 1.5
        left_x = min(cl, fl, c) - 1.5
        ax.text(right_x, i, f"{fl:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold", color=BLUE,
                bbox=dict(facecolor=BG, edgecolor="none", pad=0.8), zorder=5)
        ax.text(left_x, i, f"{cl:.1f}%", va="center", ha="right", fontsize=8.0, color=RED,
                bbox=dict(facecolor=BG, edgecolor="none", pad=0.8), zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels([TASK_PRETTY.get(t, t) for t in tasks], fontsize=9.0)
    ax.set_xlabel("Normalized Gold Probability Mass (%)", fontsize=9.5, style="italic")
    ax.set_xlim(12, 64)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_title("Premise-Ablated Leak Audit (N=256/task): Closing Sentence Only (red) vs. Full Prompt (blue)", loc="left", fontsize=10.2, fontweight="bold", pad=10)
    ax.text(63, 0.25, "Dashed tick = exact task chance", ha="right", va="bottom", fontsize=8.4, style="italic", color=QUIET)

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
        "LFM2-1.2B": (52.5, 42.6),
        "Qwen3-0.6B": (42.0, 49.0),
        "SmolLM2-1.7B": (58.5, 46.2),
        "Qwen3-1.7B": (50.0, 55.2),
        "Gemma-3-4B": (64.5, 51.2),
        "Nanbeige4-3B": (55.5, 58.2),
        "Qwen3-4B": (59.0, 60.5),
    }
    for (lbl, k, col), xo, ya in zip(models, x_on, y_all):
        sz = 64 if lbl in ("Qwen3-4B", "Pythia-70M", "Qwen3-0.6B") else 46
        ax1.scatter([xo], [ya], color=col, s=sz, zorder=3, edgecolor=BG, lw=0.8)
        if lbl in label_pos:
            tx, ty = label_pos[lbl]
            ax1.annotate(
                lbl, (xo, ya), xytext=(tx, ty), fontsize=8.0,
                fontweight="normal",
                color=col, va="center",
                arrowprops=dict(arrowstyle="-", color=NEUTRAL, lw=0.8),
            )
    ax1.text(0.05, 0.90, f"Pearson r = {r_on:.3f} ({len(models)} models, N=256)", transform=ax1.transAxes, fontsize=9.8, fontweight="bold", color=BLUE)
    ax1.set_xlim(28, 73)
    ax1.set_ylim(31.5, 62.5)
    ax1.set_xlabel("Online 6-Task Proxy Mean (%)", fontsize=9.5, style="italic")
    ax1.set_ylabel("Full 18-Task Suite Mean (%)", fontsize=9.5)
    ax1.set_title("A. Fast Online Proxy vs. Full 18-Task Suite", loc="left", fontsize=10.5, fontweight="bold", pad=10)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.15))
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Prob Mass vs Context Length (Short to 8K) — right-margin labels, N=128 per task
    end_off_a = {
        "Qwen3-0.6B": +0.3,
        "SmolLM2-360M": -0.2,
        "LFM2-350M": 0.0,
        "SmolLM2-135M": 0.0,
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
    ax1.axhline(long_chance, color=QUIET, ls="--", lw=1.1)
    ax1.text(0.05, long_chance + 0.7, f"Chance ({long_chance:.1f}%)", fontsize=8.3, style="italic", color=QUIET)
    ax1.set_xticks(range(len(lengths))); ax1.set_xticklabels(["Short", "1K", "2K", "4K", "8K"], fontsize=9.2)
    ax1.set_xlim(-0.2, 5.55)
    ax1.set_ylim(24.5, 48.0)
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

    ax2.axhline(long_chance, color=QUIET, ls="--", lw=1.1)
    ax2.set_xticks(bx); ax2.set_xticklabels([b[2] for b in bins], fontsize=8.8)
    ax2.set_xlim(-0.2, 4.55)
    ax2.set_xlabel("Normalized gold clue depth in prompt (1K–8K)", fontsize=9.5, style="italic")
    ax2.set_ylabel("Mean Prob Mass (%)", fontsize=9.5)
    ax2.set_title("B. Clue-Depth & Recency Profile (1K–8K)", loc="left", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=GRID, lw=0.8)

    _save(fig, "fig4_length_and_recency")


def make_fig5_scaling_and_redundancy() -> None:
    models = [
        ("Pythia-70M (Pile)", "pythia_70m", NEUTRAL),
        ("Pythia-160M (Pile)", "pythia_160m", NEUTRAL),
        ("GPT-2 124M (WebText)", "gpt2_124m", NEUTRAL),
        ("OPT-125M (Pile+CC)", "opt_125m", NEUTRAL),
        ("Mamba-130M (SSM)", "mamba_130m", NEUTRAL),
        ("SmolLM2-135M (FineWeb)", "smollm2_135m", BLUE_FILL),
        ("Mamba-370M (SSM)", "mamba_370m", "#c9c6be"),
        ("LFM2-350M (Hybrid)", "lfm2_350m", GREEN_FILL),
        ("SmolLM2-360M (FineWeb)", "smollm2_360m", BLUE_FILL),
        ("LFM2-1.2B (Hybrid)", "lfm2_1.2b", GREEN_FILL),
        ("OLMo-2-1B (Dolma)", "olmo2_1b", OCHRE_FILL),
        ("Qwen3-0.6B (2025)", "qwen3_0.6b", BLUE_FILL),
        ("SmolLM2-1.7B (FineWeb)", "smollm2_1.7b", BLUE_FILL),
        ("Qwen3-1.7B (2025)", "qwen3_1.7b", BLUE),
        ("Gemma-3-4B (2025)", "gemma3_4b", OCHRE_FILL),
        ("SmolLM3-3B (2025)", "smollm3_3b", BLUE),
        ("OLMo-3-7B (2026)", "olmo3_7b", OCHRE),
        ("Nanbeige4-3B (2025)", "nanbeige4_3b", OCHRE),
        ("Qwen3-4B (2025)", "qwen3_4b", BLUE),
    ]
    data = {k: json.load(open(R256 / f"{k}.json")) for _, k, _ in models}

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
    ax1.set_yticks(y); ax1.set_yticklabels([m[0] for m in models], fontsize=10.4)
    ax1.set_xlim(25, 67)
    ax1.set_xlabel("All-18 Task Mean Prob Mass (%)", fontsize=11.0, style="italic")
    ax1.set_title(f"A. Scaling Across {len(models)} Public Models (70M–7B)", loc="left", fontsize=12.0, fontweight="bold", pad=12)
    ax1.grid(axis="x", color=GRID, lw=0.8)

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
    ax2.set_title(f"B. 18×18 Task Correlation Matrix ({len(models)} Models)", loc="left", fontsize=12.0, fontweight="bold", pad=12, y=1.01)

    _save(fig, "fig5_scaling_and_redundancy")


def make_fig0_pipeline() -> None:
    """Crisp 4-stage vector schematic of the SMOL-TASKS construction, audit, weaving, and scoring pipeline."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(13.0, 3.65))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    CARD_BG = "#ffffff"
    CARD_Y = 0.56
    CARD_H = 2.88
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
    subtitles = [
        "Deterministic rule + verified answer",
        "Zero-template vignette + 9-point audit",
        "Domain-matched Wiki, arXiv & News",
        "Pure continuation log-probabilities",
    ]

    for x, w, acc, fl, ttl, sub in zip(xs, ws, accents, fills, titles, subtitles):
        ax.add_patch(FancyBboxPatch(
            (x, CARD_Y), w, CARD_H,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=CARD_BG, edgecolor=acc, linewidth=1.25, zorder=2,
        ))
        ax.add_patch(FancyBboxPatch(
            (x, CARD_Y + CARD_H - 0.60), w, 0.60,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fl, edgecolor="none", zorder=2.5,
        ))
        ax.plot([x - 0.02, x + w + 0.02], [CARD_Y + CARD_H - 0.60, CARD_Y + CARD_H - 0.60], color=acc, lw=0.8, alpha=0.55, zorder=3)
        ax.text(x + 0.14, CARD_Y + CARD_H - 0.21, ttl, fontsize=9.8, fontweight="bold", color=INK, va="center", zorder=4)
        ax.text(x + 0.14, CARD_Y + CARD_H - 0.45, sub, fontsize=7.8, style="italic", color=QUIET, va="center", zorder=4)

    for i in range(3):
        x0 = xs[i] + ws[i] + 0.07
        x1 = xs[i + 1] - 0.07
        ym = CARD_Y + CARD_H * 0.50
        ax.add_patch(FancyArrowPatch(
            (x0, ym), (x1, ym),
            arrowstyle="-|>,head_length=6,head_width=3.8",
            color=QUIET, lw=1.4, zorder=5,
        ))

    # ── Stage 1: Concrete Ground-Truth Rule Spec (matches Page-1 worked example) ──
    x1 = xs[0] + 0.14
    ax.text(x1, 2.58, "Task: Split Elimination (3 lots)", fontsize=8.0, fontweight="bold", color=INK, zorder=4)
    rows_s1 = [
        ("Kenya", "held at customs (2×)", RED, "#fbeee9"),
        ("Brazil", "ruined by leak (2×)", RED, "#fbeee9"),
        ("Peru", r"cleared testing (2×) $\to$ Gold", GREEN, "#eaf4ec"),
    ]
    for ri, (ent, desc, col, bgc) in enumerate(rows_s1):
        ry = 2.18 - ri * 0.39
        ax.add_patch(FancyBboxPatch((x1, ry - 0.13), 0.62, 0.26, boxstyle="round,pad=0.02,rounding_size=0.05", facecolor=bgc, edgecolor=col, lw=0.95, zorder=3))
        ax.text(x1 + 0.31, ry, ent, fontsize=7.8, fontweight="bold", color=col, ha="center", va="center", zorder=4)
        ax.text(x1 + 0.72, ry, desc, fontsize=7.6, fontweight="bold" if col == GREEN else "normal", color=col if col == GREEN else INK, va="center", zorder=4)
    ax.text(x1, 0.86, "Independent solver verifies exact\nground truth before prose drafting", fontsize=7.6, style="italic", color=QUIET, va="center", zorder=4)

    # ── Stage 2: Natural Prose Vignette + 9-Point Gate ──
    x2 = xs[1] + 0.14
    ax.add_patch(FancyBboxPatch((x2 - 0.02, 1.88), ws[1] - 0.24, 0.82, boxstyle="round,pad=0.03,rounding_size=0.06", facecolor=BG, edgecolor=NEUTRAL, lw=0.8, zorder=3))
    ax.text(x2 + 0.05, 2.29, "\"Roastery dispatch scheduled Kenya,\nBrazil, and Peru... Kenya held; Brazil\nruined; Peru cleared. Printing the\nholiday bag labels for the lot from ___\"", fontsize=7.3, color=INK, va="center", linespacing=1.26, zorder=4)
    checks = [
        ("• 100% symmetry", "• 2× mention parity"),
        ("• High 4-gram div.", "• Ablated ≈ chance"),
    ]
    for ci, (c_left, c_right) in enumerate(checks):
        cy = 1.50 - ci * 0.31
        ax.text(x2, cy, c_left, fontsize=7.6, fontweight="bold", color=BLUE, va="center", zorder=4)
        ax.text(x2 + 1.32, cy, c_right, fontsize=7.6, fontweight="bold", color=BLUE, va="center", zorder=4)
    ax.text(x2, 0.80, "Automated 9-point audit before corpus freeze", fontsize=7.4, style="italic", color=QUIET, va="center", zorder=4)

    ax.add_patch(FancyArrowPatch(
        (xs[1] + ws[1] * 0.72, CARD_Y - 0.06),
        (xs[1] + ws[1] * 0.22, CARD_Y - 0.06),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=RED, lw=1.15, ls="--", zorder=5,
    ))
    ax.text(xs[1] + ws[1] * 0.47, 0.14, "Any gate fails: reject and rewrite", fontsize=7.6, fontweight="bold", color=RED, ha="center", va="center", zorder=5)

    # ── Stage 3: Domain-Matched 2026 Archive Stream ──
    x3 = xs[2] + 0.14
    ax.text(x3, 2.58, "Domain-matched 2026 prose (0 leaks):", fontsize=7.8, fontweight="bold", color=INK, zorder=4)
    doc_specs = [
        ("Wiki", NEUTRAL, QUIET, 0.46),
        ("News", NEUTRAL, QUIET, 0.48),
        ("Clue", BLUE_FILL, BLUE, 0.48),
        ("arXiv", NEUTRAL, QUIET, 0.50),
        ("News", NEUTRAL, QUIET, 0.48),
    ]
    dx = x3
    for d_lbl, d_bg, d_ec, dw in doc_specs:
        ax.add_patch(FancyBboxPatch((dx, 1.94), dw, 0.44, boxstyle="round,pad=0.01,rounding_size=0.04", facecolor=d_bg, edgecolor=d_ec, lw=1.05 if d_lbl == "Clue" else 0.9, zorder=3))
        ax.text(dx + dw / 2, 2.16, d_lbl, fontsize=7.3, fontweight="bold" if d_lbl == "Clue" else "normal", color=d_ec if d_lbl == "Clue" else INK, ha="center", va="center", zorder=4)
        dx += dw + 0.05
    ax.text(x3, 1.56, "Register-matched & item-disjoint:", fontsize=8.0, fontweight="bold", color=OCHRE, zorder=4)
    ax.text(x3, 1.28, "4 depth regimes (uniform · middle · early · Dir.)", fontsize=7.4, color=INK, zorder=4)
    ax.text(x3, 0.88, "Random prefix (never at token 0)\nBlends into filler · scales 1K to 4M", fontsize=7.6, style="italic", color=QUIET, va="center", zorder=4)

    # ── Stage 4: Zero-Format Continuation Scoring ──
    x4 = xs[3] + 0.14
    ax.text(x4, 2.58, r"Exact $\ell_i = \log P_\theta(c_i \mid x)$:", fontsize=8.1, fontweight="bold", color=INK, zorder=4)
    bar_specs = [
        ("Peru (gold)", 0.72, GREEN),
        ("Kenya", 0.17, NEUTRAL),
        ("Brazil", 0.11, NEUTRAL),
    ]
    for bi, (blbl, bval, bcol) in enumerate(bar_specs):
        by = 2.18 - bi * 0.35
        ax.text(x4, by, blbl, fontsize=7.8, fontweight="bold" if bi == 0 else "normal", color=GREEN if bi == 0 else QUIET, va="center", zorder=4)
        bx0 = x4 + 0.94
        bmax = 1.52
        ax.add_patch(Rectangle((bx0, by - 0.10), bmax, 0.20, facecolor=GRID, edgecolor="none", zorder=2.8))
        ax.add_patch(Rectangle((bx0, by - 0.10), bmax * bval, 0.20, facecolor=bcol, edgecolor="none", zorder=3.2))
        ax.text(bx0 + bmax * bval + 0.06, by, f"{int(bval*100)}%", fontsize=7.6, fontweight="bold" if bi == 0 else "normal", color=GREEN if bi == 0 else QUIET, va="center", zorder=4)

    ax.text(x4, 1.12, "4 complementary metrics:", fontsize=8.1, fontweight="bold", color=GREEN, zorder=4)
    ax.text(x4, 0.84, "Prob Mass · Choice · Greedy · Gold BPB", fontsize=7.8, color=INK, zorder=4)

    _save(fig, "fig0_pipeline")


def make_fig7_arch_diff() -> None:
    """Sebastian Raschka-style bottom-to-top vertical dataflow comparison:
    Classic Pre-LN GPT-2 (left) vs. Modern 2026 Dense (right), with real
    skip connections, internal attention/FFN sub-blocks, and highlighted upgrades.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

    fig, ax = plt.subplots(figsize=(11.6, 8.8))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(-0.18, 8.65)
    ax.axis("off")

    # Raschka-inspired soft, high-contrast academic palette
    C_NEUT_BG = "#f4f4f2"
    C_NEUT_EC = "#6e6e6e"
    C_BLK_BG  = "#fafafa"
    C_BLUE_BG = "#e3eef8"
    C_BLUE_EC = "#245c94"
    C_GRN_BG  = "#e4f2ea"
    C_GRN_EC  = "#1f6e43"
    C_AMB_BG  = "#fcf0df"
    C_AMB_EC  = "#a85d12"
    C_PUR_BG  = "#eee8f7"
    C_PUR_EC  = "#5b3b8c"

    def box(cx, cy, w, h, text, bg=C_NEUT_BG, ec=C_NEUT_EC, tc=INK, fs=8.3, bold=False, lw=1.05, z=4):
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=bg, edgecolor=ec, linewidth=lw, zorder=z,
        ))
        ax.text(cx, cy, text, fontsize=fs, fontweight="bold" if bold else "normal",
                color=tc, ha="center", va="center", linespacing=1.22, zorder=z + 1)

    def arrow(x0, y0, x1, y1, col="#444444", lw=1.15, z=3.5, rad=0.0):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color=col, linewidth=lw, zorder=z,
        ))

    def plus_node(cx, cy, bg="#ffffff", ec="#444444", z=5):
        ax.add_patch(Circle((cx, cy), 0.14, facecolor=bg, edgecolor=ec, linewidth=1.15, zorder=z))
        ax.text(cx, cy - 0.005, "+", fontsize=10.5, fontweight="bold", color=ec, ha="center", va="center", zorder=z + 1)

    # ── Top Titles ──
    L_CX = 2.65
    R_CX = 8.45
    ax.text(L_CX, 8.32, "Classic Pre-LN GPT-2 (2017–2020)", fontsize=11.2, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(L_CX, 8.05, "64.1M (12L) / 152.8M (16L) · AdamW", fontsize=8.5, style="italic", color=QUIET, ha="center", va="center")
    ax.text(R_CX, 8.32, "Modern 2026 Dense Recipe", fontsize=11.2, fontweight="bold", color=C_BLUE_EC, ha="center", va="center")
    ax.text(R_CX, 8.05, "64.3M (12L) / 152.0M (16L) · Muon + AdamW", fontsize=8.5, style="italic", color=C_BLUE_EC, ha="center", va="center")

    # Subtle vertical divider
    ax.plot([5.55, 5.55], [0.25, 8.45], color="#dddddd", lw=1.0, ls="--", zorder=1)

    # ═══════════════════════════════════════════════════════════════
    # LEFT STACK: Classic Pre-LN GPT-2 (Bottom -> Top)
    # ═══════════════════════════════════════════════════════════════
    # Input & Embeddings
    box(L_CX, 0.42, 2.70, 0.38, "Input Tokens (GPT-2 BPE)", bg="#ffffff", ec=C_NEUT_EC, fs=8.2)
    arrow(L_CX, 0.63, L_CX, 0.88)
    box(L_CX, 1.12, 3.20, 0.44, "Token Embedding\n+ Learned Positional Embedding", bg=C_NEUT_BG, ec=C_NEUT_EC, fs=8.0)
    arrow(L_CX, 1.36, L_CX, 1.82)

    # Transformer Block Container (x L)
    ax.add_patch(FancyBboxPatch(
        (0.55, 1.85), 4.20, 4.46,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=C_BLK_BG, edgecolor="#888888", linewidth=1.1, linestyle="--", zorder=1.5,
    ))
    ax.text(4.58, 6.16, r"$\times\, L$ Blocks", fontsize=8.6, fontweight="bold", color=QUIET, ha="right", va="center", zorder=3)

    # Attention Sub-block
    box(L_CX, 2.25, 2.75, 0.38, "Pre-LayerNorm", bg=C_NEUT_BG, ec=C_NEUT_EC, fs=8.2)
    arrow(L_CX, 2.46, L_CX, 2.76)
    box(L_CX, 3.16, 3.05, 0.76, "Causal Multi-Head Attention\n(Full Q/K/V, 8H or 12H)", bg=C_NEUT_BG, ec=C_NEUT_EC, fs=8.1)
    arrow(L_CX, 3.56, L_CX, 3.84)
    plus_node(L_CX, 4.00)
    # Left residual bypass for Attention
    ax.plot([L_CX, 0.88, 0.88], [1.72, 1.72, 4.00], color="#666666", lw=1.1, zorder=3)
    arrow(0.88, 4.00, L_CX - 0.16, 4.00, col="#666666", lw=1.1)

    # FFN Sub-block
    arrow(L_CX, 4.16, L_CX, 4.44)
    box(L_CX, 4.66, 2.75, 0.38, "Pre-LayerNorm", bg=C_NEUT_BG, ec=C_NEUT_EC, fs=8.2)
    arrow(L_CX, 4.87, L_CX, 5.10)
    box(L_CX, 5.36, 3.05, 0.48, "Feed-Forward Network\n(4d Linear + GELU)", bg=C_NEUT_BG, ec=C_NEUT_EC, fs=8.1)
    arrow(L_CX, 5.62, L_CX, 5.84)
    plus_node(L_CX, 5.99)
    # Left residual bypass for FFN
    ax.plot([L_CX, 0.88, 0.88], [4.28, 4.28, 5.99], color="#666666", lw=1.1, zorder=3)
    arrow(0.88, 5.99, L_CX - 0.16, 5.99, col="#666666", lw=1.1)

    # Output Head & Optimizer
    arrow(L_CX, 6.15, L_CX, 6.46)
    box(L_CX, 6.66, 2.75, 0.36, "Final LayerNorm + LM Head", bg=C_NEUT_BG, ec=C_NEUT_EC, fs=8.1)
    arrow(L_CX, 6.86, L_CX, 7.12)
    box(L_CX, 7.42, 3.45, 0.56, "Standard Cross-Entropy Loss\nAdamW (lr = 6e-4, WD 0.01)",  # literal-ok: fixed AdamW weight decay hyperparameter
        bg="#ffffff", ec=C_NEUT_EC, fs=8.0)

    # ═══════════════════════════════════════════════════════════════
    # RIGHT STACK: Modern 2026 Dense Recipe (Bottom -> Top)
    # ═══════════════════════════════════════════════════════════════
    # Input & Embeddings
    box(R_CX, 0.42, 2.70, 0.38, "Input Tokens (GPT-2 BPE)", bg="#ffffff", ec=C_NEUT_EC, fs=8.2)
    arrow(R_CX, 0.63, R_CX, 0.88)
    box(R_CX, 1.12, 3.20, 0.44, "Token Embedding Only\n(No Learned Pos Emb)", bg=C_BLUE_BG, ec=C_BLUE_EC, tc=C_BLUE_EC, fs=8.0, bold=True)
    arrow(R_CX, 1.36, R_CX, 1.82)

    # Transformer Block Container (x L)
    ax.add_patch(FancyBboxPatch(
        (6.05, 1.85), 4.75, 4.46,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#f7fafd", edgecolor=C_BLUE_EC, linewidth=1.2, linestyle="--", zorder=1.5,
    ))
    ax.text(6.22, 6.16, r"$\times\, L$ Blocks", fontsize=8.6, fontweight="bold", color=C_BLUE_EC, ha="left", va="center", zorder=3)

    # Attention Sub-block (Modernized)
    box(R_CX, 2.20, 2.85, 0.36, "Pre-RMSNorm", bg=C_GRN_BG, ec=C_GRN_EC, tc=C_GRN_EC, fs=8.2, bold=True)
    arrow(R_CX, 2.40, R_CX, 2.58)
    # Rich internal Attention box
    ax.add_patch(FancyBboxPatch(
        (R_CX - 1.78, 2.60), 3.56, 1.14,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=C_BLUE_BG, edgecolor=C_BLUE_EC, linewidth=1.2, zorder=3.5,
    ))
    ax.text(R_CX, 3.58, "Hybrid Grouped-Query Attention (4:1 GQA)", fontsize=8.1, fontweight="bold", color=C_BLUE_EC, ha="center", va="center", zorder=4.5)
    # Three crisp mini-pills inside Attention showing exact modern pipeline
    box(R_CX - 1.12, 3.12, 1.12, 0.34, "QK-Norm", bg="#ffffff", ec=C_BLUE_EC, tc=C_BLUE_EC, fs=7.5, bold=True, lw=0.9, z=4.5)
    box(R_CX + 0.56, 3.12, 2.02, 0.34, "3:1 Local Partial-RoPE\n/ Global NoPE + SSMax", bg="#ffffff", ec=C_BLUE_EC, tc=C_BLUE_EC, fs=7.0, bold=True, lw=0.9, z=4.5)
    box(R_CX, 2.76, 2.40, 0.24, "Headwise Sigmoid Output Gate", bg="#ffffff", ec=C_BLUE_EC, tc=C_BLUE_EC, fs=7.2, bold=True, lw=0.9, z=4.5)

    arrow(R_CX, 3.76, R_CX, 3.92)
    plus_node(R_CX, 4.06, bg=C_AMB_BG, ec=C_AMB_EC)

    # FFN Sub-block (Modernized)
    arrow(R_CX, 4.22, R_CX, 4.44)
    box(R_CX, 4.64, 2.85, 0.36, "Pre-RMSNorm", bg=C_GRN_BG, ec=C_GRN_EC, tc=C_GRN_EC, fs=8.2, bold=True)
    arrow(R_CX, 4.84, R_CX, 5.06)
    box(R_CX, 5.32, 3.10, 0.48, "SwiGLU Feed-Forward\n(Gated SiLU · Matched Params)", bg=C_GRN_BG, ec=C_GRN_EC, tc=C_GRN_EC, fs=8.0, bold=True)
    arrow(R_CX, 5.58, R_CX, 5.84)
    plus_node(R_CX, 5.99, bg=C_AMB_BG, ec=C_AMB_EC)

    # Right-side 4-Block Attention Residuals Highway!
    hx = 10.50
    ax.plot([R_CX, hx, hx], [1.72, 1.72, 5.99], color=C_AMB_EC, lw=1.5, zorder=3)
    arrow(hx, 4.06, R_CX + 0.16, 4.06, col=C_AMB_EC, lw=1.35)
    arrow(hx, 5.99, R_CX + 0.16, 5.99, col=C_AMB_EC, lw=1.35)
    ax.add_patch(FancyBboxPatch(
        (10.86, 3.05), 0.62, 2.05,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=C_AMB_BG, edgecolor=C_AMB_EC, linewidth=1.1, zorder=4,
    ))
    ax.text(11.17, 4.07, "4-Block\nAttn\nResiduals", fontsize=7.6, fontweight="bold", color=C_AMB_EC, ha="center", va="center", rotation=90, zorder=5)
    ax.plot([hx, 10.86], [4.07, 4.07], color=C_AMB_EC, lw=1.0, ls=":", zorder=3.5)

    # Output Head & Optimizer (Modernized)
    arrow(R_CX, 6.15, R_CX, 6.46)
    box(R_CX, 6.66, 2.85, 0.36, "Final RMSNorm + LM Head", bg=C_GRN_BG, ec=C_GRN_EC, tc=C_GRN_EC, fs=8.1, bold=True)
    arrow(R_CX, 6.86, R_CX, 7.12)
    box(R_CX, 7.42, 3.70, 0.56, "Cross-Entropy + 1e-4 z-loss\nMuon (2D weights) + AdamW (1D / Emb)", bg=C_PUR_BG, ec=C_PUR_EC, tc=C_PUR_EC, fs=8.0, bold=True)

    # Compact color legend strip at very bottom
    leg_items = [
        (C_NEUT_BG, C_NEUT_EC, "Shared / Classic"),
        (C_BLUE_BG, C_BLUE_EC, "Attention & Position"),
        (C_GRN_BG, C_GRN_EC, "Norm & FFN"),
        (C_AMB_BG, C_AMB_EC, "Depth Residuals"),
        (C_PUR_BG, C_PUR_EC, "Optimizer & Loss"),
    ]
    lx = 1.05
    for bgc, ecc, lbl in leg_items:
        ax.add_patch(FancyBboxPatch((lx, -0.08), 0.24, 0.14, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor=bgc, edgecolor=ecc, lw=0.9, zorder=4))
        ax.text(lx + 0.30, -0.01, lbl, fontsize=7.6, color=INK, ha="left", va="center", zorder=4)
        lx += 1.98

    _save(fig, "fig7_arch_diff")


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
