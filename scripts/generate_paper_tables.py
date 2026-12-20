"""Deterministically generate ALL SMOL-TASKS v2 (uniform N=256, 4,608 items) paper tables,
LaTeX macros (`paper/generated/macros.tex`), SHA-256 provenance graph (`paper/generated/manifest.json`),
and `RUN_INDEX.md` directly from permanent JSON logs and frozen corpus files.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.paper_engine import (
    file_sha256,
    render_lineage_mermaid,
    render_md_table,
    verify_manifest,
    write_macros_tex,
)

RDIR = ROOT / "results/paper_v2_256"
DDIR = RDIR / "diagnostics"
OLD_RDIR = ROOT / "results/paper_final"
OLD_DDIR = OLD_RDIR / "diagnostics"
CORPUS_DIR = ROOT / "corpus/v1_authored/short"
GDIR = ROOT / "paper/generated"
GDIR.mkdir(parents=True, exist_ok=True)

ONLINE_TASKS = {
    "split_elimination", "realistic_retrieval", "negation_retraction",
    "container_state", "reversal_curse", "physical_affordance",
}
EASY_TASKS = {
    "split_elimination", "conditional_modus", "container_state", "negation_retraction",
    "transitive_order", "reversal_curse", "realistic_retrieval",
    "physical_affordance", "number_pattern",
}
CHAL_TASKS = {
    "rule_induction", "set_membership", "spatial_frame", "multihop_bridge",
    "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop",
}
COT_GATED_TASKS = {
    "spatial_frame", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop",
}
ANCHOR_TASKS = {
    "physical_affordance", "number_pattern",
}
BASE_ACTIVE_TASKS = (EASY_TASKS | CHAL_TASKS) - COT_GATED_TASKS
AUTHORED_BASE_TASKS = BASE_ACTIVE_TASKS - ANCHOR_TASKS

TASK_PRETTY = {
    "split_elimination": "Split Elimination",
    "set_membership": "Set Membership",
    "conditional_modus": "Conditional Modus",
    "transitive_order": "Transitive Order",
    "spatial_frame": "Spatial Frame",
    "container_state": "Container State",
    "rule_induction": "Rule Induction",
    "realistic_retrieval": "Realistic Retrieval",
    "negation_retraction": "Negation Retraction",
    "reversal_curse": "Reversal Curse",
    "multihop_bridge": "Multi-Hop Bridge",
    "multihop_3hop": "3-Hop Tracing",
    "multihop_4hop": "4-Hop Tracing",
    "multihop_6hop": "6-Hop Tracing",
    "multihop_8hop": "8-Hop Tracing",
    "physical_affordance": "Physical Affordance",
    "number_pattern": "Number Pattern",
}

TASK_FAMILY_ORDER = [
    ("split_elimination", r"Logic \& Elimination"),
    ("conditional_modus", r"Logic \& Elimination"),
    ("rule_induction", r"Logic \& Elimination"),
    ("container_state", r"State \& Retraction"),
    ("set_membership", r"State \& Retraction"),
    ("negation_retraction", r"State \& Retraction"),
    ("transitive_order", r"Relational \& Multi-Hop"),
    ("spatial_frame", r"Relational \& Multi-Hop"),
    ("reversal_curse", r"Relational \& Multi-Hop"),
    ("multihop_bridge", r"Relational \& Multi-Hop"),
    ("multihop_3hop", r"Relational \& Multi-Hop"),
    ("multihop_4hop", r"Relational \& Multi-Hop"),
    ("multihop_6hop", r"Relational \& Multi-Hop"),
    ("multihop_8hop", r"Relational \& Multi-Hop"),
    ("realistic_retrieval", "Indirect Retrieval"),
    ("physical_affordance", "Baseline Anchor"),
    ("number_pattern", "Baseline Anchor"),
]

MODELS_19 = [
    ("Pythia-70M", "Dense / Pile", "pythia_70m"),
    ("Pythia-160M", "Dense / Pile", "pythia_160m"),
    ("GPT-2-124M", "Dense / WebText", "gpt2_124m"),
    ("OPT-125M", "Dense / Pile+Web", "opt_125m"),
    ("Mamba-130M", "SSM / Pile", "mamba_130m"),
    ("SmolLM2-135M", "Dense / FineWeb", "smollm2_135m"),
    ("Mamba-370M", "SSM / Pile", "mamba_370m"),
    ("LFM2-350M", "Hybrid / 2025", "lfm2_350m"),
    ("SmolLM2-360M", "Dense / FineWeb", "smollm2_360m"),
    ("LFM2-1.2B", "Hybrid / 2025", "lfm2_1.2b"),
    ("OLMo-2-1B", "Dense / Dolma", "olmo2_1b"),
    ("Qwen3-0.6B", "Dense / 2025", "qwen3_0.6b"),
    ("SmolLM2-1.7B", "Dense / FineWeb", "smollm2_1.7b"),
    ("Qwen3-1.7B", "Dense / 2025", "qwen3_1.7b"),
    ("Gemma-3-4B", "Dense / 2025", "gemma3_4b"),
    ("SmolLM3-3B", "Dense / 2025", "smollm3_3b"),
    ("OLMo-3-7B", "Dense / 2026", "olmo3_7b"),
    ("Nanbeige4-3B", "Dense / 2025", "nanbeige4_3b"),
    ("Qwen3-4B", "Dense / 2025", "qwen3_4b"),
]


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def compute_corpus_stats() -> dict[str, object]:
    """Compute exact per-task and per-tier chance floors directly from frozen corpus JSONLs."""
    per_task_chance: dict[str, float] = {}
    total_items = 0
    per_task_n = 0
    for tk, _ in TASK_FAMILY_ORDER:
        items = [json.loads(line) for line in open(CORPUS_DIR / f"{tk}.jsonl") if line.strip()]
        total_items += len(items)
        per_task_n = len(items)
        per_task_chance[tk] = statistics.mean(1.0 / (1 + len(it["distractors"])) for it in items) * 100
    return {
        "per_task_chance": per_task_chance,
        "total_items": total_items,
        "per_task_n": per_task_n,
        "chance_all18": statistics.mean(per_task_chance.values()),
        "chance_online": statistics.mean(per_task_chance[t] for t in ONLINE_TASKS),
        "chance_easy": statistics.mean(per_task_chance[t] for t in EASY_TASKS),
        "chance_chal": statistics.mean(per_task_chance[t] for t in CHAL_TASKS),
        "chance_base13": statistics.mean(per_task_chance[t] for t in BASE_ACTIVE_TASKS),
        "chance_cot5": statistics.mean(per_task_chance[t] for t in COT_GATED_TASKS),
        "chance_authored10": statistics.mean(per_task_chance[t] for t in AUTHORED_BASE_TASKS),
    }


def gen_tab_legacy() -> dict[str, float]:
    """Generate Table 1 (Section 3): Matched N=256 context-ablated leakage (raw PM + temperature-invariant byte-norm Acc) on Qwen3-0.6B."""
    leg_all = json.load(open(DDIR / "legacy_head_to_head_v2_256.json"))
    leg = leg_all["qwen3_0.6b"]
    sn = json.load(open(DDIR / "smol_norm_ablated.json"))["qwen3_0.6b"]

    order = [
        "BoolQ", "PIQA", "ARC-Easy", "OpenBookQA",
        "HellaSwag", "WinoGrande", "ARC-Challenge",
    ]
    ms_tasks = sorted(sn["tasks"].keys())
    smol_ch = sn["mean_chance"] * 100
    smol_apm = sn["mean_raw_pm"] * 100
    smol_dpm = sn["diff_raw"] * 100
    smol_abs_dpm = statistics.mean(abs((sn["tasks"][t]["raw_pm"] - sn["tasks"][t]["chance"]) * 100) for t in ms_tasks)
    smol_max_dpm = max((sn["tasks"][t]["raw_pm"] - sn["tasks"][t]["chance"]) * 100 for t in ms_tasks)

    smol_nrm_pm = sn["mean_norm_pm"] * 100
    smol_dnrm_pm = sn["diff_norm"] * 100
    nrm_sign = "+" if smol_dnrm_pm >= 0 else "$-$"
    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from legacy_head_to_head_v2_256.json and smol_norm_ablated.json",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Under premise-ablated (closing-sentence-only / answer-only) scoring, SMOL-TASKS sits at chance without byte-length normalization (Qwen3-0.6B, $N=256$ per suite except 255 on ARC-Easy and 252 on ARC-Challenge after 4-choice filtering; 15-task unweighted mean for SMOL-TASKS). Because per-byte softmax flattens temperature on multi-word options, we report byte-normalized choice accuracy (Acc$_{\text{norm}}$) for legacy suites, with $\Delta = \text{Score} - \text{Chance}$.}",
        r"\label{tab:legacy}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Benchmark & Chance & Raw PM & $\Delta$ Raw & Acc$_{\text{norm}}$ & $\Delta$ Norm \\",
        r"\midrule",
    ]
    for name in order:
        b = leg[name]["ablated"]
        ch = b["chance"] * 100
        raw_pm = b["raw"]["pm"] * 100
        raw_d = raw_pm - ch
        nrm_acc = b["byte_norm"]["acc"] * 100
        nrm_d = nrm_acc - ch
        rs = "+" if raw_d >= 0 else "$-$"
        ns = "+" if nrm_d >= 0 else "$-$"
        lines.append(
            f"{name} & {ch:.1f}\\% & {raw_pm:.1f}\\% & {rs}{abs(raw_d):.1f}\\% & {nrm_acc:.1f}\\% & {ns}{abs(nrm_d):.1f}\\% \\\\"
        )

    sign = "+" if smol_dpm >= 0 else "$-$"
    lines += [
        r"\midrule",
        f"\\textbf{{SMOL-TASKS}} & \\textbf{{{smol_ch:.1f}\\%}} & \\textbf{{{smol_apm:.1f}\\%}} & \\textbf{{{sign}{abs(smol_dpm):.1f}\\%}} & --- & --- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (GDIR / "tab_legacy.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_legacy.tex'}")
    return {"abl_mean_diff": smol_dpm, "abl_abs_diff": smol_abs_dpm, "abl_max_diff": smol_max_dpm}


def gen_tab_main(corpus_stats: dict[str, object]) -> dict[str, object]:
    rows = []
    all_json = {}
    for name, fam, stem in MODELS_19:
        d = json.load(open(RDIR / f"{stem}.json"))
        all_json[stem] = d
        ov = d["summary"]["overall"]
        by_t = {r["task_name"]: r["prob_mass"] * 100 for r in d["results"]}
        rows.append({
            "stem": stem,
            "name": name,
            "fam": fam,
            "all18": ov["prob_mass"] * 100,
            "base13": statistics.mean(by_t[t] for t in BASE_ACTIVE_TASKS),
            "cot5": statistics.mean(by_t[t] for t in COT_GATED_TASKS),
            "authored10": statistics.mean(by_t[t] for t in AUTHORED_BASE_TASKS),
            "choice": ov["acc_choice"] * 100,
            "greedy": ov["acc_greedy"] * 100,
            "bpb": ov["bpb_gold"],
            "online": statistics.mean(by_t[t] for t in ONLINE_TASKS),
            "easy": statistics.mean(by_t[t] for t in EASY_TASKS),
            "chal": statistics.mean(by_t[t] for t in CHAL_TASKS),
        })
    rows.sort(key=lambda r: r["all18"])

    best = {
        "all18": max(r["all18"] for r in rows),
        "base13": max(r["base13"] for r in rows),
        "choice": max(r["choice"] for r in rows),
        "greedy": max(r["greedy"] for r in rows),
        "bpb": min(r["bpb"] for r in rows),
        "online": max(r["online"] for r in rows),
    }

    def fmt(val: float, key: str, prec: int = 1) -> str:
        s = f"{val:.{prec}f}"
        if key not in best:
            return s
        is_best = abs(val - best[key]) < (0.0005 if prec == 3 else 0.05)
        return f"\\textbf{{{s}}}" if is_best else s

    c_all = float(corpus_stats["chance_all18"])
    c_base = float(corpus_stats["chance_base13"])
    c_cot = float(corpus_stats["chance_cot5"])
    c_on = float(corpus_stats["chance_online"])

    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from results/paper_v2_256/*.json and corpus/v1_authored/short/*.jsonl",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{SMOL-TASKS separates data era, scale, and architecture across 19 public base models (70M--7B) without ceiling saturation ($N=256$, 4,352 items; all scores in \% except BPB; aggregate All-17 PM SE $\approx \pm$\smolAggPmSe{}). We partition All-17 into the 12 Base-Active tasks (Base-12) and the 5 scratchpad-gated headroom tasks (CoT-5, unbolded since all base models sit near chance), alongside the 6-task Online proxy (Online-6) and All-17 Choice, Greedy, and Gold BPB. Nanbeige4-3B shows uncalibrated raw gold BPB despite ranking second on All-17.}",
        r"\label{tab:main}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Model & Family / Data Era & All-17 $\uparrow$ & Base-12 $\uparrow$ & CoT-5 & Online-6 $\uparrow$ & Choice $\uparrow$ & Greedy $\uparrow$ & BPB $\downarrow$ \\",
        r"\midrule",
        f"\\textit{{Chance Floor}} & \\textit{{Exact $1/k$ mean}} & \\textit{{{c_all:.1f}}} & \\textit{{{c_base:.1f}}} & \\textit{{{c_cot:.1f}}} & \\textit{{{c_on:.1f}}} & \\textit{{{c_all:.1f}}} & --- & --- \\\\",
        r"\midrule",
    ]
    mid_inserted = False
    for r in rows:
        if not mid_inserted and r["name"] in ("LFM2-1.2B", "OLMo-2-1B", "Qwen3-0.6B"):
            lines.append(r"\midrule")
            mid_inserted = True
        lines.append(
            f"{r['name']} & {r['fam']} & {fmt(r['all18'], 'all18')} & {fmt(r['base13'], 'base13')} "
            f"& {fmt(r['cot5'], 'cot5')} & {fmt(r['online'], 'online')} "
            f"& {fmt(r['choice'], 'choice')} & {fmt(r['greedy'], 'greedy')} & {fmt(r['bpb'], 'bpb', 3)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (GDIR / "tab_main.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_main.tex'}")

    corr_online = _pearson([r["online"] for r in rows], [r["all18"] for r in rows])
    corr_online_base = _pearson([r["online"] for r in rows], [r["base13"] for r in rows])
    corr_choice = _pearson([r["all18"] for r in rows], [r["choice"] for r in rows])
    corr_greedy = _pearson([r["all18"] for r in rows], [r["greedy"] for r in rows])
    corr_bpb = _pearson([r["all18"] for r in rows], [-r["bpb"] for r in rows])

    pm_ses = [res["prob_mass_se"] * 100 for d in all_json.values() for res in d["results"]]
    ch_ses = [res["acc_choice_se"] * 100 for d in all_json.values() for res in d["results"]]
    agg_ses = [
        math.sqrt(sum((res["prob_mass_se"] * 100) ** 2 for res in d["results"])) / len(d["results"])
        for d in all_json.values()
    ]
    model_ratios = [
        statistics.mean(res["acc_choice_se"] for res in d["results"])
        / statistics.mean(res["prob_mass_se"] for res in d["results"])
        for d in all_json.values()
    ]

    authored_15 = [t for t, _ in TASK_FAMILY_ORDER if t not in ANCHOR_TASKS]
    small_stems = [
        "pythia_70m", "pythia_160m", "gpt2_124m", "opt_125m", "mamba_130m",
        "smollm2_135m", "mamba_370m", "lfm2_350m", "smollm2_360m", "qwen3_0.6b",
    ]
    all_stems = [s for _, _, s in MODELS_19]

    def count_redundant(stems: list[str]) -> int:
        vecs = {
            t: [next(r["prob_mass"] for r in all_json[s]["results"] if r["task_name"] == t) for s in stems]
            for t in authored_15
        }
        cnt = 0
        for i in range(len(authored_15)):
            for j in range(i + 1, len(authored_15)):
                if _pearson(vecs[authored_15[i]], vecs[authored_15[j]]) > 0.95:
                    cnt += 1
        return cnt

    return {
        "rows": rows,
        "corr_online": corr_online,
        "corr_online_base": corr_online_base,
        "corr_choice": corr_choice,
        "corr_greedy": corr_greedy,
        "corr_bpb": corr_bpb,
        "mean_pm_se": statistics.mean(pm_ses),
        "mean_choice_se": statistics.mean(ch_ses),
        "mean_agg_se": statistics.mean(agg_ses),
        "min_agg_se": min(agg_ses),
        "max_agg_se": max(agg_ses),
        "min_ratio": min(model_ratios),
        "max_ratio": max(model_ratios),
        "mean_ratio": statistics.mean(model_ratios),
        "redund_small": count_redundant(small_stems),
        "redund_all": count_redundant(all_stems),
    }


def gen_tab_causal() -> None:
    """Generate Table 2 (Section 3): Causal Anti-Cheating Ablations across 4 model scales (360M -> 4B)."""
    scales = [
        ("SmolLM2-360M", "smollm2_360m"),
        ("Qwen3-0.6B", "qwen3_0.6b"),
        ("Qwen3-1.7B", "qwen3_1.7b"),
        ("Qwen3-4B", "qwen3_4b"),
    ]
    cd = {lbl: json.load(open(DDIR / f"causal_ablations_{stem}.json")) for lbl, stem in scales}

    swap_tasks = [
        ("reversal_curse", "Reversal Curse"),
        ("negation_retraction", "Negation Retraction"),
        ("realistic_retrieval", "Realistic Retrieval"),
        ("split_elimination", "Split Elimination"),
        ("set_membership", "Set Membership"),
        ("container_state", "Container State"),
    ]
    c_orig_360 = [cd["SmolLM2-360M"]["counterfactual_swap"][tk]["orig_correct_n"] for tk, _ in swap_tasks]
    c_orig_4b = [cd["Qwen3-4B"]["counterfactual_swap"][tk]["orig_correct_n"] for tk, _ in swap_tasks]
    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from results/paper_v2_256/diagnostics/causal_ablations_*.json",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        f"\\caption{{Counterfactual swaps and single-hop deletion confirm growing premise dependence with scale while surfacing two residual heuristics ($N=256$ per task; columns evaluate SmolLM2-360M and Qwen3-0.6B, 1.7B, and 4B). Top: Flip Consistency over originally correct items ($|C_{{\\text{{orig}}}}| = {min(c_orig_360)}\\text{{--}}{max(c_orig_360)}$ at 360M, ${min(c_orig_4b)}\\text{{--}}{max(c_orig_4b)}$ at 4B; Prior Stickiness in parentheses at 4B). Bottom: single-hop deletion on \\emph{{Multi-Hop Bridge}} (\\smolChanceBridge{{}} chance).}}",
        r"\label{tab:causal}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Causal Audit ($N=256$) & 360M & 0.6B & 1.7B & 4B \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Counterfactual Candidate Swap: Flip Consistency (\% $\uparrow$)}} \\",
    ]
    for tk, tlbl in swap_tasks:
        vals = [cd[lbl]["counterfactual_swap"][tk]["flip_consistency"] * 100 for lbl, _ in scales]
        st4 = cd["Qwen3-4B"]["counterfactual_swap"][tk]["prior_stickiness"] * 100
        lines.append(
            f"{tlbl} & {vals[0]:.1f}\\% & {vals[1]:.1f}\\% & {vals[2]:.1f}\\% & \\textbf{{{vals[3]:.1f}\\%}} ({st4:.1f}\\%) \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Single-Hop Deletion on Multi-Hop Bridge (PM \%, chance \smolChanceBridge{})}} \\",
    ]
    f_vals = [cd[lbl]["broken_chain"]["multihop_bridge"]["full_pm"] * 100 for lbl, _ in scales]
    b_vals = [cd[lbl]["broken_chain"]["multihop_bridge"]["broken_pm"] * 100 for lbl, _ in scales]
    d_vals = [b - f for f, b in zip(f_vals, b_vals)]

    d_min = min(d_vals)

    def fmt_delta(v: float) -> str:
        s = "+" if v >= 0 else "$-$"
        txt = f"{s}{abs(v):.1f}\\%"
        return f"\\textbf{{{txt}}}" if abs(v - d_min) < 0.05 else txt

    lines.append("Full Chain PM & " + " & ".join(f"{v:.1f}\\%" for v in f_vals) + r" \\")
    lines.append("1-Hop Deleted PM & " + " & ".join(f"{v:.1f}\\%" for v in b_vals) + r" \\")
    lines.append(r"$\Delta$ Broken Chain & " + " & ".join(fmt_delta(v) for v in d_vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GDIR / "tab_causal.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_causal.tex'}")


def gen_tab_tiers(corpus_stats: dict[str, object]) -> None:
    """Generate Appendix B task-to-tier mapping directly from frozen corpus JSONLs."""
    per_task_chance: dict[str, float] = corpus_stats["per_task_chance"]  # type: ignore[assignment]
    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from corpus/v1_authored/short/*.jsonl",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\caption{Task-to-tier and capability-partition mapping across all 17 frozen SMOL-TASKS tasks (uniform $N=256$ items per task, 4,352 total). Base-12 (12 Base-Active tasks) and CoT-5 (5 scratchpad-gated headroom tasks) partition the suite by base-model tractability, while Easy (9 tasks) and Challenge (8 tasks) partition by difficulty; Online-6 (6 tasks) serves as a fast subset of Easy for live pretraining tracking, and excluding \emph{Physical Affordance} yields the 5-task Online-5 Authored slice.}",
        r"\label{tab:tiers}",
        r"\begin{tabular}{llrrl}",
        r"\toprule",
        r"Task & Family & Exact Chance & Partition & Tier Membership \\",
        r"\midrule",
    ]
    for tk, fam in TASK_FAMILY_ORDER:
        chance = per_task_chance[tk]
        part = "CoT-5" if tk in COT_GATED_TASKS else "Base-12"
        tiers = []
        if tk in ONLINE_TASKS:
            tiers.append("Online-6")
        if tk in EASY_TASKS:
            tiers.append("Easy")
        if tk in CHAL_TASKS:
            tiers.append("Challenge")
        lines.append(f"{TASK_PRETTY[tk]} & {fam} & {chance:.1f}\\% & {part} & {', '.join(tiers)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GDIR / "tab_tiers.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_tiers.tex'}")


def gen_tab_audit() -> dict[str, float] | None:
    """Generate Appendix B mechanical + premise-ablated audit table at N=256 (with held-out SmolLM2-360M if available)."""
    aud = json.load(open(OLD_DDIR / "audit_v2_256.json"))
    mech = aud["mechanical"]
    abl = aud["premise_ablated"]
    heldout_path = DDIR / "premise_ablated_heldout_smollm2_360m.json"
    heldout = json.load(open(heldout_path)) if heldout_path.exists() else None
    tasks = sorted(abl.keys())

    if heldout is not None:
        lines = [
            "% Auto-generated by scripts/generate_paper_tables.py from audit_v2_256.json and premise_ablated_heldout_smollm2_360m.json",
            r"\begin{table}[ht]",
            r"\centering",
            r"\scriptsize",
            r"\renewcommand{\arraystretch}{0.92}",
            r"\caption{Automated mechanical and premise-ablated audit across all 15 multi-sentence tasks ($N=256$, 100\% gold/distractor presence; per-task binary SE $\le \pm 3.1\%$). Cnt Viol.\ is the fraction of items where a mention-count-only heuristic selects gold; Pos ($g$/$d$) is mean normalized last-mention character position of gold versus distractors; Close-Only PM is evaluated on both the gate model (Qwen3-0.6B, mean difference \smolQwenAblDiff{}) and a held-out family (SmolLM2-360M, mean difference \smolHeldoutDiff{}).}",
            r"\label{tab:audit}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Task & Cnt Viol. & Pos ($g$/$d$) & 4-gram Div. & Chance & Qwen3-0.6B & SmolLM2-360M \\",
            r"\midrule",
        ]
        for tk in tasks:
            m = mech[tk]
            a = abl[tk]
            h = heldout["tasks"][tk]
            lines.append(
                f"{TASK_PRETTY[tk]} & {m['cnt_acc']*100:.1f}\\% "
                f"& {m['pos_g']:.2f} / {m['pos_d']:.2f} & {m['div4']:.3f} & {a['chance']*100:.1f}\\% "
                f"& {a['close_pm']*100:.1f}\\% & {h['close_pm']*100:.1f}\\% \\\\"
            )
    else:
        lines = [
            "% Auto-generated by scripts/generate_paper_tables.py from results/paper_final/diagnostics/audit_v2_256.json",
            r"\begin{table}[ht]",
            r"\centering",
            r"\small",
            r"\caption{Automated mechanical and premise-ablated audit across all 15 multi-sentence tasks ($N=256$, 100\% gold/distractor presence). Cnt Viol.\ is the fraction of items where a mention-count-only heuristic selects gold; Pos ($g$/$d$) is mean normalized character position of gold versus distractors; Close-Only PM is evaluated on Qwen3-0.6B (mean difference \smolQwenAblDiff{}).}",
            r"\label{tab:audit}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Task & Cnt Viol. & Pos ($g$/$d$) & 4-gram Div. & Chance & Close-Only PM \\",
            r"\midrule",
        ]
        for tk in tasks:
            m = mech[tk]
            a = abl[tk]
            lines.append(
                f"{TASK_PRETTY[tk]} & {m['cnt_acc']*100:.1f}\\% "
                f"& {m['pos_g']:.2f} / {m['pos_d']:.2f} & {m['div4']:.3f} & {a['chance']*100:.1f}\\% & {a['close_pm']*100:.1f}\\% \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GDIR / "tab_audit.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_audit.tex'}")
    return heldout["summary"] if heldout is not None else None


def gen_tab_full_18x18(corpus_stats: dict[str, object]) -> None:
    """Generate Appendix A full 19-model x 17-task per-task tables at uniform N=256."""
    per_task_chance: dict[str, float] = corpus_stats["per_task_chance"]  # type: ignore[assignment]
    base12_order = [
        "split_elimination", "set_membership", "conditional_modus", "transitive_order",
        "container_state", "rule_induction", "realistic_retrieval",
        "negation_retraction", "reversal_curse", "multihop_bridge",
        "physical_affordance", "number_pattern",
    ]
    cot5_order = [
        "spatial_frame", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop",
    ]
    part1 = [
        ("Py-70M", "pythia_70m"), ("Py-160M", "pythia_160m"), ("GPT-2-124M", "gpt2_124m"),
        ("OPT-125M", "opt_125m"), ("Mam-130M", "mamba_130m"), ("Smol2-135M", "smollm2_135m"),
        ("Mam-370M", "mamba_370m"), ("Smol2-360M", "smollm2_360m"), ("LFM2-350M", "lfm2_350m"),
    ]
    part2 = [
        ("LFM2-1.2B", "lfm2_1.2b"), ("OLMo-2-1B", "olmo2_1b"), ("Qwen3-0.6B", "qwen3_0.6b"),
        ("Smol2-1.7B", "smollm2_1.7b"), ("Qwen3-1.7B", "qwen3_1.7b"), ("Gemma-3-4B", "gemma3_4b"),
        ("Smol3-3B", "smollm3_3b"), ("OLMo-3-7B", "olmo3_7b"), ("Nanb4-3B", "nanbeige4_3b"),
        ("Qwen3-4B", "qwen3_4b"),
    ]
    all_data = {k: json.load(open(RDIR / f"{k}.json")) for _, k in part1 + part2}

    def build_table(cols, caption, label):
        lines = [
            "% Auto-generated by scripts/generate_paper_tables.py from results/paper_v2_256/*.json",
            r"\begin{table}[ht]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2.5pt}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\begin{tabular}{lr" + "r" * len(cols) + "}",
            r"\toprule",
            "Task & Ch. & " + " & ".join(lbl for lbl, _ in cols) + r" \\",
            r"\midrule",
        ]
        for group_idx, group in enumerate((base12_order, cot5_order)):
            if group_idx > 0:
                lines.append(r"\midrule")
            for tk in group:
                vals = [next(r["prob_mass"] * 100 for r in all_data[k]["results"] if r["task_name"] == tk) for _, k in cols]
                mx_r = max(round(v, 1) for v in vals)
                if tk in COT_GATED_TASKS:
                    cells = [f"{v:.1f}" for v in vals]
                else:
                    cells = [f"\\textbf{{{v:.1f}}}" if round(v, 1) == mx_r else f"{v:.1f}" for v in vals]
                lines.append(f"{TASK_PRETTY[tk]} & {per_task_chance[tk]:.1f} & " + " & ".join(cells) + r" \\")
        ovals = [all_data[k]["summary"]["overall"]["prob_mass"] * 100 for _, k in cols]
        omx_r = max(round(v, 1) for v in ovals)
        ocells = [f"\\textbf{{{v:.1f}}}" if round(v, 1) == omx_r else f"{v:.1f}" for v in ovals]
        c_all = float(corpus_stats["chance_all18"])
        lines += [
            r"\midrule",
            f"\\textbf{{All-17 Mean}} & {c_all:.1f} & " + " & ".join(ocells) + r" \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
        return "\n".join(lines)

    t1 = build_table(part1, "Per-task normalized gold probability mass (\\%) across the 9 small base models (70M--370M) at uniform $N=256$ (short length; Ch.\\ = exact item-averaged chance; Py = Pythia, Mam = Mamba, Smol2 = SmolLM2). Top block lists Base-12 (bold marks the row maximum); middle block lists the five chance-floor CoT-5 tasks (unbolded).", "tab:full_small")
    t2 = build_table(part2, "Per-task normalized gold probability mass (\\%) across the 10 mid-to-7B base models (0.6B--7B) at uniform $N=256$ (short length; Ch.\\ = exact item-averaged chance; Smol2/3 = SmolLM2/3, Nanb4 = Nanbeige4). Top block lists Base-12 (bold marks the row maximum); middle block lists the five chance-floor CoT-5 tasks (unbolded).", "tab:full_mid")
    (GDIR / "tab_full_18x11.tex").write_text(t1 + "\n\n" + t2 + "\n")
    print(f"Generated {GDIR / 'tab_full_18x11.tex'}")


def gen_tab_ref_paired() -> None:
    """Generate Appendix C paired-item + 3-seed comparison table for controlled WSD pretraining pairs vs OLMES."""
    rp = json.load(open(DDIR / "ref_baselines_v2_paired_se.json"))["paired_comparisons"]
    ol = json.load(open(DDIR / "ref_baselines_olmes_head2head.json"))["paired_comparisons"]
    s3_path = DDIR / "ref65m_3seed_smol_vs_olmes.json"
    horizons = [
        ("65M, 20 TPP (1.3B)", "65m_20tpp"),
        ("150M, 20 TPP (3.0B)", "150m_20tpp"),
        ("150M, 30 TPP (4.5B)", "150m_30tpp"),
        ("150M, 40 TPP (6.0B)", "150m_40tpp"),
    ]
    if s3_path.exists():
        from scipy import stats as _sp_stats
        s3 = json.load(open(s3_path))["summary"]
        def _welch_df_p(r: dict) -> tuple[float, float]:
            v1, v2 = (r["modern_sd"] ** 2) / 3.0, (r["vanilla_sd"] ** 2) / 3.0
            df = (v1 + v2) ** 2 / ((v1 ** 2) / 2.0 + (v2 ** 2) / 2.0)
            p = float(2.0 * _sp_stats.t.sf(abs(r["welch_t"]), df))
            return df, p
        _, p_o5 = _welch_df_p(s3["online5_pm"])
        _, p_oa = _welch_df_p(s3["olmes_norm_acc"])
        _, p_op = _welch_df_p(s3["olmes_raw_pm"])
        p_olmes_min = min(p_oa, p_op)
        s3_cap = (
            f" Every Modern seed beats every Classic seed on Online-6 ($p < 0.05$) and "
            f"Online-5 Authored ($p = {p_o5:.3f}$), with a consistent positive mean on All-17 "
            f"($t = {s3['all18_pm']['welch_t']:.2f}$), whereas both OLMES metrics stay inside seed noise "
            f"($p \\ge {p_olmes_min:.2f}$)."
        )
    else:
        s3_cap = ""
    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from ref_baselines_v2_paired_se.json, ref_baselines_olmes_head2head.json, and ref65m_3seed_smol_vs_olmes.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Controlled WSD comparisons (Modern 2026 Dense [Mod.] minus Classic Pre-LN [Clas.]) across All-17 ($N=4{,}352$; Mod.\ and Clas.\ report All-17 PM), Online-6 [On-6] ($N=1{,}536$; bold marks the highest $z/t$ in each row), Online-5 Authored [On-5 Auth.] ($N=1{,}280$), and six OLMES cloze tasks ($N=1{,}535$). Top block reports single-seed (seed 42) paired-item $\Delta$ and $z$; bottom row reports 3-seed 65M means and two-sided Welch's $t$ (1 of 4 Classic seeds diverged)." + s3_cap + "}",
        r"\label{tab:ref_paired}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Horizon & Mod. & Clas. & All-17 $\Delta$ ($z/t$) & On-6 $z/t$ & On-5 Auth.\ $z/t$ & OLMES Acc$_{\text{norm}}$ $\Delta$ ($z/t$) & OLMES PM $z/t$ \\",
        r"\midrule",
    ]
    def _fmt_zt(val: float) -> str:
        return f"$-${abs(val):.2f}" if val < 0 else f"{val:.2f}"

    for lbl, key in horizons:
        a = rp[key]["all18_pm"]
        o = rp[key]["online6_pm"]
        o5 = rp[key]["online5_authored_pm"]
        oa = ol[key]["olmes_norm_acc"]
        op = ol[key]["olmes_raw_pm"]
        oa_sign = "+" if oa["delta"] >= 0 else ""
        lines.append(
            f"{lbl} & {a['mean_a']*100:.1f}\\% & {a['mean_b']*100:.1f}\\% & "
            f"$+{a['delta']*100:.2f} \\pm {a['paired_se']*100:.2f}$ ({_fmt_zt(a['z'])}) & "
            f"\\textbf{{{_fmt_zt(o['z'])}}} & "
            f"{_fmt_zt(o5['z'])} & "
            f"${oa_sign}{oa['delta']*100:.2f} \\pm {oa['paired_se']*100:.2f}$ ({_fmt_zt(oa['z'])}) & "
            f"{_fmt_zt(op['z'])} \\\\"
        )
    if s3_path.exists():
        s3 = json.load(open(s3_path))["summary"]
        a3 = s3["all18_pm"]
        o6 = s3["online6_pm"]
        o5 = s3["online5_pm"]
        oa3 = s3["olmes_norm_acc"]
        op3 = s3["olmes_raw_pm"]
        lines.append(r"\midrule")
        lines.append(
            f"65M, 20 TPP (3-seed) & {a3['modern_mean']*100:.1f}\\% & {a3['vanilla_mean']*100:.1f}\\% & "
            f"$+{a3['delta_mean']*100:.2f} \\pm {a3['se_welch']*100:.2f}$ ({_fmt_zt(a3['welch_t'])}) & "
            f"\\textbf{{{_fmt_zt(o6['welch_t'])}}} & "
            f"{_fmt_zt(o5['welch_t'])} & "
            f"$+{oa3['delta_mean']*100:.2f} \\pm {oa3['se_welch']*100:.2f}$ ({_fmt_zt(oa3['welch_t'])}) & "
            f"{_fmt_zt(op3['welch_t'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GDIR / "tab_ref_paired.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_ref_paired.tex'}")


def gen_tab_solvability() -> None:
    """Generate Appendix C solvability table for the 5 CoT-gated Challenge tasks."""
    sv = json.load(open(DDIR / "solvability_5tasks_14b_cot.json"))
    ik = json.load(open(DDIR / "inkling2_mini_24k_vllm_hard5.json"))["cot"]
    nb = json.load(open(DDIR / "nanbeige43_3b_vllm_hard5.json"))["cot"]
    tasks = ["spatial_frame", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"]
    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from solvability_5tasks_14b_cot.json, inkling2_mini_24k_vllm_hard5.json, and nanbeige43_3b_vllm_hard5.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Solvability verification on the five scratchpad-gated CoT-5 tasks. Qwen3-14B-Base ($N=256$, zero-format choice accuracy) lifts modestly above chance without scratchpads. With low-temperature chain-of-thought ($N=64$, $T=0.6, p=0.95$, unambiguous final-answer extraction; truncated responses count as incorrect), Inkling-2-Mini (26.4B total, 3.4B active looped mixture-of-experts; 24K token budget) solves all five tasks reliably (\smolInkFinishedAllAcc{} on finished items), while Nanbeige4.3-3B (8K cap) solves up to 4-hop before truncating on 6--8-hop chains.}",
        r"\label{tab:solvability}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Task (Chance) & Qwen3-14B-Base & Inkling-2-Mini (24K) & Med.\ CoT Tokens & Nanbeige4.3-3B (8K) \\",
        r"\midrule",
    ]
    for tk in tasks:
        q14 = sv["qwen3_14b_base"][tk]
        iv = ik[tk]
        nv = nb[tk]
        ch = q14["chance"] * 100
        i_se = math.sqrt(iv["acc"] * (1 - iv["acc"]) / iv["n"]) * 100
        n_se = math.sqrt(nv["acc"] * (1 - nv["acc"]) / nv["n"]) * 100
        row_max = max(round(q14["acc"] * 100, 1), round(iv["acc"] * 100, 1), round(nv["acc"] * 100, 1))
        def _fmt_cell(val: float, se: float) -> str:
            v1 = round(val * 100, 1)
            vs = f"\\textbf{{{v1:.1f}}}" if v1 == row_max else f"{v1:.1f}"
            return f"{vs}$\\pm${se:.1f}\\%"
        lines.append(
            f"{TASK_PRETTY[tk]} ({ch:.0f}\\%) & {_fmt_cell(q14['acc'], q14['acc_se']*100)} "
            f"& {_fmt_cell(iv['acc'], i_se)} & {int(round(iv['median_gen_toks'])):,} "
            f"& {_fmt_cell(nv['acc'], n_se)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GDIR / "tab_solvability.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_solvability.tex'}")


def gen_tab_olmes_traj() -> dict[str, float]:
    """Generate Section 5 public Pythia-410M trajectory table using uniform stratified SE across all columns."""
    d = json.load(open(DDIR / "pythia410m_olmes_vs_smol.json"))
    traj = d["trajectory"]
    on5_doc = json.load(open(DDIR / "pythia410m_online5_authored.json"))
    on_by_rev = {r["revision"]: r for r in on5_doc["trajectory"]}

    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from pythia410m_olmes_vs_smol.json and pythia410m_online5_authored.json",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\caption{Pythia-410M pretraining trajectory at matched item budget ($N=1{,}536$ Online-6 [On-6], $N=1{,}280$ Online-5 Authored [On-5 Auth.], $N=1{,}535$ OLMES; all scores in \% except Gain/SE) with uniform stratified SE. Both Online-6 and Online-5 Authored climb strictly monotonically, while both OLMES metrics dip at step 64k. Per-byte softmax flattens OLMES PM temperature, so raw log-probability PM is the matched continuous baseline.}",
        r"\label{tab:olmes_traj}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Step & On-6 & On-5 Auth. & All-17 & OLMES PM & OLMES Acc$_{\text{norm}}$ \\",
        r"\midrule",
    ]
    olmes_pm_ses = []
    olmes_pms = []
    on_pms = []
    on_ses = []
    on5_pms = []
    on5_ses = []
    for row in traj:
        rev_key = row["revision"]
        rev = rev_key.replace("step", "").replace("000", "k")
        onr = on_by_rev[rev_key]
        pt = onr["per_task"]
        opm_s = onr["online6"]["pm"] * 100
        # Stratified SE matching All-18 and OLMES: (1/M) * sqrt(sum(se_t^2))
        opm_s_se = math.sqrt(sum((pt[t]["pm_se"] * 100) ** 2 for t in ONLINE_TASKS)) / len(ONLINE_TASKS)
        on_pms.append(opm_s)
        on_ses.append(opm_s_se)
        on5_tasks = [t for t in ONLINE_TASKS if t != "physical_affordance"]
        on5_val = onr["online5_authored"]["pm"] * 100
        on5_se_v = math.sqrt(sum((pt[t]["pm_se"] * 100) ** 2 for t in on5_tasks)) / len(on5_tasks)
        on5_pms.append(on5_val)
        on5_ses.append(on5_se_v)

        pm = row["smol_pm"] * 100
        pm_se = row["smol_pm_se"] * 100
        b = row["olmes_by_bench"]
        opm = statistics.mean(v["raw"]["pm"] * 100 for v in b.values())
        opm_se = math.sqrt(sum((v["raw"]["pm_se"] * 100) ** 2 for v in b.values())) / len(b)
        olmes_pms.append(opm)
        olmes_pm_ses.append(opm_se)
        ol = row["olmes_acc_norm"] * 100
        ol_se = row["olmes_acc_se"] * 100
        lines.append(
            f"{rev} & {opm_s:.1f}$\\pm${opm_s_se:.1f} & {on5_val:.1f}$\\pm${on5_se_v:.1f} & {pm:.1f}$\\pm${pm_se:.1f} & {opm:.1f}$\\pm${opm_se:.1f} & {ol:.1f}$\\pm${ol_se:.1f} \\\\"
        )
    mean_smol_se = statistics.mean(r["smol_pm_se"] * 100 for r in traj)
    mean_olmes_se = statistics.mean(r["olmes_acc_se"] * 100 for r in traj)
    mean_on_se = statistics.mean(on_ses)
    mean_on5_se = statistics.mean(on5_ses)
    smol_range = (traj[-1]["smol_pm"] - traj[0]["smol_pm"]) * 100
    on_range = on_pms[-1] - on_pms[0]
    on5_range = on5_pms[-1] - on5_pms[0]
    olmes_pm_range = olmes_pms[-1] - olmes_pms[0]
    olmes_acc_range = (traj[-1]["olmes_acc_norm"] - traj[0]["olmes_acc_norm"]) * 100
    lines += [
        r"\midrule",
        f"Gain/SE & \\textbf{{{on_range/mean_on_se:.1f}}} & {on5_range/mean_on5_se:.1f} & {smol_range/mean_smol_se:.1f} & {olmes_pm_range/statistics.mean(olmes_pm_ses):.1f} & {olmes_acc_range/mean_olmes_se:.1f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (GDIR / "tab_olmes_traj.tex").write_text("\n".join(lines) + "\n")
    print(f"Generated {GDIR / 'tab_olmes_traj.tex'}")
    ol_dip = (traj[4]["olmes_acc_norm"] - traj[3]["olmes_acc_norm"]) * 100
    ol_pm_dip = olmes_pms[4] - olmes_pms[3]
    ch_dip = (traj[5]["smol_choice"] - traj[4]["smol_choice"]) * 100
    return {
        "se_ratio": mean_olmes_se / mean_smol_se,
        "pm_se_ratio": statistics.mean(olmes_pm_ses) / mean_smol_se,
        "olmes_dip": ol_dip,
        "olmes_pm_dip": ol_pm_dip,
        "choice_dip": ch_dip,
        "smol_range": smol_range,
        "online_range": on_range,
        "online_snr": on_range / mean_on_se,
        "online_snr_ratio": (on_range / mean_on_se) / (olmes_pm_range / statistics.mean(olmes_pm_ses)),
        "online5_snr": on5_range / mean_on5_se,
        "olmes_pm_range": olmes_pm_range,
        "smol_snr": smol_range / mean_smol_se,
        "olmes_pm_snr": olmes_pm_range / statistics.mean(olmes_pm_ses),
        "olmes_acc_snr": olmes_acc_range / mean_olmes_se,
    }


def gen_macros_manifest_and_index(
    main_stats: dict[str, object],
    corpus_stats: dict[str, object],
    heldout_sum: dict[str, float] | None,
    traj_stats: dict[str, float],
) -> None:
    """Emit paper/generated/macros.tex, paper/generated/manifest.json, and RUN_INDEX.md."""
    surp = json.load(open(OLD_DDIR / "surprisal_detailed.json"))
    smol_ex = surp["summary"]["smol"]["max_mean"] - surp["summary"]["filler"]["max_mean"]
    ruler_ex = surp["summary"]["ruler_pk"]["max_mean"] - surp["summary"]["filler"]["max_mean"]

    aud = json.load(open(OLD_DDIR / "audit_v2_256.json"))
    abl = aud["premise_ablated"]
    mech = aud["mechanical"]
    sn_q = json.load(open(DDIR / "smol_norm_ablated.json"))["qwen3_0.6b"]
    ms_tasks = sorted(sn_q["tasks"].keys())
    q_ch = sn_q["mean_chance"] * 100
    q_pm = sn_q["mean_raw_pm"] * 100
    q_diff = sn_q["diff_raw"] * 100
    q_diffs = [(sn_q["tasks"][t]["raw_pm"] - sn_q["tasks"][t]["chance"]) * 100 for t in ms_tasks]
    q_mad = statistics.mean(abs(d) for d in q_diffs)

    leg256 = json.load(open(DDIR / "legacy_head_to_head_v2_256.json"))
    lq = leg256["qwen3_0.6b"]
    ls = leg256["smollm2_360m"]
    boolq_norm_acc_q = (lq["BoolQ"]["ablated"]["byte_norm"]["acc"] - lq["BoolQ"]["ablated"]["chance"]) * 100
    boolq_norm_acc_s = (ls["BoolQ"]["ablated"]["byte_norm"]["acc"] - ls["BoolQ"]["ablated"]["chance"]) * 100
    piqa_norm_acc_q = (lq["PIQA"]["ablated"]["byte_norm"]["acc"] - lq["PIQA"]["ablated"]["chance"]) * 100
    piqa_norm_acc_s = (ls["PIQA"]["ablated"]["byte_norm"]["acc"] - ls["PIQA"]["ablated"]["chance"]) * 100
    arcc_norm_acc_q = (lq["ARC-Challenge"]["ablated"]["byte_norm"]["acc"] - lq["ARC-Challenge"]["ablated"]["chance"]) * 100
    blind = json.load(open(DDIR / "blinded_prose_audit_150.json"))

    by_stem = {r["stem"]: r for r in main_stats["rows"]}  # type: ignore[index]
    qg_gap = round(by_stem["gemma3_4b"]["all18"], 1) - round(by_stem["qwen3_1.7b"]["all18"], 1)

    r65_v = json.load(open(OLD_RDIR / "ref65m_vanilla2017_lr6e4_20tpp.json"))
    r65_m = json.load(open(OLD_RDIR / "ref65m_modern2026_wsd_20tpp.json"))
    r150_v = json.load(open(OLD_RDIR / "ref150m_vanilla2017_lr6e4_40tpp.json"))
    r150_m = json.load(open(OLD_RDIR / "ref150m_modern2026_40tpp.json"))
    nll65_diff = r65_m["final_val_nll"] - r65_v["final_val_nll"]

    # Deterministic Pearson r between -val_nll and live online_mean across 150M WSD trajectories (deduplicated, step > 0)
    pts_all: dict[tuple[str, int, float], tuple[float, float]] = {}
    pts_20: dict[tuple[str, int, float], tuple[float, float]] = {}
    for arch in ("vanilla2017_lr6e4", "modern2026"):
        for tpp in (20, 30, 40):
            rj = json.load(open(OLD_RDIR / f"ref150m_{arch}_{tpp}tpp.json"))
            for e in rj["trajectory"]:
                if e["step"] == 0:
                    continue
                k = (arch, int(e["step"]), round(float(e["val_nll"]), 5))
                pts_all[k] = (float(e["val_nll"]), float(e["online_mean"]))
                if tpp == 20:
                    pts_20[k] = (float(e["val_nll"]), float(e["online_mean"]))
    ref_traj_corr_all = _pearson([-v[0] for v in pts_all.values()], [v[1] for v in pts_all.values()])
    ref_traj_corr_20 = _pearson([-v[0] for v in pts_20.values()], [v[1] for v in pts_20.values()])

    per_task_chance: dict[str, float] = corpus_stats["per_task_chance"]  # type: ignore[assignment]
    q_sign = "+" if q_diff >= 0 else "-"

    macros = {
        "smolTotalItems": f"{int(corpus_stats['total_items']):,}",
        "smolItemsPerTask": str(int(corpus_stats["per_task_n"])),
        "smolChanceBase": f"{float(corpus_stats['chance_base13']):.1f}\\%",
        "smolChanceCot": f"{float(corpus_stats['chance_cot5']):.1f}\\%",
        "smolBaseMin": f"{min(r['base13'] for r in main_stats['rows']):.1f}\\%",
        "smolBaseMax": f"{max(r['base13'] for r in main_stats['rows']):.1f}\\%",
        "smolChanceBridge": f"{per_task_chance['multihop_bridge']:.1f}\\%",
        "smolChanceMulti": f"{q_ch:.1f}\\%",
        "smolCorrOnline": f"{main_stats['corr_online']:.3f}",
        "smolCorrOnlineBase": f"{main_stats['corr_online_base']:.3f}",
        "smolCorrChoice": f"{main_stats['corr_choice']:.3f}",
        "smolCorrGreedy": f"{main_stats['corr_greedy']:.3f}",
        "smolCorrBpb": f"{main_stats['corr_bpb']:.3f}",
        "smolMeanPmSe": f"{main_stats['mean_pm_se']:.1f}\\%",
        "smolMeanChoiceSe": f"{main_stats['mean_choice_se']:.1f}\\%",
        "smolAggPmSe": f"{main_stats['mean_agg_se']:.2f}\\%",
        "smolAggPmSeRange": f"{main_stats['min_agg_se']:.2f}\\%--{main_stats['max_agg_se']:.2f}\\%",
        "smolSeReductionRange": f"{main_stats['min_ratio']:.1f}\\text{{--}}{main_stats['max_ratio']:.1f}\\times",
        "smolSeReductionMean": f"{main_stats['mean_ratio']:.1f}\\times",
        "smolRedundSmall": str(main_stats["redund_small"]),
        "smolRedundAll": str(main_stats["redund_all"]),
        "smolRulerPeak": f"{surp['summary']['ruler_pk']['max_mean']:.2f}",
        "smolSmolExcess": f"+{smol_ex:.2f}",
        "smolRulerExcess": f"+{ruler_ex:.2f}",
        "smolExcessRatio": f"{ruler_ex / smol_ex:.1f}\\times",
        "smolRulerAuroc": f"{surp['roc_24']['ruler_pk']['auc']:.2f}",
        "smolSmolAuroc": f"{surp['roc_24']['smol']['auc']:.2f}",
        "smolQwenClosePm": f"{q_pm:.1f}\\%",
        "smolQwenAblDiff": f"\\ensuremath{{{q_sign}{abs(q_diff):.1f}\\%}}",
        "smolQwenAblDiffPts": f"\\ensuremath{{{q_sign}{abs(q_diff):.1f}}}",
        "smolQwenAblMad": f"{q_mad:.1f}\\%",
        "smolQwenAblMin": f"\\ensuremath{{-{abs(min(q_diffs)):.1f}\\%}}",
        "smolQwenAblMax": f"+{max(q_diffs):.1f}\\%",
        "smolNegPosG": f"{mech['negation_retraction']['pos_g']:.2f}",
        "smolNegPosD": f"{mech['negation_retraction']['pos_d']:.2f}",
        "smolLegPiqaNormAccQwen": f"+{piqa_norm_acc_q:.1f}",
        "smolLegPiqaNormAccSmol": f"+{piqa_norm_acc_s:.1f}",
        "smolLegBoolqNormAccQwen": f"+{boolq_norm_acc_q:.1f}",
        "smolLegBoolqNormAccSmol": f"+{boolq_norm_acc_s:.1f}",
        "smolLegArccNormAccQwen": f"+{arcc_norm_acc_q:.1f}",
        "smolBlindAcc": f"{blind['accuracy']*100:.1f}\\%",
        "smolBlindCorrect": str(blind["correct"]),
        "smolBlindTotal": str(blind["n_items"]),
        "smolBlindAmbigRate": f"{blind['ambiguous_rate']*100:.1f}\\%",
        "smolTrajSeRatio": f"\\ensuremath{{{traj_stats['se_ratio']:.1f}\\times}}",
        "smolTrajPmSeRatio": f"\\ensuremath{{{traj_stats['pm_se_ratio']:.1f}\\times}}",
        "smolTrajOnlineSnr": f"{traj_stats['online_snr']:.1f}",
        "smolTrajOnlineRatio": f"\\ensuremath{{{traj_stats['online_snr_ratio']:.1f}\\times}}",
        "smolTrajOlmesAccSnr": f"{traj_stats['olmes_acc_snr']:.1f}",
        "smolTrajOlmesPmSnr": f"{traj_stats['olmes_pm_snr']:.1f}",
        "smolQwenGemmaGap": f"{qg_gap:.1f}",
        "smolNanBpb": f"{by_stem['nanbeige4_3b']['bpb']:.3f}",
        "smolQwenOlmoAllGap": f"+{by_stem['qwen3_4b']['all18'] - by_stem['olmo3_7b']['all18']:.1f}",
        "smolQwenOlmoBaseGap": f"+{by_stem['qwen3_4b']['base13'] - by_stem['olmo3_7b']['base13']:.1f}",
        "smolRefNllGain": f"\\ensuremath{{-{abs(nll65_diff):.3f}}}",
        "smolRefTrajCorrAll": f"{ref_traj_corr_all:.3f}",
        "smolRefTrajCorrTwenty": f"{ref_traj_corr_20:.3f}",
        "smolRefParamSixFiveVan": f"{r65_v['total_params'] / 1e6:.1f}M",
        "smolRefParamSixFiveMod": f"{r65_m['total_params'] / 1e6:.1f}M",
        "smolRefParamOneFiftyVan": f"{r150_v['total_params'] / 1e6:.1f}M",
        "smolRefParamOneFiftyMod": f"{r150_m['total_params'] / 1e6:.1f}M",
    }
    if heldout_sum is not None:
        hd = heldout_sum["mean_diff"] * 100
        hsign = "+" if hd >= 0 else "-"
        macros["smolHeldoutClosePm"] = f"{heldout_sum['mean_close_pm']*100:.1f}\\%"
        macros["smolHeldoutDiff"] = f"\\ensuremath{{{hsign}{abs(hd):.1f}\\%}}"
        macros["smolHeldoutDiffPts"] = f"\\ensuremath{{{hsign}{abs(hd):.1f}}}"
    filler_stats_path = DDIR / "filler_corpus_stats.json"
    if filler_stats_path.exists():
        fs = json.load(open(filler_stats_path))
        macros["smolFillerTokensM"] = f"{fs['est_tokens_m']:.1f}M"
        macros["smolFillerMb"] = f"{fs['total_mb']:.1f}\\,MB"
        macros["smolFillerDocs"] = f"{fs['n_docs']:,}"
    ref_pair_path = DDIR / "ref_baselines_v2_paired_se.json"
    if ref_pair_path.exists():
        rp_doc = json.load(open(ref_pair_path))
        rp = rp_doc["paired_comparisons"]
        p65 = rp["65m_20tpp"]["all18_pm"]
        p150_20 = rp["150m_20tpp"]["all18_pm"]
        p150_40 = rp["150m_40tpp"]["all18_pm"]
        p150_30 = rp["150m_30tpp"]["all18_pm"]
        on6_zs = [rp[k]["online6_pm"]["z"] for k in ("65m_20tpp", "150m_20tpp", "150m_30tpp", "150m_40tpp")]
        max_p = max(rp[k]["all18_pm"]["p_two_sided"] for k in ("65m_20tpp", "150m_20tpp", "150m_30tpp", "150m_40tpp"))
        macros["smolRefVtwoSixFiveGain"] = f"+{p65['delta']*100:.1f}"
        macros["smolRefVtwoOneFiftyMod"] = f"{p150_40['mean_a']*100:.1f}\\%"
        macros["smolRefVtwoOneFiftyVan"] = f"{p150_40['mean_b']*100:.1f}\\%"
        macros["smolRefVtwoPythia"] = f"{by_stem['pythia_160m']['all18']:.1f}\\%"
        if "all18_acc" in rp["150m_20tpp"]:
            macros["smolRefChoiceStart"] = f"{rp['150m_20tpp']['all18_acc']['mean_a']*100:.1f}\\%"
            macros["smolRefChoiceEnd"] = f"{rp['150m_40tpp']['all18_acc']['mean_a']*100:.1f}\\%"
        else:
            r46 = json.load(open(DDIR / "ref_baselines_v2_4608.json"))
            c20 = statistics.mean(v["acc"] for k, v in r46["ref150m_modern2026_20tpp"]["per_task"].items() if k != "analogical_transfer")
            c40 = statistics.mean(v["acc"] for k, v in r46["ref150m_modern2026_40tpp"]["per_task"].items() if k != "analogical_transfer")
            macros["smolRefChoiceStart"] = f"{c20*100:.1f}\\%"
            macros["smolRefChoiceEnd"] = f"{c40*100:.1f}\\%"
        macros["smolRefPairedSixFiveZ"] = f"{p65['z']:.1f}"
        macros["smolRefPairedMaxP"] = f"{max_p:.4f}"
    solv_path = DDIR / "solvability_5tasks_14b_cot.json"
    if solv_path.exists():
        sv = json.load(open(solv_path))["qwen3_14b_base"]
        macros["smolSolvSpatialAcc"] = f"{sv['spatial_frame']['acc']*100:.1f}\\%"
        macros["smolSolvFourHopAcc"] = f"{sv['multihop_4hop']['acc']*100:.1f}\\%"
        macros["smolSolvSixHopAcc"] = f"{sv['multihop_6hop']['acc']*100:.1f}\\%"
        macros["smolSolvEightHopAcc"] = f"{sv['multihop_8hop']['acc']*100:.1f}\\%"
    ink_path = DDIR / "inkling2_mini_24k_vllm_hard5.json"
    if ink_path.exists():
        ik = json.load(open(ink_path))["cot"]
        macros["smolInkThreeHopAcc"] = f"{ik['multihop_3hop']['acc']*100:.1f}\\%"
        macros["smolInkSixHopAcc"] = f"{ik['multihop_6hop']['acc']*100:.1f}\\%"
        tot_stop = sum(v["finished_stop"] for v in ik.values())
        tot_corr_stop = sum(round(v["acc_if_stop"] * v["finished_stop"]) for v in ik.values())
        macros["smolInkFinishedAllAcc"] = f"{(tot_corr_stop / tot_stop)*100:.1f}\\%"
        macros["smolInkSpatialMedToks"] = f"{int(round(ik['spatial_frame']['median_gen_toks'])):,}"
        macros["smolInkSixHopMedToks"] = f"{int(round(ik['multihop_6hop']['median_gen_toks'])):,}"
    nan_path = DDIR / "nanbeige43_3b_vllm_hard5.json"
    if nan_path.exists():
        nb = json.load(open(nan_path))["cot"]
        macros["smolNanSpatialAcc"] = f"{nb['spatial_frame']['acc']*100:.1f}\\%"
        macros["smolNanFourHopAcc"] = f"{nb['multihop_4hop']['acc']*100:.1f}\\%"
    mt_surp_path = DDIR / "surprisal_multitok_audit.json"
    if mt_surp_path.exists():
        mts = json.load(open(mt_surp_path))
        smol_maxs, smol_means, pk_means = [], [], []
        for mdata in mts["models"].values():
            for cell in mdata["cells"].values():
                smol_maxs.append(cell["smol"]["auroc_max"])
                smol_means.append(cell["smol"]["auroc_mean"])
                pk_means.append(cell["ruler_pk"]["auroc_mean"])
        macros["smolMultiTokPeakMin"] = f"{min(smol_maxs):.2f}"
        macros["smolMultiTokPeakMax"] = f"{max(smol_maxs):.2f}"
        macros["smolMultiTokMeanMin"] = f"{min(smol_means):.2f}"
        macros["smolMultiTokMeanMax"] = f"{max(smol_means):.2f}"
        macros["smolMultiTokPkMeanMin"] = f"{min(pk_means):.2f}"
        macros["smolMultiTokPkMeanMax"] = f"{max(pk_means):.2f}"
    on5_path = DDIR / "pythia410m_online5_authored.json"
    if on5_path.exists():
        on5_doc = json.load(open(on5_path))
        on5 = on5_doc["snr_step143k_vs_1k"]["online5_authored"]
        macros["smolTrajOnlineFiveStart"] = f"{on5['start_pm']*100:.1f}\\%"
        macros["smolTrajOnlineFiveEnd"] = f"{on5['end_pm']*100:.1f}\\%"
        macros["smolTrajOnlineFiveSnr"] = f"{traj_stats['online5_snr']:.1f}"
        macros["smolTrajOnlineFivePairedSnr"] = f"{on5['paired_snr']:.1f}"
    reg_surp_path = DDIR / "surprisal_register_matched.json"
    if reg_surp_path.exists():
        rs = json.load(open(reg_surp_path))
        in_maxs, in_means = [], []
        for mdata in rs["models"].values():
            for cell in mdata["cells"].values():
                in_maxs.append(cell["smol_inline"]["auroc_max"])
                in_means.append(cell["smol_inline"]["auroc_mean"])
        macros["smolInlinePeakMin"] = f"{min(in_maxs):.2f}"
        macros["smolInlinePeakMax"] = f"{max(in_maxs):.2f}"
        macros["smolInlineMeanMin"] = f"{min(in_means):.2f}"
        macros["smolInlineMeanMax"] = f"{max(in_means):.2f}"
    em_surp_path = DDIR / "surprisal_entropy_matched_2026.json"
    if em_surp_path.exists():
        ems = json.load(open(em_surp_path))
        em_maxs, em_p95s, em_means = [], [], []
        for mdata in ems["models"].values():
            for cell in mdata["cells"].values():
                em_maxs.append(cell["smol"]["auroc_max"])
                em_p95s.append(cell["smol"]["auroc_p95"])
                em_means.append(cell["smol"]["auroc_mean"])
        macros["smolEmPeakMin"] = f"{min(em_maxs):.2f}"
        macros["smolEmPeakMax"] = f"{max(em_maxs):.2f}"
        macros["smolEmPninetyFiveMin"] = f"{min(em_p95s):.2f}"
        macros["smolEmPninetyFiveMax"] = f"{max(em_p95s):.2f}"
        macros["smolEmMeanMin"] = f"{min(em_means):.2f}"
        macros["smolEmMeanMax"] = f"{max(em_means):.2f}"
        macros["smolEmMeanAvg"] = f"{statistics.mean(em_means):.2f}"
        macros["smolEmInvPeakMax"] = f"{1.0 - min(em_maxs):.2f}"
    long32_path = DDIR / "long_context_16k_32k_matched.json"
    if long32_path.exists():
        l32 = json.load(open(long32_path))["models"]
        macros["smolLongZeroSixRetShort"] = f"{l32['qwen3_0.6b']['by_length']['short']['realistic_retrieval']['pm']*100:.1f}\\%"
        macros["smolLongZeroSixRetThirtyTwo"] = f"{l32['qwen3_0.6b']['by_length']['32k']['realistic_retrieval']['pm']*100:.1f}\\%"
        macros["smolLongOneSevenRetThirtyTwo"] = f"{l32['qwen3_1.7b']['by_length']['32k']['realistic_retrieval']['pm']*100:.1f}\\%"
        macros["smolLongOneSevenNegShort"] = f"{l32['qwen3_1.7b']['by_length']['short']['negation_retraction']['pm']*100:.1f}\\%"
        macros["smolLongOneSevenNegThirtyTwo"] = f"{l32['qwen3_1.7b']['by_length']['32k']['negation_retraction']['pm']*100:.1f}\\%"
    olmo2_path = DDIR / "olmo2_1b_trajectory_vs_olmes.json"
    if olmo2_path.exists():
        o2 = json.load(open(olmo2_path))
        o2s, o2t = o2["summary"], o2["trajectory"]
        macros["smolOlmoOnSixRatio"] = f"{o2s['online6_ratio']:.1f}"
        macros["smolOlmoOnFiveRatio"] = f"{o2s['online5_ratio']:.1f}"
        macros["smolOlmoOlmesAccRatio"] = f"{o2s['olmes_norm_acc_ratio']:.1f}"
        macros["smolOlmoOlmesPmRatio"] = f"{o2s['olmes_raw_pm_ratio']:.1f}"
        macros["smolOlmoOnFiveStart"] = f"{o2t[0]['online5_authored']['pm']*100:.1f}\\%"
        macros["smolOlmoOnFiveEnd"] = f"{o2t[-1]['online5_authored']['pm']*100:.1f}\\%"
        macros["smolOlmoLateOnFiveGain"] = f"+{round(o2t[-1]['online5_authored']['pm']*100, 1) - round(o2t[-2]['online5_authored']['pm']*100, 1):.1f}"
        macros["smolOlmoLateOlmesGain"] = f"+{(o2t[-1]['olmes']['norm_acc'] - o2t[-2]['olmes']['norm_acc'])*100:.1f}"
    ref_olmes_path = DDIR / "ref_baselines_olmes_head2head.json"
    if ref_olmes_path.exists():
        rp_smol = json.load(open(DDIR / "ref_baselines_v2_paired_se.json"))["paired_comparisons"]
        rp_olmes = json.load(open(ref_olmes_path))["paired_comparisons"]
        on6_zs = [rp_smol[k]["online6_pm"]["z"] for k in ("65m_20tpp", "150m_20tpp", "150m_30tpp", "150m_40tpp")]
        on5_zs = [rp_smol[k]["online5_authored_pm"]["z"] for k in ("65m_20tpp", "150m_20tpp", "150m_30tpp", "150m_40tpp")]
        all_zs = [rp_smol[k]["all18_pm"]["z"] for k in ("65m_20tpp", "150m_20tpp", "150m_30tpp", "150m_40tpp")]
        ol_acc_ns = [rp_olmes[k]["olmes_norm_acc"]["z"] for k in ("65m_20tpp", "150m_20tpp", "150m_30tpp")]
        macros["smolRefAllMinZ"] = f"{min(all_zs):.2f}"
        macros["smolRefAllMaxZ"] = f"{max(all_zs):.2f}"
        macros["smolRefOnlineSixMinZ"] = f"{min(on6_zs):.2f}"
        macros["smolRefOnlineSixMaxZ"] = f"{max(on6_zs):.2f}"
        macros["smolRefOnlineFiveMinZ"] = f"{min(on5_zs):.2f}"
        macros["smolRefOnlineFiveMaxZ"] = f"{max(on5_zs):.2f}"
        macros["smolRefOlmesAccMinZ"] = f"{min(ol_acc_ns):.2f}"
        macros["smolRefOlmesAccMidZ"] = f"{max(ol_acc_ns):.2f}"
        macros["smolRefOlmesPmFortyZ"] = f"{rp_olmes['150m_40tpp']['olmes_raw_pm']['z']:.2f}"
    s3_path = DDIR / "ref65m_3seed_smol_vs_olmes.json"
    if s3_path.exists():
        from scipy import stats as _sp_stats
        s3 = json.load(open(s3_path))["summary"]
        r_o5 = s3["online5_pm"]
        v1, v2 = (r_o5["modern_sd"] ** 2) / 3.0, (r_o5["vanilla_sd"] ** 2) / 3.0
        df_o5 = (v1 + v2) ** 2 / ((v1 ** 2) / 2.0 + (v2 ** 2) / 2.0)
        p_o5 = float(2.0 * _sp_stats.t.sf(abs(r_o5["welch_t"]), df_o5))
        macros["smolThreeSeedOnSixDelta"] = f"+{s3['online6_pm']['delta_mean']*100:.2f}"
        macros["smolThreeSeedOnSixT"] = f"{s3['online6_pm']['welch_t']:.2f}"
        macros["smolThreeSeedOnFiveT"] = f"{s3['online5_pm']['welch_t']:.2f}"
        macros["smolThreeSeedOnFiveP"] = f"{p_o5:.3f}"
        macros["smolThreeSeedOlmesAccT"] = f"{s3['olmes_norm_acc']['welch_t']:.2f}"
        macros["smolThreeSeedOlmesPmT"] = f"{s3['olmes_raw_pm']['welch_t']:.2f}"
    write_macros_tex(GDIR / "macros.tex", macros)
    print(f"Generated {GDIR / 'macros.tex'}")

    runs: dict[str, dict[str, str]] = {}
    model_ids: list[str] = []
    for name, fam, stem in MODELS_19:
        rel = f"results/paper_v2_256/{stem}.json"
        rid = f"eval_{stem}"
        model_ids.append(rid)
        runs[rid] = {"path": rel, "sha256": file_sha256(ROOT / rel), "label": name, "family": fam}

    causal_ids: list[str] = []
    for stem in ("smollm2_360m", "qwen3_0.6b", "qwen3_1.7b", "qwen3_4b"):
        rel = f"results/paper_v2_256/diagnostics/causal_ablations_{stem}.json"
        rid = f"causal_{stem}"
        causal_ids.append(rid)
        runs[rid] = {"path": rel, "sha256": file_sha256(ROOT / rel), "label": f"Causal {stem}"}

    corpus_ids: list[str] = []
    for tk, _ in TASK_FAMILY_ORDER:
        rel = f"corpus/v1_authored/short/{tk}.jsonl"
        rid = f"corpus_{tk}"
        corpus_ids.append(rid)
        runs[rid] = {"path": rel, "sha256": file_sha256(ROOT / rel)}

    ref_logs = [
        "ref65m_vanilla2017_lr6e4_20tpp",
        "ref65m_modern2026_wsd_20tpp",
        "ref150m_vanilla2017_lr6e4_20tpp",
        "ref150m_vanilla2017_lr6e4_30tpp",
        "ref150m_vanilla2017_lr6e4_40tpp",
        "ref150m_modern2026_20tpp",
        "ref150m_modern2026_30tpp",
        "ref150m_modern2026_40tpp",
    ]
    ref150_ids: list[str] = []
    for stem in ref_logs:
        rel = f"results/paper_final/{stem}.json"
        if (ROOT / rel).exists():
            rid = f"ref_{stem}"
            runs[rid] = {"path": rel, "sha256": file_sha256(ROOT / rel)}
            if stem.startswith("ref150m_"):
                ref150_ids.append(rid)

    extra_logs = {
        "audit_v2_256": "results/paper_final/diagnostics/audit_v2_256.json",
        "heldout_smollm2_360m": "results/paper_v2_256/diagnostics/premise_ablated_heldout_smollm2_360m.json",
        "legacy_head_to_head_v2_256": "results/paper_v2_256/diagnostics/legacy_head_to_head_v2_256.json",
        "pythia410m_olmes_vs_smol": "results/paper_v2_256/diagnostics/pythia410m_olmes_vs_smol.json",
        "pythia410m_online1536_vs_olmes": "results/paper_v2_256/diagnostics/pythia410m_online1536_vs_olmes.json",
        "smol_norm_ablated": "results/paper_v2_256/diagnostics/smol_norm_ablated.json",
        "ref_baselines_v2_4608": "results/paper_v2_256/diagnostics/ref_baselines_v2_4608.json",
        "solvability_5tasks_14b_cot": "results/paper_v2_256/diagnostics/solvability_5tasks_14b_cot.json",
        "inkling2_mini_24k_vllm_hard5": "results/paper_v2_256/diagnostics/inkling2_mini_24k_vllm_hard5.json",
        "nanbeige43_3b_vllm_hard5": "results/paper_v2_256/diagnostics/nanbeige43_3b_vllm_hard5.json",
        "blinded_prose_audit_150": "results/paper_v2_256/diagnostics/blinded_prose_audit_150.json",
        "filler_corpus_stats": "results/paper_v2_256/diagnostics/filler_corpus_stats.json",
        "surprisal_detailed": "results/paper_final/diagnostics/surprisal_detailed.json",
        "surprisal_multitok_audit": "results/paper_v2_256/diagnostics/surprisal_multitok_audit.json",
        "surprisal_register_matched": "results/paper_v2_256/diagnostics/surprisal_register_matched.json",
        "surprisal_entropy_matched_2026": "results/paper_v2_256/diagnostics/surprisal_entropy_matched_2026.json",
        "long_context_16k_32k_matched": "results/paper_v2_256/diagnostics/long_context_16k_32k_matched.json",
        "olmo2_1b_trajectory_vs_olmes": "results/paper_v2_256/diagnostics/olmo2_1b_trajectory_vs_olmes.json",
        "pythia410m_online5_authored": "results/paper_v2_256/diagnostics/pythia410m_online5_authored.json",
        "ref_baselines_v2_paired_se": "results/paper_v2_256/diagnostics/ref_baselines_v2_paired_se.json",
        "ref_baselines_olmes_head2head": "results/paper_v2_256/diagnostics/ref_baselines_olmes_head2head.json",
        "ref65m_3seed_smol_vs_olmes": "results/paper_v2_256/diagnostics/ref65m_3seed_smol_vs_olmes.json",
        "long_depth128_smollm2_135m": "results/paper_v2_256/diagnostics/long_depth128_smollm2_135m.json",
        "long_depth128_smollm2_360m": "results/paper_v2_256/diagnostics/long_depth128_smollm2_360m.json",
        "long_depth128_lfm2_350m": "results/paper_v2_256/diagnostics/long_depth128_lfm2_350m.json",
        "long_depth128_qwen3_0.6b": "results/paper_v2_256/diagnostics/long_depth128_qwen3_0.6b.json",
    }
    for rid, rel in extra_logs.items():
        if (ROOT / rel).exists():
            runs[rid] = {"path": rel, "sha256": file_sha256(ROOT / rel)}

    long_ids = [k for k in extra_logs if k.startswith("long_depth128_") and k in runs]
    audit_srcs = ["audit_v2_256"] + (["heldout_smollm2_360m"] if "heldout_smollm2_360m" in runs else [])

    manifest = {
        "track": "smol-tasks",
        "runs": runs,
        "tables": {
            "tab_legacy": {
                "artifact": "paper/generated/tab_legacy.tex",
                "sources": ["legacy_head_to_head_v2_256", "audit_v2_256", "smol_norm_ablated"],
            },
            "tab_causal": {
                "artifact": "paper/generated/tab_causal.tex",
                "sources": causal_ids,
            },
            "tab_main": {
                "artifact": "paper/generated/tab_main.tex",
                "sources": model_ids + corpus_ids,
            },
            "tab_olmes_traj": {
                "artifact": "paper/generated/tab_olmes_traj.tex",
                "sources": ["pythia410m_olmes_vs_smol", "pythia410m_online5_authored"],
            },
            "tab_tiers": {
                "artifact": "paper/generated/tab_tiers.tex",
                "sources": corpus_ids,
            },
            "tab_audit": {
                "artifact": "paper/generated/tab_audit.tex",
                "sources": audit_srcs,
            },
            "tab_full_18x11": {
                "artifact": "paper/generated/tab_full_18x11.tex",
                "sources": model_ids,
            },
            "tab_ref_paired": {
                "artifact": "paper/generated/tab_ref_paired.tex",
                "sources": ["ref_baselines_v2_paired_se", "ref_baselines_olmes_head2head", "ref65m_3seed_smol_vs_olmes"],
            },
            "tab_solvability": {
                "artifact": "paper/generated/tab_solvability.tex",
                "sources": ["solvability_5tasks_14b_cot", "inkling2_mini_24k_vllm_hard5", "nanbeige43_3b_vllm_hard5"],
            },
            "tab_olmo2_traj": {
                "artifact": "paper/generated/tab_olmo2_traj.tex",
                "sources": ["olmo2_1b_trajectory_vs_olmes"],
            },
            "tab_long32k": {
                "artifact": "paper/generated/tab_long32k.tex",
                "sources": ["long_context_16k_32k_matched"],
            },
        },
        "macros": {
            "macros_tex": {
                "artifact": "paper/generated/macros.tex",
                "sources": [
                    "audit_v2_256",
                    "smol_norm_ablated",
                    "heldout_smollm2_360m",
                    "legacy_head_to_head_v2_256",
                    "blinded_prose_audit_150",
                    "filler_corpus_stats",
                    "surprisal_detailed",
                    "surprisal_multitok_audit",
                    "surprisal_register_matched",
                    "surprisal_entropy_matched_2026",
                    "long_context_16k_32k_matched",
                    "olmo2_1b_trajectory_vs_olmes",
                    "pythia410m_olmes_vs_smol",
                    "pythia410m_online5_authored",
                    "ref_baselines_v2_paired_se",
                    "ref_baselines_olmes_head2head",
                    "ref65m_3seed_smol_vs_olmes",
                    "solvability_5tasks_14b_cot",
                    "inkling2_mini_24k_vllm_hard5",
                    "nanbeige43_3b_vllm_hard5",
                    "ref_ref65m_vanilla2017_lr6e4_20tpp",
                    "ref_ref65m_modern2026_wsd_20tpp",
                ] + model_ids + corpus_ids + ref150_ids,
            },
        },
        "figures": {
            "fig0_pipeline": {
                "artifact": "paper/figures/fig0_pipeline.pdf",
                "sources": corpus_ids,
            },
            "fig1_surprisal_spike": {
                "artifact": "paper/figures/fig1_surprisal_spike.pdf",
                "sources": ["surprisal_detailed"],
            },
            "fig2_premise_ablated": {
                "artifact": "paper/figures/fig2_premise_ablated.pdf",
                "sources": ["audit_v2_256", "eval_qwen3_0.6b"],
            },
            "fig3_correlations": {
                "artifact": "paper/figures/fig3_correlations.pdf",
                "sources": model_ids,
            },
            "fig4_length_and_recency": {
                "artifact": "paper/figures/fig4_length_and_recency.pdf",
                "sources": long_ids,
            },
            "fig5_scaling_and_redundancy": {
                "artifact": "paper/figures/fig5_scaling_and_redundancy.pdf",
                "sources": model_ids,
            },
            "fig6_ref_trajectory": {
                "artifact": "paper/figures/fig6_ref_trajectory.pdf",
                "sources": model_ids + ref150_ids + ["ref_baselines_v2_paired_se"],
            },
            "fig7_arch_diff": {
                "artifact": "paper/figures/fig7_arch_diff.pdf",
                "sources": ["ref_baselines_v2_4608"],
            },
        },
    }
    manifest_path = GDIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    errs, warns = verify_manifest(manifest_path, ROOT)
    if errs:
        raise RuntimeError(f"Manifest verification failed: {errs}")
    print(f"Generated & verified {manifest_path} ({len(runs)} logs, {len(manifest['tables'])} tables, {len(manifest['figures'])} figures)")

    rows_md = [
        [r["name"], r["fam"], f"{r['all18']:.1f}%", f"{r['choice']:.1f}%", f"{r['greedy']:.1f}%", f"{r['bpb']:.3f}", f"`{runs['eval_' + r['stem']]['sha256']}`"]
        for r in main_stats["rows"]  # type: ignore[index]
    ]
    md = [
        "# SMOL-TASKS Provenance & Run Index",
        "",
        "Auto-generated by `scripts/generate_paper_tables.py` via `shared/paper_engine.py`.",
        "",
        "## 19-Model Evaluation Registry (`N = 256`, 4,352 items)",
        "",
        render_md_table(
            ["Model", "Family / Era", "All-17 PM", "Choice", "Greedy", "BPB", "Log SHA-256"],
            rows_md,
            ["---", "---", "---:", "---:", "---:", "---:", "---"],
        ),
        "",
        "## Artifact Provenance Graph",
        "",
        render_lineage_mermaid(manifest),
        "",
    ]
    (ROOT / "RUN_INDEX.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Generated {ROOT / 'RUN_INDEX.md'}")


def gen_tab_olmo2_and_long32k() -> None:
    o2_path = DDIR / "olmo2_1b_trajectory_vs_olmes.json"
    if o2_path.exists():
        o2 = json.load(open(o2_path))
        lines = [
            "% Auto-generated by scripts/generate_paper_tables.py from olmo2_1b_trajectory_vs_olmes.json",
            "\\begin{table}[ht]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{5pt}",
            "\\caption{Modern 2025 public pretraining trajectory on OLMo-2-1B (Stage 1, 1B--4T tokens; all scores in \\% except Gain/SE). Stratified SEs across tasks/suites match Table~\\ref{tab:olmes_traj}. Online-6 (1,536 items) and Online-5 Authored (1,280 items, excluding \\emph{Physical Affordance}) climb strictly monotonically and resolve late-stage gains from 1.9T to 4T tokens where OLMES stalls inside noise.}",
            "\\label{tab:olmo2_traj}",
            "\\begin{tabular}{@{}lrrrr@{}}",
            "\\toprule",
            "Tokens & Online-6 & Online-5 Auth. & OLMES PM & OLMES Acc$_{\\text{norm}}$ \\\\",
            "\\midrule",
        ]
        for r in o2["trajectory"]:
            on6 = r["online6"]
            on5 = r["online5_authored"]
            ol = r["olmes"]
            tok_lbl = r["tokens_label"]
            if tok_lbl.endswith("B") and tok_lbl[:-1].isdigit() and int(tok_lbl[:-1]) >= 1000:
                tok_lbl = f"{int(tok_lbl[:-1]) / 1000:.1f}T"
            lines.append(
                f"{tok_lbl} & {on6['pm']*100:.1f}$\\pm${on6['pm_se_strat']*100:.1f} & "
                f"{on5['pm']*100:.1f}$\\pm${on5['pm_se_strat']*100:.1f} & "
                f"{ol['raw_pm']*100:.1f}$\\pm${ol['raw_pm_se_strat']*100:.1f} & "
                f"{ol['norm_acc']*100:.1f}$\\pm${ol['norm_acc_se_strat']*100:.1f} \\\\"
            )
        s = o2["summary"]
        ratios = [s["online6_ratio"], s["online5_ratio"], s["olmes_raw_pm_ratio"], s["olmes_norm_acc_ratio"]]
        rmax = max(round(v, 1) for v in ratios)
        def _fr(v: float) -> str:
            return f"\\textbf{{{v:.1f}}}" if round(v, 1) == rmax else f"{v:.1f}"
        lines.extend([
            "\\midrule",
            f"Gain/SE & {_fr(s['online6_ratio'])} & {_fr(s['online5_ratio'])} & {_fr(s['olmes_raw_pm_ratio'])} & {_fr(s['olmes_norm_acc_ratio'])} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        (GDIR / "tab_olmo2_traj.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Generated {GDIR / 'tab_olmo2_traj.tex'}")

    l32_path = DDIR / "long_context_16k_32k_matched.json"
    if l32_path.exists():
        l32 = json.load(open(l32_path))["models"]
        lines = [
            "% Auto-generated by scripts/generate_paper_tables.py from long_context_16k_32k_matched.json",
            "\\begin{table}[ht]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{5pt}",
            "\\caption{Native 16K and 32K long-context retention on \\emph{Realistic Retrieval} (Retr.) and \\emph{Negation Retraction} (Neg.) with entropy-matched 2026 news filler (depth-stratified $N=64$ per cell, non-repeating documents; all scores in \\%, chance 25.0\\%). Normalized probability mass ($\\pm 1$ SE) and discrete choice accuracy evaluate the same stratified slice across all four lengths for paired decay, matching the full $N=256$ Short baselines in Table~\\ref{tab:full_mid}.}",
            "\\label{tab:long32k}",
            "\\begin{tabular}{@{}llrrrr@{}}",
            "\\toprule",
            "Model & Length & Retr.\\ PM & Retr.\\ Acc & Neg.\\ PM & Neg.\\ Acc \\\\",
            "\\midrule",
        ]
        labels = [("qwen3_0.6b", "Qwen3-0.6B"), ("qwen3_1.7b", "Qwen3-1.7B")]
        for idx_m, (stem, mname) in enumerate(labels):
            by_l = l32[stem]["by_length"]
            for lt, llab in [("short", "Short"), ("8k", "8K"), ("16k", "16K"), ("32k", "32K")]:
                rr = by_l[lt]["realistic_retrieval"]
                nr = by_l[lt]["negation_retraction"]
                mcol = mname if lt == "short" else ""
                lines.append(
                    f"{mcol} & {llab} & {rr['pm']*100:.1f}$\\pm${rr['pm_se']*100:.1f} & {rr['acc']*100:.1f} & "
                    f"{nr['pm']*100:.1f}$\\pm${nr['pm_se']*100:.1f} & {nr['acc']*100:.1f} \\\\"
                )
            if idx_m == 0:
                lines.append("\\midrule")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        (GDIR / "tab_long32k.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Generated {GDIR / 'tab_long32k.tex'}")


def gen_tab_surprisal_multitok() -> None:
    """Emit compact 3-tokenizer surprisal table (SmolLM2-360M, Qwen3-0.6B, LFM2-350M) for Appendix B."""
    em_path = DDIR / "surprisal_entropy_matched_2026.json"
    mt_path = DDIR / "surprisal_multitok_audit.json"
    if not (em_path.exists() and mt_path.exists()):
        return
    em = json.load(open(em_path))["models"]
    mt = json.load(open(mt_path))["models"]
    lines = [
        "% Auto-generated by scripts/generate_paper_tables.py from surprisal_multitok_audit.json and surprisal_entropy_matched_2026.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\caption{Cross-tokenizer query-free surprisal detector AUROC (closer to 0.50 = harder to detect without the query; $N=64$ per cell, averaged across \emph{Realistic Retrieval} and \emph{Split Elimination} at 1K and 4K). On unscreened 2026 prose, RULER passkeys spike on multi-digit byte-pair encoding (BPE; SmolLM2-360M) but vanish under digit-splitting BPE (Qwen3, LFM2), while window-mean NLL flags both. Screening entropy-matched September-2026 news filler lowers SMOL-TASKS peak AUROC below 0.50 (plain-English clues have lower peak surprisal than news-wire proper nouns) and compresses window-mean AUROC across all three tokenizer families.}",
        r"\label{tab:surprisal_multitok}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Model (Tokenizer) & Filler & \multicolumn{2}{c}{Peak-NLL AUROC} & \multicolumn{2}{c}{Mean-NLL AUROC} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r" &  & SMOL & RULER & SMOL & RULER \\",
        r"\midrule",
    ]
    specs = [
        ("smollm2_360m", "SmolLM2-360M (49K BPE)"),
        ("qwen3_0.6b", "Qwen3-0.6B (152K digit-BPE)"),
        ("lfm2_350m", "LFM2-350M (65K digit-BPE)"),
    ]
    for idx_m, (mkey, mlabel) in enumerate(specs):
        for fname, src in [("Unscreened archive", mt[mkey]["cells"]), ("Entropy-matched news", em[mkey]["cells"])]:
            sm_pk = statistics.mean(c["smol"]["auroc_max"] for c in src.values())
            ru_pk = statistics.mean(c["ruler_pk"]["auroc_max"] for c in src.values())
            sm_mn = statistics.mean(c["smol"]["auroc_mean"] for c in src.values())
            ru_mn = statistics.mean(c["ruler_pk"]["auroc_mean"] for c in src.values())
            ml = mlabel if fname.startswith("Unscreened") else ""
            lines.append(f"{ml} & {fname} & {sm_pk:.2f} & {ru_pk:.2f} & {sm_mn:.2f} & {ru_mn:.2f} \\\\")
        if idx_m < len(specs) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (GDIR / "tab_surprisal_multitok.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {GDIR / 'tab_surprisal_multitok.tex'}")


if __name__ == "__main__":
    corpus_stats = compute_corpus_stats()
    gen_tab_legacy()
    main_stats = gen_tab_main(corpus_stats)
    gen_tab_causal()
    gen_tab_tiers(corpus_stats)
    heldout_sum = gen_tab_audit()
    gen_tab_full_18x18(corpus_stats)
    gen_tab_ref_paired()
    gen_tab_solvability()
    gen_tab_olmo2_and_long32k()
    gen_tab_surprisal_multitok()
    traj_stats = gen_tab_olmes_traj()
    gen_macros_manifest_and_index(main_stats, corpus_stats, heldout_sum, traj_stats)
