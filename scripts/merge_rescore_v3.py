"""Merge pulled v3 re-score results from 66995080 and 66997716 into results/paper_v2_256/ and recompute All-17 + 3-seed Welch stats."""
from __future__ import annotations

import json
import math
import shutil
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/paper_v2_256"
DDIR = RDIR / "diagnostics"
OLD_DDIR = ROOT / "results/paper_final/diagnostics"

PULL_MAIN = ROOT / "results/vast/smol-tasks-rescore_cleaned_v3-12201834-p59502"

ALL_17 = [
    "split_elimination",
    "conditional_modus",
    "rule_induction",
    "container_state",
    "set_membership",
    "negation_retraction",
    "transitive_order",
    "spatial_frame",
    "reversal_curse",
    "multihop_bridge",
    "multihop_3hop",
    "multihop_4hop",
    "multihop_6hop",
    "multihop_8hop",
    "realistic_retrieval",
    "physical_affordance",
    "number_pattern",
]

COT_5 = {"spatial_frame", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"}
BASE_12 = [t for t in ALL_17 if t not in COT_5]


def find_all_pulls() -> list[Path]:
    cands = sorted(ROOT.glob("results/vast/smol-tasks-rescore_cleaned_v3*"))
    assert cands, "No rescore_cleaned_v3 pull directories found!"
    return cands


def main() -> None:
    pulls = find_all_pulls()
    print(f"Merging from {len(pulls)} pull dirs: {[p.name for p in pulls]}")

    # 1. Copy direct diagnostic replacements
    shutil.copy2(PULL_MAIN / "audit_v2_256.json", OLD_DDIR / "audit_v2_256.json")
    for fn in [
        "smol_norm_ablated.json",
        "premise_ablated_heldout_smollm2_360m.json",
        "causal_ablations_smollm2_360m.json",
        "causal_ablations_qwen3_0.6b.json",
        "causal_ablations_qwen3_1.7b.json",
        "causal_ablations_qwen3_4b.json",
        "ref_baselines_v2_paired_se.json",
    ]:
        shutil.copy2(PULL_MAIN / fn, DDIR / fn)
    print("  [1/6] Updated premise, causal, and single-seed WSD diagnostics.")

    # 2. Merge all 19 public models (update 8 edited tasks, drop analogical_transfer, recompute All-17 overall)
    edited_files = {}
    for d in pulls:
        md = d / "models_edited8"
        if md.exists():
            for p in md.glob("*.json"):
                edited_files[p.stem] = p
    assert len(edited_files) == 19, f"Expected 19 model files, got {len(edited_files)}: {sorted(edited_files)}"
    for tag, ep in sorted(edited_files.items()):
        target = RDIR / f"{tag}.json"
        existing = json.load(open(target))
        upd = json.load(open(ep))
        by_name = {r["task_name"]: r for r in existing["results"] if r["task_name"] in ALL_17}
        for r in upd["results"]:
            by_name[r["task_name"]] = r
        merged = [by_name[tk] for tk in ALL_17]
        existing["results"] = merged
        existing["summary"]["overall"] = {
            "prob_mass": float(np.mean([r["prob_mass"] for r in merged])),
            "acc_choice": float(np.mean([r["acc_choice"] for r in merged])),
            "acc_greedy": float(np.mean([r["acc_greedy"] for r in merged])),
            "bpb_gold": float(np.mean([r["bpb_gold"] for r in merged])),
            "n_tasks": len(merged),
            "total_items": sum(r["n_items"] for r in merged),
        }
        target.write_text(json.dumps(existing, indent=2) + "\n")
    print("  [2/6] Merged 19 public model JSONs (All-17).")

    # 3. Merge long-context Fig. 4 container_state results
    for tag in ("smollm2_135m", "smollm2_360m", "lfm2_350m", "qwen3_0.6b"):
        target = DDIR / f"long_depth128_{tag}.json"
        existing = json.load(open(target))
        new_cs = json.load(open(PULL_MAIN / f"long_cs_only_{tag}.json"))["results"]
        kept = [r for r in existing["results"] if r["task_name"] != "container_state"]
        existing["results"] = kept + new_cs
        target.write_text(json.dumps(existing, indent=2) + "\n")
    print("  [3/6] Merged Fig. 4 long_depth128 container_state across 4 sub-1B models.")

    # 4. Merge Pythia-410M trajectories
    py_v3 = {e["revision"]: e for e in json.load(open(PULL_MAIN / "pythia410m_traj_v3.json"))}
    py_olmes = json.load(open(DDIR / "pythia410m_olmes_vs_smol.json"))
    for e in py_olmes["trajectory"]:
        rev = e["revision"]
        if rev in py_v3:
            e["smol_pm"] = round(py_v3[rev]["all17_pm"], 4)
            e["smol_choice"] = round(py_v3[rev]["all17_acc"], 4)
    (DDIR / "pythia410m_olmes_vs_smol.json").write_text(json.dumps(py_olmes, indent=2) + "\n")

    py_on5 = json.load(open(DDIR / "pythia410m_online5_authored.json"))
    for e in py_on5["trajectory"]:
        rev = e["revision"]
        if rev in py_v3:
            e["online6"]["pm"] = py_v3[rev]["online6_pm"]
            e["online6"]["acc"] = py_v3[rev]["online6_acc"]
            e["online5_authored"]["pm"] = py_v3[rev]["online5_pm"]
            e["online5_authored"]["acc"] = py_v3[rev]["online5_acc"]
    (DDIR / "pythia410m_online5_authored.json").write_text(json.dumps(py_on5, indent=2) + "\n")
    print("  [4/6] Merged Pythia-410M trajectories.")

    # 5. Merge OLMo-2-1B trajectory
    ol_paths = [d / "olmo2_1b_traj_v3.json" for d in pulls if (d / "olmo2_1b_traj_v3.json").exists()]
    assert ol_paths, "olmo2_1b_traj_v3.json not found in any pull dir!"
    ol_v3 = {e["revision"]: e for e in json.load(open(ol_paths[-1]))}
    ol_doc = json.load(open(DDIR / "olmo2_1b_trajectory_vs_olmes.json"))
    for e in ol_doc["trajectory"]:
        rev = e["revision"]
        if rev in ol_v3:
            e["online6"]["pm"] = ol_v3[rev]["online6_pm"]
            e["online6"]["acc"] = ol_v3[rev]["online6_acc"]
            e["online5_authored"]["pm"] = ol_v3[rev]["online5_pm"]
            e["online5_authored"]["acc"] = ol_v3[rev]["online5_acc"]
    tr = ol_doc["trajectory"]
    ol_doc["summary"]["online6_ratio"] = round((tr[-1]["online6"]["pm"] - tr[0]["online6"]["pm"]) / max(1e-6, statistics.mean(e["online6"]["pm_se_strat"] for e in tr)), 2)
    ol_doc["summary"]["online5_ratio"] = round((tr[-1]["online5_authored"]["pm"] - tr[0]["online5_authored"]["pm"]) / max(1e-6, statistics.mean(e["online5_authored"]["pm_se_strat"] for e in tr)), 2)
    (DDIR / "olmo2_1b_trajectory_vs_olmes.json").write_text(json.dumps(ol_doc, indent=2) + "\n")
    print("  [5/6] Merged OLMo-2-1B trajectory.")

    # 6. Update seed 42 + recompute 3-seed 65M Welch t/p in ref65m_3seed_smol_vs_olmes.json
    rp_s = json.load(open(DDIR / "ref_baselines_v2_paired_se.json"))["summaries"]
    s3_path = DDIR / "ref65m_3seed_smol_vs_olmes.json"
    s3 = json.load(open(s3_path))
    for arch, rk in [("vanilla2017", "ref65m_vanilla2017_20tpp"), ("modern2026", "ref65m_modern2026_20tpp")]:
        r = s3["runs"][f"{arch}_s42"]
        r["all17_pm"] = rp_s[rk]["all17_pm"]
        r["all18_pm"] = rp_s[rk]["all17_pm"]
        r["online6_pm"] = rp_s[rk]["online6_pm"]
        r["online5_pm"] = rp_s[rk]["online5_authored_pm"]

    van_seeds, mod_seeds = [42, 43, 137], [42, 137, 2026]
    for m in ["final_val_nll", "all18_pm", "online6_pm", "online5_pm", "olmes_raw_pm", "olmes_norm_acc"]:
        v_vals = [s3["runs"][f"vanilla2017_s{s}"][m] for s in van_seeds]
        m_vals = [s3["runs"][f"modern2026_s{s}"][m] for s in mod_seeds]
        vm, vs = statistics.mean(v_vals), statistics.stdev(v_vals)
        mm, ms = statistics.mean(m_vals), statistics.stdev(m_vals)
        dm = mm - vm
        se = math.sqrt((ms ** 2) / len(m_vals) + (vs ** 2) / len(v_vals))
        wt = dm / se if se > 0 else 0.0
        s3["summary"][m] = {
            "vanilla_mean": vm, "vanilla_sd": vs,
            "modern_mean": mm, "modern_sd": ms,
            "delta_mean": dm, "se_welch": se, "welch_t": wt,
            "seed_values_vanilla": dict(zip(van_seeds, v_vals)),
            "seed_values_modern": dict(zip(mod_seeds, m_vals)),
        }
    s3_path.write_text(json.dumps(s3, indent=2) + "\n")
    print("  [6/6] Recomputed 3-seed 65M Welch stats:")
    for m in ["all18_pm", "online6_pm", "online5_pm"]:
        a = s3["summary"][m]
        print(f"    {m:12s}: Van={a['vanilla_mean']*100:.2f}±{a['vanilla_sd']*100:.2f}% Mod={a['modern_mean']*100:.2f}±{a['modern_sd']*100:.2f}% Δ={a['delta_mean']*100:+.2f}±{a['se_welch']*100:.2f}% (t={a['welch_t']:.2f})")


if __name__ == "__main__":
    main()
