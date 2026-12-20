"""Evaluate all 3 seeds (42, 137, 2026) of 65M 20-TPP Classic Pre-LN vs Modern 2026 Dense on SMOL-TASKS (4,608) & OLMES (1,536)."""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_ref_baseline import ModelCfg, RefLM
from run_spotlight_plus1 import ALL_18, ONLINE_6, ONLINE_5_AUTHORED, load_frozen_items
from run_icml_accept_sweep import _load_legacy_suites

COT_5 = {"spatial_frame", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"}
BASE_13 = [t for t in ALL_18 if t not in COT_5]
OLMES_6 = ["PIQA", "HellaSwag", "ARC-Easy", "WinoGrande", "BoolQ", "OpenBookQA"]


def _batched_logprobs(
    model: RefLM, enc, prompts_and_cands: List[Tuple[str, List[str]]], device: torch.device, bs: int = 32, prepend_space: bool = False
) -> List[List[float]]:
    max_len = model.cfg.seq_len
    flat = []
    for i_idx, (p_str, cands) in enumerate(prompts_and_cands):
        p_ids = enc.encode(p_str, allowed_special="all")[-(max_len - 64):]
        if not p_ids:
            p_ids = [enc.eot_token]
        for c_idx, c_str in enumerate(cands):
            txt = (" " + c_str.lstrip()) if prepend_space else c_str
            c_ids = enc.encode(txt, allowed_special="all")
            if not c_ids:
                c_ids = enc.encode(c_str, allowed_special="all") or [enc.eot_token]
            c_ids = c_ids[:64]
            seq = (p_ids + c_ids)[:-1]
            flat.append((i_idx, c_idx, seq, len(p_ids), c_ids))

    order = sorted(range(len(flat)), key=lambda k: len(flat[k][2]))
    out_map: Dict[Tuple[int, int], float] = {}
    use_amp = device.type == "cuda"
    max_toks = 4096 if device.type == "cuda" else 2048
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        s = 0
        while s < len(order):
            # Dynamic token-budget batching prevents unified-memory swap on long BoolQ sequences
            b_idx = []
            cur_max = 0
            while s < len(order) and len(b_idx) < bs:
                cand_l = len(flat[order[s]][2])
                new_max = max(cur_max, cand_l)
                if b_idx and new_max * (len(b_idx) + 1) > max_toks:
                    break
                b_idx.append(order[s])
                cur_max = new_max
                s += 1
            seqs = [flat[k][2] for k in b_idx]
            max_l = max(len(q) for q in seqs)
            x_cpu = torch.zeros((len(seqs), max_l), dtype=torch.long)
            for bi, q in enumerate(seqs):
                x_cpu[bi, : len(q)] = torch.tensor(q, dtype=torch.long)
            x = x_cpu.to(device)
            logits, _ = model(x)
            row_ids, pos_ids, tok_ids, item_spans = [], [], [], []
            for bi, k in enumerate(b_idx):
                i_idx, c_idx, _, p_len, c_ids = flat[k]
                start = len(row_ids)
                for j, tid in enumerate(c_ids):
                    row_ids.append(bi)
                    pos_ids.append(p_len - 1 + j)
                    tok_ids.append(tid)
                item_spans.append((i_idx, c_idx, start, len(row_ids)))
            r_t = torch.tensor(row_ids, dtype=torch.long, device=device)
            p_t = torch.tensor(pos_ids, dtype=torch.long, device=device)
            t_t = torch.tensor(tok_ids, dtype=torch.long, device=device)
            sub_logits = logits[r_t, p_t].float()
            lse = torch.logsumexp(sub_logits, dim=-1)
            target_lps = (sub_logits.gather(-1, t_t.unsqueeze(-1)).squeeze(-1) - lse).cpu().tolist()
            for i_idx, c_idx, st, en in item_spans:
                out_map[(i_idx, c_idx)] = float(sum(target_lps[st:en]))
    return [
        [out_map[(i_idx, c_idx)] for c_idx in range(len(cands))]
        for i_idx, (_, cands) in enumerate(prompts_and_cands)
    ]


def eval_ckpt(pt_path: str, smol_items: Dict[str, list], olmes_suites: Dict[str, list], enc, device: torch.device) -> Dict:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = ModelCfg(**ckpt["cfg"])
    model = RefLM(cfg).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    if device.type == "mps":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device)

    # 1. SMOL-TASKS 4,608 items
    per_task = {}
    for tk in ALL_18:
        items = smol_items[tk]
        pc = [(it.prompt, [it.gold, *it.distractors]) for it in items]
        all_lps = _batched_logprobs(model, enc, pc, device)
        pms, accs = [], []
        for lps in all_lps:
            m = max(lps)
            ex = [math.exp(v - m) for v in lps]
            pms.append(ex[0] / sum(ex))
            accs.append(1.0 if lps[0] > max(lps[1:]) else 0.0)
        per_task[tk] = {"pm": float(np.mean(pms)), "acc": float(np.mean(accs))}

    # 2. OLMES 6 suites (N=1,535)
    olmes_res = {}
    for bname in OLMES_6:
        items = olmes_suites[bname]
        pc = [(full_p, cands) for (full_p, _abl_p, cands, _g) in items]
        all_lps = _batched_logprobs(model, enc, pc, device, prepend_space=True)
        raw_pms, norm_accs = [], []
        for (_full_p, _abl_p, cands, g), lps in zip(items, all_lps):
            m = max(lps)
            ex = [math.exp(v - m) for v in lps]
            raw_pms.append(ex[g] / sum(ex))
            nlps = [lp / max(1, len(c.encode("utf-8"))) for lp, c in zip(lps, cands)]
            norm_accs.append(1.0 if nlps[g] == max(nlps) else 0.0)
        olmes_res[bname] = {"raw_pm": float(np.mean(raw_pms)), "norm_acc": float(np.mean(norm_accs))}

    summary = ckpt.get("summary", {})
    val_nll = summary.get("final_val_nll", ckpt.get("final_val_nll", ckpt.get("val_nll")))
    res = {
        "final_val_nll": val_nll,
        "all18_pm": float(np.mean([per_task[t]["pm"] for t in ALL_18])),
        "base13_pm": float(np.mean([per_task[t]["pm"] for t in BASE_13])),
        "online6_pm": float(np.mean([per_task[t]["pm"] for t in ONLINE_6])),
        "online5_pm": float(np.mean([per_task[t]["pm"] for t in ONLINE_5_AUTHORED])),
        "olmes_raw_pm": float(np.mean([olmes_res[b]["raw_pm"] for b in OLMES_6])),
        "olmes_norm_acc": float(np.mean([olmes_res[b]["norm_acc"] for b in OLMES_6])),
        "per_task_smol": per_task,
        "olmes_by_bench": olmes_res,
    }
    del model, ckpt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="Run locally on MPS/CPU using local vast ckpts")
    args = ap.parse_args()

    if args.local:
        out_dir = ROOT / "results/paper_v2_256/diagnostics"
    else:
        out_dir = Path("/workspace/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[eval_3seed] device={device} local={args.local}", flush=True)
    enc = tiktoken.get_encoding("gpt2")

    smol_items = {tk: load_frozen_items(tk, limit=256) for tk in ALL_18}
    olmes_suites = _load_legacy_suites(n=256)

    if args.local:
        specs = [
            ("vanilla2017", 42, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/vanilla2017_20tpp.pt"), 3.5396),
            ("vanilla2017", 43, str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12192148-p85592/ckpts/ref65m_vanilla2017_s43.pt"), 3.5439),
            ("vanilla2017", 137, str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12191945-p93335/ckpts/ref65m_vanilla2017_s137.pt"), 3.5350),
            ("modern2026", 42, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/modern2026_20tpp.pt"), 3.3688),
            ("modern2026", 137, str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12192048-p89400/ckpts/ref65m_modern2026_s137.pt"), 3.3646),
            ("modern2026", 2026, str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12192048-p89400/ckpts/ref65m_modern2026_s2026.pt"), 3.3669),
        ]
    else:
        specs = [
            ("vanilla2017", 42, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/vanilla2017_20tpp.pt"), 3.5396),
            ("vanilla2017", 43, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/vanilla2017_s43.pt"), 3.5439),
            ("vanilla2017", 137, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/vanilla2017_s137.pt"), 3.5350),
            ("modern2026", 42, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/modern2026_20tpp.pt"), 3.3688),
            ("modern2026", 137, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/modern2026_s137.pt"), 3.3646),
            ("modern2026", 2026, hf_hub_download("ryankim17920/modern2026-ref-baselines", "65m/modern2026_s2026.pt"), 3.3669),
        ]
    runs = {}
    if args.local:
        # Reuse already-verified seed 42 numbers from ref_baselines_v2_paired_se.json & ref_baselines_olmes_head2head.json
        rp_s = json.load(open(out_dir / "ref_baselines_v2_paired_se.json"))["summaries"]
        rp_o = json.load(open(out_dir / "ref_baselines_olmes_head2head.json"))["summaries"]
        for arch, rk, vnll in [
            ("vanilla2017", "ref65m_vanilla2017_20tpp", 3.5396),
            ("modern2026", "ref65m_modern2026_20tpp", 3.3688),
        ]:
            rs = rp_s[rk]
            ro = rp_o[rk]
            runs[f"{arch}_s42"] = {
                "final_val_nll": vnll,
                "all18_pm": rs["all18_pm"],
                "base13_pm": rs.get("base13_pm"),
                "online6_pm": rs["online6_pm"],
                "online5_pm": rs["online5_authored_pm"],
                "olmes_raw_pm": ro["olmes_raw_pm"],
                "olmes_norm_acc": ro["olmes_norm_acc"],
            }
            print(f"[eval_3seed] Loaded cached {arch}_s42: All18={runs[f'{arch}_s42']['all18_pm']*100:.2f}% OLMES_acc={runs[f'{arch}_s42']['olmes_norm_acc']*100:.2f}%", flush=True)
        specs = [sp for sp in specs if sp[1] != 42]

    for arch, seed, pt, known_val_nll in specs:
        t0 = time.time()
        key = f"{arch}_s{seed}"
        print(f"[eval_3seed] Scoring {key} ({pt})...", flush=True)
        runs[key] = eval_ckpt(pt, smol_items, olmes_suites, enc, device)
        if runs[key]["final_val_nll"] is None:
            runs[key]["final_val_nll"] = known_val_nll
        r = runs[key]
        print(
            f"  -> {key}: val_nll={r['final_val_nll']:.4f} | All18={r['all18_pm']*100:.2f}% "
            f"Base13={r['base13_pm']*100:.2f}% On6={r['online6_pm']*100:.2f}% "
            f"On5={r['online5_pm']*100:.2f}% | OLMES_pm={r['olmes_raw_pm']*100:.2f}% OLMES_acc={r['olmes_norm_acc']*100:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )

    metrics = ["final_val_nll", "all18_pm", "base13_pm", "online6_pm", "online5_pm", "olmes_raw_pm", "olmes_norm_acc"]
    van_seeds = [42, 43, 137]
    mod_seeds = [42, 137, 2026]
    agg = {}
    for m in metrics:
        v_vals = [runs[f"vanilla2017_s{s}"][m] for s in van_seeds]
        m_vals = [runs[f"modern2026_s{s}"][m] for s in mod_seeds]
        if any(v is None for v in v_vals + m_vals):
            continue
        v_mean, v_sd = statistics.mean(v_vals), statistics.stdev(v_vals)
        m_mean, m_sd = statistics.mean(m_vals), statistics.stdev(m_vals)
        delta_mean = m_mean - v_mean
        se_welch = math.sqrt((m_sd ** 2) / len(m_vals) + (v_sd ** 2) / len(v_vals))
        t_welch = delta_mean / se_welch if se_welch > 0 else 0.0
        agg[m] = {
            "vanilla_mean": v_mean,
            "vanilla_sd": v_sd,
            "modern_mean": m_mean,
            "modern_sd": m_sd,
            "delta_mean": delta_mean,
            "se_welch": se_welch,
            "welch_t": t_welch,
            "seed_values_vanilla": dict(zip(van_seeds, v_vals)),
            "seed_values_modern": dict(zip(mod_seeds, m_vals)),
        }
        scale = 1.0 if m == "final_val_nll" else 100.0
        print(
            f"[3-SEED {m:15s}] Van={v_mean*scale:.2f}±{v_sd*scale:.2f} | "
            f"Mod={m_mean*scale:.2f}±{m_sd*scale:.2f} | "
            f"Delta={delta_mean*scale:+.2f} (SE={se_welch*scale:.2f}, t={t_welch:.2f})",
            flush=True,
        )

    out_path = out_dir / "ref65m_3seed_smol_vs_olmes.json"
    out_path.write_text(json.dumps({
        "vanilla_seeds": van_seeds,
        "modern_seeds": mod_seeds,
        "note": "vanilla2017 seed 2026 diverged to NaN at step 19836 (lr=6e-4, no QK-Norm/z-loss) and was replaced by seed 43.",
        "runs": runs,
        "summary": agg,
    }, indent=2) + "\n")
    print(f"[DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
