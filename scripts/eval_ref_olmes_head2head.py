"""Score all 8 saved 65M & 150M (20/30/40 TPP) controlled WSD checkpoints on OLMES 6 suites (N=1,536) with paired-item SEs."""
from __future__ import annotations

import json
import math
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
from run_icml_accept_sweep import _load_legacy_suites
from run_spotlight_plus1 import paired_stats

OLMES_6 = ["PIQA", "HellaSwag", "ARC-Easy", "WinoGrande", "BoolQ", "OpenBookQA"]


def _batched_logprobs(model: RefLM, enc, prompts_and_cands: List[Tuple[str, List[str]]], device: torch.device, bs: int = 128) -> List[List[float]]:
    max_len = model.cfg.seq_len
    flat = []
    for i_idx, (p_str, cands) in enumerate(prompts_and_cands):
        p_ids = enc.encode(p_str, allowed_special="all")[-(max_len - 64):]
        if not p_ids:
            p_ids = [enc.eot_token]
        for c_idx, c_str in enumerate(cands):
            c_ids = enc.encode(" " + c_str.lstrip(), allowed_special="all")
            if not c_ids:
                c_ids = enc.encode(c_str, allowed_special="all") or [enc.eot_token]
            c_ids = c_ids[:64]
            seq = (p_ids + c_ids)[:-1]
            flat.append((i_idx, c_idx, seq, len(p_ids), c_ids))

    order = sorted(range(len(flat)), key=lambda k: len(flat[k][2]))
    out_map: Dict[Tuple[int, int], float] = {}
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for s in range(0, len(order), bs):
            b_idx = order[s : s + bs]
            seqs = [flat[k][2] for k in b_idx]
            max_l = max(len(q) for q in seqs)
            x = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for bi, q in enumerate(seqs):
                x[bi, : len(q)] = torch.tensor(q, dtype=torch.long)
            logits, _ = model(x)
            for bi, k in enumerate(b_idx):
                i_idx, c_idx, _, p_len, c_ids = flat[k]
                sub = logits[bi, p_len - 1 : p_len - 1 + len(c_ids)].float()
                lp = F.log_softmax(sub, dim=-1)
                out_map[(i_idx, c_idx)] = float(sum(lp[j, tid].item() for j, tid in enumerate(c_ids)))
    return [
        [out_map[(i_idx, c_idx)] for c_idx in range(len(cands))]
        for i_idx, (_, cands) in enumerate(prompts_and_cands)
    ]


def main() -> None:
    out_dir = Path("/workspace/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")
    olmes_suites = _load_legacy_suites(n=256)

    ckpts = [
        ("ref65m_vanilla2017_20tpp", "65m/vanilla2017_20tpp.pt"),
        ("ref65m_modern2026_20tpp", "65m/modern2026_20tpp.pt"),
        ("ref150m_vanilla2017_20tpp", "150m/vanilla2017_20tpp.pt"),
        ("ref150m_vanilla2017_30tpp", "150m/vanilla2017_30tpp.pt"),
        ("ref150m_vanilla2017_40tpp", "150m/vanilla2017_40tpp.pt"),
        ("ref150m_modern2026_20tpp", "150m/modern2026_20tpp.pt"),
        ("ref150m_modern2026_30tpp", "150m/modern2026_30tpp.pt"),
        ("ref150m_modern2026_40tpp", "150m/modern2026_40tpp.pt"),
    ]

    per_ckpt_raw_pm: Dict[str, np.ndarray] = {}
    per_ckpt_norm_acc: Dict[str, np.ndarray] = {}
    summaries: Dict[str, Dict] = {}

    for name, repo_file in ckpts:
        t0 = time.time()
        pt = hf_hub_download("ryankim17920/modern2026-ref-baselines", repo_file)
        ckpt = torch.load(pt, map_location="cpu", weights_only=False)
        cfg = ModelCfg(**ckpt["cfg"])
        model = RefLM(cfg).to(device).eval()
        model.load_state_dict(ckpt["model"], strict=True)

        by_bench = {}
        all_raw_pm, all_norm_acc = [], []
        for bname in OLMES_6:
            items = olmes_suites[bname]
            pc = [(full_p, cands) for (full_p, _abl_p, cands, _g) in items]
            all_lps = _batched_logprobs(model, enc, pc, device)
            raw_pms, norm_accs = [], []
            for (_full_p, _abl_p, cands, g), lps in zip(items, all_lps):
                m = max(lps)
                ex = [math.exp(v - m) for v in lps]
                raw_pms.append(ex[g] / sum(ex))
                nlps = [lp / max(1, len(c.encode("utf-8"))) for lp, c in zip(lps, cands)]
                norm_accs.append(1.0 if nlps[g] == max(nlps) else 0.0)
            a_pm, a_acc = np.asarray(raw_pms), np.asarray(norm_accs)
            by_bench[bname] = {
                "n": len(items),
                "raw_pm": float(a_pm.mean()),
                "raw_pm_se": float(a_pm.std(ddof=1) / math.sqrt(len(a_pm))),
                "norm_acc": float(a_acc.mean()),
                "norm_acc_se": float(a_acc.std(ddof=1) / math.sqrt(len(a_acc))),
            }
            all_raw_pm.extend(raw_pms)
            all_norm_acc.extend(norm_accs)

        per_ckpt_raw_pm[name] = np.asarray(all_raw_pm, dtype=np.float64)
        per_ckpt_norm_acc[name] = np.asarray(all_norm_acc, dtype=np.float64)
        strat_pm_se = math.sqrt(sum(by_bench[b]["raw_pm_se"] ** 2 for b in OLMES_6)) / len(OLMES_6)
        strat_acc_se = math.sqrt(sum(by_bench[b]["norm_acc_se"] ** 2 for b in OLMES_6)) / len(OLMES_6)
        summaries[name] = {
            "olmes_raw_pm": float(np.mean([by_bench[b]["raw_pm"] for b in OLMES_6])),
            "olmes_raw_pm_se_strat": strat_pm_se,
            "olmes_norm_acc": float(np.mean([by_bench[b]["norm_acc"] for b in OLMES_6])),
            "olmes_norm_acc_se_strat": strat_acc_se,
            "by_bench": by_bench,
        }
        print(
            f"[olmes_ref] {name:26s}: raw_pm={summaries[name]['olmes_raw_pm']*100:.2f}±{strat_pm_se*100:.2f}% | "
            f"norm_acc={summaries[name]['olmes_norm_acc']*100:.2f}±{strat_acc_se*100:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del model, ckpt
        torch.cuda.empty_cache()

    pairs = [
        ("65m_20tpp", "ref65m_modern2026_20tpp", "ref65m_vanilla2017_20tpp"),
        ("150m_20tpp", "ref150m_modern2026_20tpp", "ref150m_vanilla2017_20tpp"),
        ("150m_30tpp", "ref150m_modern2026_30tpp", "ref150m_vanilla2017_30tpp"),
        ("150m_40tpp", "ref150m_modern2026_40tpp", "ref150m_vanilla2017_40tpp"),
    ]
    paired = {}
    for label, mod, van in pairs:
        paired[label] = {
            "olmes_raw_pm": paired_stats(per_ckpt_raw_pm[mod], per_ckpt_raw_pm[van]),
            "olmes_norm_acc": paired_stats(per_ckpt_norm_acc[mod], per_ckpt_norm_acc[van]),
        }
        p_pm = paired[label]["olmes_raw_pm"]
        p_ac = paired[label]["olmes_norm_acc"]
        print(
            f"  [PAIRED OLMES {label:10s}] raw_pm: {p_pm['delta']*100:+.2f}±{p_pm['paired_se']*100:.2f} pp (z={p_pm['z']:.2f}, p={p_pm['p_two_sided']:.2e}) | "
            f"norm_acc: {p_ac['delta']*100:+.2f}±{p_ac['paired_se']*100:.2f} pp (z={p_ac['z']:.2f}, p={p_ac['p_two_sided']:.2e})",
            flush=True,
        )

    out_path = out_dir / "ref_baselines_olmes_head2head.json"
    out_path.write_text(json.dumps({"summaries": summaries, "paired_comparisons": paired}, indent=2) + "\n")
    print(f"[DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
