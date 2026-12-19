"""Unified Entropy-Matched 2026 News Long-Context Sweep (Figure 4 + Table 12).

Fixes BOTH blind-reviewer empirical blockers in one unified run:
1. Migrates Figure 4 (Short, 1K, 2K, 4K, 8K across SmolLM2-135M, SmolLM2-360M,
   LFM2-350M, Qwen3-0.6B-Base; 4 long tasks; uniform-stride N=128 = items[0::2])
   onto the exact same SmolLM2-135M entropy-matched September-2026 news filler
   (entropy_matched_news_800.json).
2. Re-runs Table 12 (Short, 8K, 16K, 32K on Qwen3-0.6B-Base & Qwen3-1.7B-Base;
   Realistic Retrieval & Negation Retraction) on the uniform-stride N=64 slice
   (items[0::4]) to eliminate the Wave-1 first-64 index shift.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from entropy_matched_docs_800 import DOCS_800
from run_spotlight_555 import (
    _build_woven_prompt_nonrepeating,
    _score_chunked_kv,
    load_frozen_items,
)


def _bootstrap_se(vals: List[float], n_boot: int = 1000, seed: int = 42) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    return float(arr[idx].mean(axis=1).std(ddof=1))


@torch.inference_mode()
def _score_short_to_8k(
    model, tok, prompt: str, cands: List[str], device: torch.device
) -> List[float]:
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    pids = bos + tok.encode(prompt, add_special_tokens=False)
    # Single full forward without cache (works identically on Transformer + LFM2 hybrid conv)
    x = torch.tensor([pids], dtype=torch.long, device=device)
    logits0 = model(input_ids=x, use_cache=False).logits[0, -1].float()
    last_lp = F.log_softmax(logits0, dim=-1)

    lps: List[float] = []
    for c in cands:
        cids = tok.encode(c, add_special_tokens=False)
        if not cids:
            cids = tok.encode(" " + c.lstrip(), add_special_tokens=False)
        if len(cids) == 1:
            lps.append(float(last_lp[cids[0]].item()))
        else:
            xc = torch.tensor([pids + cids], dtype=torch.long, device=device)
            lc = model(input_ids=xc, use_cache=False).logits[0, len(pids) - 1 : len(pids) - 1 + len(cids)].float()
            lp_c = F.log_softmax(lc, dim=-1)
            tgt = torch.tensor(cids, dtype=torch.long, device=device)
            lps.append(float(lp_c.gather(-1, tgt.unsqueeze(-1)).sum().item()))
    return lps


def run_fig4_matched(out_dir: Path, device: torch.device) -> None:
    models = [
        ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M", False),
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("lfm2_350m", "LiquidAI/LFM2-350M", True),
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
    ]
    tasks = ["realistic_retrieval", "negation_retraction", "container_state", "reversal_curse"]
    # Cap 8k at 7900 tokens so SmolLM2 (max_pos=8192) never overflows
    tiers = [("short", 0), ("1k", 1024), ("2k", 2048), ("4k", 4096), ("8k", 7900)]

    # Uniform stride N=128 (items[0::2]) across the full 256-item frozen corpus
    task_items = {tk: load_frozen_items(tk, limit=256)[0::2] for tk in tasks}
    for tk, its in task_items.items():
        assert len(its) == 128, f"{tk}: expected 128, got {len(its)}"

    for tag, mid, trust in models:
        t0 = time.time()
        print(f"\n[FIG4_MATCHED] Loading {tag} ({mid})...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(
            mid, torch_dtype=torch.bfloat16, trust_remote_code=trust
        ).to(device).eval()

        res_rows = []
        for tk in tasks:
            items = task_items[tk]
            for tier_name, tgt in tiers:
                pms, depths = [], []
                for idx, it in enumerate(items):
                    depth = 0.05 + 0.90 * ((idx + 0.5) / 128.0)
                    pstr = it.prompt if tgt == 0 else _build_woven_prompt_nonrepeating(
                        it, DOCS_800, tgt, tok, idx, depth
                    )
                    if tgt > 0:
                        pos = pstr.lower().find(it.gold.strip().lower())
                        emp_depth = (pos / max(1, len(pstr))) if pos >= 0 else depth
                    else:
                        emp_depth = 0.5
                    lps = _score_short_to_8k(model, tok, pstr, [it.gold, *it.distractors], device)
                    m = max(lps)
                    ex = [math.exp(v - m) for v in lps]
                    pms.append(ex[0] / sum(ex))
                    depths.append(emp_depth)

                res_rows.append({
                    "task_name": tk,
                    "length_tier": tier_name,
                    "n_items": len(pms),
                    "prob_mass": round(float(np.mean(pms)), 4),
                    "prob_mass_se": round(_bootstrap_se(pms), 4),
                    "per_item": [{"pm": round(p, 4), "depth": round(d, 4)} for p, d in zip(pms, depths)],
                })
                print(
                    f"  [FIG4 {tag:12s} {tk:20s} {tier_name:5s}] PM={np.mean(pms)*100:5.1f}% ± {_bootstrap_se(pms)*100:4.1f}%",
                    flush=True,
                )

        out_path = out_dir / f"long_depth128_{tag}.json"
        out_path.write_text(
            json.dumps(
                {
                    "model": mid,
                    "tag": tag,
                    "n_per_task": 128,
                    "sampling": "uniform_stride_0_2_of_256",
                    "filler_source": "news_2026_09 entropy-matched (800/10k via SmolLM2-135M)",
                    "elapsed_s": round(time.time() - t0, 1),
                    "results": res_rows,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"[DONE FIG4 {tag}] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_table12_uniform64(out_dir: Path, device: torch.device) -> None:
    models = [
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base"),
        ("qwen3_1.7b", "Qwen/Qwen3-1.7B-Base"),
    ]
    tasks = ["realistic_retrieval", "negation_retraction"]
    lengths = [("short", 0), ("8k", 8192), ("16k", 16384), ("32k", 32000)]
    # Uniform stride N=64 (items[0::4]) across all 256 frozen items -> zero Wave-1 slice bias!
    task_items = {tk: load_frozen_items(tk, limit=256)[0::4] for tk in tasks}
    for tk, its in task_items.items():
        assert len(its) == 64, f"{tk}: expected 64, got {len(its)}"

    out = {
        "n_items": 64,
        "sampling": "uniform_stride_0_4_of_256",
        "filler_source": "news_2026_09 entropy-matched (800/10k via SmolLM2-135M)",
        "tasks": tasks,
        "lengths": [l for l, _ in lengths],
        "models": {},
    }

    for tag, mid in models:
        t0 = time.time()
        print(f"\n[TAB12_UNIF64] Loading {tag} ({mid})...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(
            mid, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()

        by_l: Dict[str, Dict] = {}
        for lt, tgt in lengths:
            by_l[lt] = {}
            for tk in tasks:
                pms, accs, lens = [], [], []
                for idx, it in enumerate(task_items[tk]):
                    depth = 0.1 + 0.8 * ((idx + 0.5) / 64.0)
                    pstr = it.prompt if tgt == 0 else _build_woven_prompt_nonrepeating(
                        it, DOCS_800, tgt, tok, idx, depth
                    )
                    pids = tok.encode(pstr, add_special_tokens=True)
                    cids = [tok.encode(c, add_special_tokens=False) for c in [it.gold, *it.distractors]]
                    lps = _score_chunked_kv(model, tok, pids, cids, device, chunk_size=4096)
                    m = max(lps)
                    ex = [math.exp(v - m) for v in lps]
                    pms.append(ex[0] / sum(ex))
                    accs.append(1.0 if lps[0] > max(lps[1:]) else 0.0)
                    lens.append(len(pids))
                apm, aacc = np.asarray(pms), np.asarray(accs)
                by_l[lt][tk] = {
                    "n": len(pms),
                    "avg_tokens": round(float(np.mean(lens)), 1),
                    "pm": round(float(apm.mean()), 4),
                    "pm_se": round(float(apm.std(ddof=1) / math.sqrt(len(apm))), 4),
                    "acc": round(float(aacc.mean()), 4),
                    "acc_se": round(float(aacc.std(ddof=1) / math.sqrt(len(aacc))), 4),
                }
                r = by_l[lt][tk]
                print(
                    f"  [TAB12 {tag} @{lt:5s} {tk:20s}] PM={r['pm']*100:.1f}±{r['pm_se']*100:.1f}% Acc={r['acc']*100:.1f}%",
                    flush=True,
                )
        out["models"][tag] = {"model_id": mid, "by_length": by_l}
        (out_dir / "long_context_16k_32k_matched.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"[DONE TAB12 {tag}] ({time.time()-t0:.1f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    out_dir = Path("/workspace/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_fig4_matched(out_dir, device)
    run_table12_uniform64(out_dir, device)
    print("[ALL DONE] Unified entropy-matched long-context suite complete.", flush=True)


if __name__ == "__main__":
    main()
