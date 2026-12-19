"""Run Table 12 (Short, 8K, 16K, 32K) on Qwen3-0.6B-Base and Qwen3-1.7B-Base
using the position- and wave-stratified N=64 slice [4*k + (k % 4) for k in range(64)]
and the 800 SmolLM2-135M entropy-matched September-2026 news paragraphs.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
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


def main() -> None:
    out_dir = Path("/workspace/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = [
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base"),
        ("qwen3_1.7b", "Qwen/Qwen3-1.7B-Base"),
    ]
    tasks = ["realistic_retrieval", "negation_retraction"]
    lengths = [("short", 0), ("8k", 8192), ("16k", 16384), ("32k", 32000)]

    # Exact position-balanced (16 per mod-4) & wave-balanced (16 per 64-block) N=64 slice
    strat_idxs = [4 * k + (k % 4) for k in range(64)]
    task_items = {}
    for tk in tasks:
        all_its = load_frozen_items(tk, limit=256)
        task_items[tk] = [all_its[i] for i in strat_idxs]

    out = {
        "n_items": 64,
        "sampling": "stratified_mod4_wave4_of_256",
        "strat_indices": strat_idxs,
        "filler_source": "news_2026_09 entropy-matched (800/10k via SmolLM2-135M)",
        "tasks": tasks,
        "lengths": [l for l, _ in lengths],
        "models": {},
    }

    for tag, mid in models:
        t0 = time.time()
        print(f"\n[TAB12_STRAT64] Loading {tag} ({mid})...", flush=True)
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

    print("[ALL DONE] Stratified N=64 Table 12 complete.", flush=True)


if __name__ == "__main__":
    main()
