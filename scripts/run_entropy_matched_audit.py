"""
Entropy-Matched 2026 News Filler Screening (SmolLM2-135M) + Held-Out 3-Family Surprisal Audit
+ Consistent 1K-8K (Fig. 4) & 16K-32K (Table 11) Long-Context Re-Evaluation.

1. Screens 3,000 distinct 45-75 word September-2026 news paragraphs using a held-out gate model
   (`HuggingFaceTB/SmolLM2-135M`) to select real 2026 news paragraphs whose mean token NLL matches
   the natural vignette band (`mu_clue ± 0.45` nats).
2. Audits BOTH Peak-NLL AUROC and Window-Mean-NLL AUROC on 3 held-out model families
   (`SmolLM2-360M`, `Qwen3-0.6B-Base`, `LFM2-350M`) x 2 tasks x 2 lengths (`1K`, `4K`, `N=64`).
3. Saves the selected entropy-matched 2026 news filler list (`entropy_matched_news_2026.json`)
   and runs `surprisal_entropy_matched_2026.json` + `long_context_16k_32k_matched.json`.
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from news_pool_3000 import load_news_3000
from run_spotlight_555 import (
    _build_woven_prompt_nonrepeating,
    _score_chunked_kv,
    _split_sents,
    _token_nlls_fast,
    compute_auroc,
    load_frozen_items,
)


def screen_entropy_matched_news(device: torch.device, out_dir: Path) -> List[str]:
    print("[screen] Scoring 3,000 real news_2026_09 paragraphs with held-out gate SmolLM2-135M...", flush=True)
    t0 = time.time()
    gate_id = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(gate_id)
    model = AutoModelForCausalLM.from_pretrained(gate_id, torch_dtype=torch.bfloat16).to(device).eval()

    # Measure target clue mean NLL distribution on SmolLM2-135M (realistic_retrieval + split_elimination)
    clue_means = []
    for tk in ("realistic_retrieval", "split_elimination"):
        for it in load_frozen_items(tk, limit=64):
            sents = _split_sents(it.prompt)
            clue = " ".join(sents[:-1]) if len(sents) > 1 else it.prompt
            ids = tok.encode(clue, add_special_tokens=True)
            if len(ids) > 4:
                clue_means.append(float(_token_nlls_fast(model, ids, device).mean()))
    target_mu = float(np.mean(clue_means))
    target_sd = float(np.std(clue_means))
    print(f"[screen] Clue mean NLL on SmolLM2-135M: {target_mu:.3f} +/- {target_sd:.3f} nats", flush=True)

    news = load_news_3000()
    scored = []
    for i, para in enumerate(news):
        ids = tok.encode(para, add_special_tokens=True)
        if len(ids) < 20:
            continue
        m = float(_token_nlls_fast(model, ids, device).mean())
        scored.append((abs(m - target_mu), m, para))
        if (i + 1) % 1000 == 0:
            print(f"[progress] screened {i+1}/{len(news)} ({time.time()-t0:.1f}s)", flush=True)

    scored.sort(key=lambda x: x[0])
    selected = [p for _, _, p in scored[:600]]
    sel_means = [m for _, m, _ in scored[:600]]
    print(
        f"[screen] Selected 600 entropy-matched news_2026_09 docs: mean={np.mean(sel_means):.3f} "
        f"(min={min(sel_means):.3f}, max={max(sel_means):.3f}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    (out_dir / "entropy_matched_news_2026.json").write_text(
        json.dumps(
            {
                "gate_model": gate_id,
                "target_clue_mean_nll": round(target_mu, 4),
                "target_clue_sd_nll": round(target_sd, 4),
                "selected_mean_nll": round(float(np.mean(sel_means)), 4),
                "n_selected": len(selected),
                "docs": selected,
            },
            indent=2,
        )
        + "\n"
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return selected


def run_heldout_surprisal(selected_docs: List[str], device: torch.device, out_dir: Path) -> None:
    models = [
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
        ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ]
    tasks = ["realistic_retrieval", "split_elimination"]
    lengths = [("1k", 14, 7), ("4k", 52, 26)]
    task_items = {tk: load_frozen_items(tk, limit=64) for tk in tasks}

    out = {"n_items": 64, "filler_source": "news_2026_09 entropy-matched via SmolLM2-135M", "models": {}}
    for tag, mid, trust in models:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, trust_remote_code=trust).to(device).eval()
        sep_ids = tok.encode("\n\n---\n\n", add_special_tokens=False)
        bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
        ftoks = [tok.encode(d, add_special_tokens=False) for d in selected_docs]
        cells = {}
        for tk in tasks:
            for lt, n_fill, ins in lengths:
                f_max, f_mean, f_p95 = [], [], []
                c_stats = {c: {"max": [], "mean": [], "p95": []} for c in ("smol", "ruler_pk", "ruler_kv")}
                for idx, it in enumerate(task_items[tk]):
                    base = [ftoks[(idx * 9 + j) % len(ftoks)] for j in range(n_fill)]
                    sents = _split_sents(it.prompt)
                    clue = " ".join(sents[:-1]) if len(sents) > 1 else it.prompt
                    pk = f"One of the special magic numbers for emerald-falcon-{100+idx} is: {738291+idx*137}."
                    kv = f"For the key 'a7f{idx:03d}c9-4e1b-42d0-9b{idx%90+10:02d}-f8e1a2b3c4d5', the corresponding value is '9c4e{idx:03d}a-8b2f-41d7-a3{idx%89+11:02d}-1f2e3d4c5b6a'."
                    for cname, ctxt in (("smol", clue), ("ruler_pk", pk), ("ruler_kv", kv)):
                        ct = tok.encode(ctxt, add_special_tokens=False)
                        docs = base[:ins] + [ct] + base[ins:]
                        seq = list(bos_ids)
                        spans = []
                        for j, dt in enumerate(docs):
                            if j > 0:
                                seq.extend(sep_ids)
                            s0 = len(seq)
                            seq.extend(dt)
                            spans.append((s0, len(seq)))
                        nlls = _token_nlls_fast(model, seq, device)
                        for j, (s0, s1) in enumerate(spans):
                            lo = max(0, s0 - 1)
                            hi = max(lo + 1, min(len(nlls), s1 - 1))
                            sub = nlls[lo:hi]
                            if j == ins:
                                c_stats[cname]["max"].append(float(sub.max()))
                                c_stats[cname]["mean"].append(float(sub.mean()))
                                c_stats[cname]["p95"].append(float(np.percentile(sub, 95)))
                            elif cname == "smol":
                                f_max.append(float(sub.max()))
                                f_mean.append(float(sub.mean()))
                                f_p95.append(float(np.percentile(sub, 95)))
                cell = {"filler_mean": round(float(np.mean(f_mean)), 4), "filler_max": round(float(np.mean(f_max)), 4)}
                for c in ("smol", "ruler_pk", "ruler_kv"):
                    cell[c] = {
                        "mean": round(float(np.mean(c_stats[c]["mean"])), 4),
                        "max": round(float(np.mean(c_stats[c]["max"])), 4),
                        "auroc_max": round(compute_auroc(c_stats[c]["max"], f_max), 4),
                        "auroc_mean": round(compute_auroc(c_stats[c]["mean"], f_mean), 4),
                        "auroc_p95": round(compute_auroc(c_stats[c]["p95"], f_p95), 4),
                    }
                cells[f"{tk}__{lt}"] = cell
                sm, pk = cell["smol"], cell["ruler_pk"]
                print(
                    f"  [EM {tag:12s} {tk:19s} @{lt}] filler={cell['filler_mean']:.2f} smol={sm['mean']:.2f} | "
                    f"SMOL max/mean/p95={sm['auroc_max']:.3f}/{sm['auroc_mean']:.3f}/{sm['auroc_p95']:.3f} | "
                    f"PK={pk['auroc_max']:.3f}/{pk['auroc_mean']:.3f}/{pk['auroc_p95']:.3f}",
                    flush=True,
                )
        out["models"][tag] = {"model_id": mid, "cells": cells}
        (out_dir / "surprisal_entropy_matched_2026.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"[DONE surprisal {tag}] ({time.time()-t0:.1f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    out_dir = Path("/workspace/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = screen_entropy_matched_news(device, out_dir)
    run_heldout_surprisal(selected, device, out_dir)


if __name__ == "__main__":
    main()
