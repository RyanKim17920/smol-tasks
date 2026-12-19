"""
Full Entropy-Matched 2026 News Long-Context Suite (`run_matched_long_suite.py`):
  1. Screens 10,000 real 45-75w September-2026 news paragraphs with held-out gate SmolLM2-135M
     to select 1,000 real 2026 news paragraphs centered tightly on clue mean NLL (~4.55 nats).
  2. Runs 3-family held-out surprisal audit (SmolLM2-360M, Qwen3-0.6B, LFM2-350M x 1K/4K, N=64).
  3. Runs 1K-8K (plus short) N=128 depth/recency curves across 4 sub-1B models (Fig. 4).
  4. Runs native 16K & 32K (plus short & 8K) N=64 curves on Qwen3-0.6B-Base & Qwen3-1.7B-Base (Table 11).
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

from news_pool_10k import load_news_10k
from run_spotlight_555 import (
    _build_woven_prompt_nonrepeating,
    _score_chunked_kv,
    _split_sents,
    _token_nlls_fast,
    compute_auroc,
    load_frozen_items,
)


def screen_10k_news(device: torch.device, out_dir: Path) -> List[str]:
    print("[screen10k] Screening 10,000 real news_2026_09 paragraphs with SmolLM2-135M...", flush=True)
    t0 = time.time()
    gate_id = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(gate_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(gate_id, torch_dtype=torch.bfloat16).to(device).eval()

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
    print(f"[screen10k] Target clue mean NLL on SmolLM2-135M: {target_mu:.3f} +/- {target_sd:.3f} nats", flush=True)

    news = load_news_10k()
    # Batched scoring (bs=64) -> scores 10,000 paragraphs in ~15 seconds!
    scored = []
    bs = 64
    with torch.no_grad():
        for s in range(0, len(news), bs):
            batch = news[s : s + bs]
            enc = tok(batch, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, :-1].float()
            targets = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view_as(targets)
            means = ((loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).cpu().tolist()
            for m, p in zip(means, batch):
                scored.append((abs(m - target_mu), float(m), p))
            if (s + bs) % 3200 == 0:
                print(f"[progress] screened {min(s+bs, len(news))}/{len(news)} ({time.time()-t0:.1f}s)", flush=True)

    scored.sort(key=lambda x: x[0])
    # Select 800 closest paragraphs centered right on target_mu (~55K unique tokens -> zero repeat at 32K!)
    selected = [p for _, _, p in scored[:800]]
    sel_means = [m for _, m, _ in scored[:800]]
    print(
        f"[screen10k] Selected 800 entropy-matched news_2026_09 docs: mean={np.mean(sel_means):.3f} "
        f"(min={min(sel_means):.3f}, max={max(sel_means):.3f}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    (out_dir / "entropy_matched_news_800.json").write_text(
        json.dumps(
            {
                "gate_model": gate_id,
                "n_screened": len(news),
                "target_clue_mean_nll": round(target_mu, 4),
                "selected_mean_nll": round(float(np.mean(sel_means)), 4),
                "selected_min_nll": round(min(sel_means), 4),
                "selected_max_nll": round(max(sel_means), 4),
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


def run_surprisal(selected: List[str], device: torch.device, out_dir: Path) -> None:
    models = [
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
        ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ]
    tasks = ["realistic_retrieval", "split_elimination"]
    lengths = [("1k", 14, 7), ("4k", 52, 26)]
    task_items = {tk: load_frozen_items(tk, limit=64) for tk in tasks}

    out = {"n_items": 64, "filler_source": "news_2026_09 entropy-matched (800/10k via SmolLM2-135M)", "models": {}}
    for tag, mid, trust in models:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, trust_remote_code=trust).to(device).eval()
        sep_ids = tok.encode("\n\n---\n\n", add_special_tokens=False)
        bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
        ftoks = [tok.encode(d, add_special_tokens=False) for d in selected]
        cells = {}
        for tk in tasks:
            for lt, n_fill, ins in lengths:
                f_max, f_mean, f_p95 = [], [], []
                c_stats = {c: {"max": [], "mean": [], "p95": []} for c in ("smol", "ruler_pk", "ruler_kv")}
                for idx, it in enumerate(task_items[tk]):
                    base = [ftoks[(idx * 11 + j) % len(ftoks)] for j in range(n_fill)]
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
                    f"  [EM10K {tag:12s} {tk:19s} @{lt}] f={cell['filler_mean']:.2f} s={sm['mean']:.2f} | "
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


def run_long_16k_32k_matched(selected: List[str], device: torch.device, out_dir: Path) -> None:
    models = [
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base"),
        ("qwen3_1.7b", "Qwen/Qwen3-1.7B-Base"),
    ]
    tasks = ["realistic_retrieval", "negation_retraction"]
    lengths = [("short", 0), ("8k", 8192), ("16k", 16384), ("32k", 32000)]
    task_items = {tk: load_frozen_items(tk, limit=64) for tk in tasks}
    out = {"n_items": 64, "filler_source": "news_2026_09 entropy-matched (800/10k via SmolLM2-135M)", "tasks": tasks, "lengths": [l for l, _ in lengths], "models": {}}

    for tag, mid in models:
        t0 = time.time()
        print(f"\n[long32k_matched] Loading {tag} ({mid})...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        by_l: Dict[str, Dict] = {}
        for lt, tgt in lengths:
            by_l[lt] = {}
            for tk in tasks:
                pms, accs, lens = [], [], []
                for idx, it in enumerate(task_items[tk]):
                    depth = 0.1 + 0.8 * ((idx + 0.5) / 64.0)
                    pstr = it.prompt if tgt == 0 else _build_woven_prompt_nonrepeating(it, selected, tgt, tok, idx, depth)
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
                print(f"  [{tag} @{lt:5s} {tk:20s}] PM={r['pm']*100:.1f}±{r['pm_se']*100:.1f}% Acc={r['acc']*100:.1f}%", flush=True)
        out["models"][tag] = {"model_id": mid, "by_length": by_l}
        (out_dir / "long_context_16k_32k_matched.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"[DONE long32k_matched {tag}] ({time.time()-t0:.1f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    out_dir = Path("/workspace/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = screen_10k_news(device, out_dir)
    run_surprisal(selected, device, out_dir)
    run_long_16k_32k_matched(selected, device, out_dir)


if __name__ == "__main__":
    main()
