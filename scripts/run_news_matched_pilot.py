"""3-minute pilot: test length- & register-matched news_2026_09 filler (45-75w) on Peak-NLL & Window-Mean-NLL AUROC."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from run_spotlight_555 import compute_auroc, load_frozen_items, _split_sents, _token_nlls_fast
from news_matched_filler import NEWS_MATCHED_DOCS

def main() -> None:
    out_dir = Path("/workspace/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
        ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ]
    tasks = ["realistic_retrieval", "split_elimination"]
    lengths = [("1k", 14, 7), ("4k", 52, 26)]  # ~65 tok/doc -> 14 docs ~ 1K, 52 docs ~ 4K
    task_items = {tk: load_frozen_items(tk, limit=64) for tk in tasks}

    out = {"n_items": 64, "filler_source": "news_2026_09 (45-75 words)", "models": {}}
    for tag, mid, trust in models:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, trust_remote_code=trust).to(device).eval()
        sep_ids = tok.encode("\n\n---\n\n", add_special_tokens=False)
        bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
        ftoks = [tok.encode(d, add_special_tokens=False) for d in NEWS_MATCHED_DOCS]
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
                print(f"  [{tag:12s} {tk:19s} @{lt}] SMOL max/mean/p95={sm['auroc_max']:.3f}/{sm['auroc_mean']:.3f}/{sm['auroc_p95']:.3f} | PK={pk['auroc_max']:.3f}/{pk['auroc_mean']:.3f}/{pk['auroc_p95']:.3f}", flush=True)
        out["models"][tag] = {"model_id": mid, "cells": cells}
        (out_dir / "surprisal_news_matched.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"[DONE {tag}] ({time.time()-t0:.1f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
