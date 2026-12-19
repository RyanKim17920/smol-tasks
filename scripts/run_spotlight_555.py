"""
ICML 5/5/5 Spotlight Experiment Suite (`run_spotlight_555.py`):
  1. `register_surprisal`: Length- & register-matched inline clue weaving vs standalone weaving
     and inline RULER passkey/KV across 3 tokenizer families (SmolLM2-360M, Qwen3-0.6B-Base,
     LFM2-350M), 2 tasks (realistic_retrieval, split_elimination), 2 lengths (1K, 4K), N=64/cell.
  2. `long_16k_32k`: Native 16K & 32K long-context evaluation (plus short & 8K anchors) on
     Qwen3-0.6B-Base, Qwen3-1.7B-Base, and Qwen3-4B-Base across realistic_retrieval and
     negation_retraction (N=64/cell, zero repeated filler paragraphs, chunked KV-cache prefill).
  3. `olmo2_traj`: Modern 2025 public pretraining trajectory (`allenai/OLMo-2-0425-1B`, 6 Stage-1
     checkpoints from 1B to 4,001B tokens) head-to-head on SMOL Online-6 (N=1,536), SMOL
     Online-5 Authored (N=1,280), and OLMES 6 suites (N=1,536).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from smol_tasks.types import TaskItem

ONLINE_6 = [
    "split_elimination",
    "realistic_retrieval",
    "negation_retraction",
    "container_state",
    "reversal_curse",
    "physical_affordance",
]
ONLINE_5_AUTHORED = [t for t in ONLINE_6 if t != "physical_affordance"]


def _split_sents(text: str) -> List[str]:
    return [
        s.strip()
        for s in re.split(
            r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<=[.!?])\s+",
            text.strip(),
        )
        if s.strip()
    ]


def ensure_frozen_corpus() -> None:
    short_dir = ROOT / "corpus" / "v1_authored" / "short"
    if short_dir.exists() and len(list(short_dir.glob("*.jsonl"))) >= 18:
        return
    from huggingface_hub import snapshot_download
    print("[setup] Downloading frozen 4,608-item short corpus from HF ryankim17920/smol-tasks...", flush=True)
    short_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="ryankim17920/smol-tasks",
        repo_type="dataset",
        allow_patterns=["short/*.jsonl"],
        local_dir=str(short_dir.parent),
    )


def load_frozen_items(task_name: str, limit: int = 256) -> List[TaskItem]:
    ensure_frozen_corpus()
    fp = ROOT / "corpus" / "v1_authored" / "short" / f"{task_name}.jsonl"
    items: List[TaskItem] = []
    with open(fp, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            r = json.loads(line)
            items.append(
                TaskItem(
                    task_name=task_name,
                    family=r.get("family", ""),
                    item_id=i,
                    length_tier="short",
                    prompt=r["prompt"],
                    gold=r["gold"],
                    distractors=r["distractors"],
                    metadata=r.get("metadata", {}),
                )
            )
    return items


def compute_auroc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return 0.5
    p_arr = np.asarray(pos, dtype=np.float64)
    n_arr = np.asarray(neg, dtype=np.float64)
    combined = np.concatenate([p_arr, n_arr])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_vals = combined[order]
    n_tot = len(combined)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    n_pos, n_neg = len(p_arr), len(n_arr)
    u = float(ranks[:n_pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _token_nlls_fast(model, ids: List[int], device: torch.device) -> np.ndarray:
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=x, use_cache=False).logits[0, :-1].float()
        nlls = F.cross_entropy(logits, x[0, 1:], reduction="none")
    return nlls.cpu().numpy()


def _embed_inline_matched(host_para: str, insert_text: str) -> str:
    """Embed insert_text inside a host 2026 prose paragraph so total length matches filler."""
    sents = _split_sents(host_para)
    if len(sents) >= 3:
        # Keep opening and closing context sentences, replace middle with insert_text
        return f"{sents[0]} {insert_text} {sents[-1]}"
    elif len(sents) == 2:
        return f"{sents[0]} {insert_text} {sents[1]}"
    return f"{host_para[:160].rsplit(' ', 1)[0]}. {insert_text}"


def run_register_surprisal(out_dir: Path, n_items: int = 64) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from surprisal_filler_data import GENERAL_DOCS

    filler_docs = [t.strip() for t in GENERAL_DOCS if len(t.strip()) >= 260]
    assert len(filler_docs) >= 120
    print(f"[register_surprisal] Loaded {len(filler_docs)} general 2026 archive paragraphs", flush=True)

    models = [
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
        ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ]
    tasks = ["realistic_retrieval", "split_elimination"]
    lengths = [("1k", 10, 5), ("4k", 36, 18)]
    task_items = {tk: load_frozen_items(tk, limit=n_items) for tk in tasks}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = out_dir / "surprisal_register_matched.json"

    all_results: Dict[str, object] = {
        "n_items": n_items,
        "tasks": tasks,
        "lengths": ["1k", "4k"],
        "models": {},
    }

    for tag, model_id, trust in models:
        t_m0 = time.time()
        print(f"\n[register_surprisal] Loading {tag} ({model_id})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=trust
        ).to(device)
        model.eval()

        sep_ids = tok.encode("\n\n---\n\n", add_special_tokens=False)
        bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []
        filler_tok = [tok.encode(d, add_special_tokens=False) for d in filler_docs]

        model_cells: Dict[str, Dict] = {}
        for tk in tasks:
            items = task_items[tk]
            for lt_name, n_fill, ins_pos in lengths:
                t0 = time.time()
                total_toks = 0
                filler_max, filler_mean, filler_p95 = [], [], []
                conds = ("smol_inline", "ruler_pk_inline", "ruler_kv_inline")
                cond_stats = {c: {"max": [], "mean": [], "p95": []} for c in conds}

                for idx, it in enumerate(items):
                    base_indices = [(idx * 7 + j) % len(filler_docs) for j in range(n_fill + 1)]
                    base_toks = [filler_tok[bi] for bi in base_indices[:n_fill]]
                    host_para = filler_docs[base_indices[n_fill]]

                    orig_sents = _split_sents(it.prompt)
                    clue_para = " ".join(orig_sents[:-1]) if len(orig_sents) > 1 else it.prompt
                    passkey = (
                        f"One of the special magic numbers for emerald-falcon-{100 + idx} "
                        f"is: {738291 + idx * 137}."
                    )
                    kv_key = f"a7f{idx:03d}c9-4e1b-42d0-9b{idx % 90 + 10:02d}-f8e1a2b3c4d5"
                    kv_val = f"9c4e{idx:03d}a-8b2f-41d7-a3{idx % 89 + 11:02d}-1f2e3d4c5b6a"
                    ruler_kv = f"For the key '{kv_key}', the corresponding value is '{kv_val}'."

                    cond_texts = {
                        "smol_inline": _embed_inline_matched(host_para, clue_para),
                        "ruler_pk_inline": _embed_inline_matched(host_para, passkey),
                        "ruler_kv_inline": _embed_inline_matched(host_para, ruler_kv),
                    }

                    for cname, ctext in cond_texts.items():
                        ctok = tok.encode(ctext, add_special_tokens=False)
                        doc_toks = base_toks[:ins_pos] + [ctok] + base_toks[ins_pos:]
                        seq = list(bos_ids)
                        spans: List[Tuple[int, int]] = []
                        for j, dt in enumerate(doc_toks):
                            if j > 0:
                                seq.extend(sep_ids)
                            s0 = len(seq)
                            seq.extend(dt)
                            spans.append((s0, len(seq)))
                        nlls = _token_nlls_fast(model, seq, device)
                        total_toks += len(seq)

                        for j, (s0, s1) in enumerate(spans):
                            lo = max(0, s0 - 1)
                            hi = max(lo + 1, min(len(nlls), s1 - 1))
                            sub = nlls[lo:hi]
                            s_max = float(sub.max())
                            s_mean = float(sub.mean())
                            s_p95 = float(np.percentile(sub, 95))
                            if j == ins_pos:
                                cond_stats[cname]["max"].append(s_max)
                                cond_stats[cname]["mean"].append(s_mean)
                                cond_stats[cname]["p95"].append(s_p95)
                            elif cname == "smol_inline":
                                filler_max.append(s_max)
                                filler_mean.append(s_mean)
                                filler_p95.append(s_p95)

                    if (idx + 1) % 32 == 0 or (idx + 1) == len(items):
                        dt = max(1e-6, time.time() - t0)
                        print(
                            f"[progress] register_surprisal {tag} {tk} @{lt_name} "
                            f"{idx+1}/{len(items)} tok/s={total_toks/dt:.0f}",
                            flush=True,
                        )

                cell = {
                    "n_items": len(items),
                    "avg_seq_tokens": round(total_toks / (len(items) * len(conds)), 1),
                    "filler_mean_nll": round(float(np.mean(filler_mean)), 4),
                    "filler_max_nll": round(float(np.mean(filler_max)), 4),
                }
                for cname in conds:
                    cell[cname] = {
                        "mean_nll": round(float(np.mean(cond_stats[cname]["mean"])), 4),
                        "max_nll": round(float(np.mean(cond_stats[cname]["max"])), 4),
                        "auroc_max": round(compute_auroc(cond_stats[cname]["max"], filler_max), 4),
                        "auroc_mean": round(compute_auroc(cond_stats[cname]["mean"], filler_mean), 4),
                        "auroc_p95": round(compute_auroc(cond_stats[cname]["p95"], filler_p95), 4),
                    }
                key = f"{tk}__{lt_name}"
                model_cells[key] = cell
                sm, pk = cell["smol_inline"], cell["ruler_pk_inline"]
                print(
                    f"  -> {tag} {key}: SMOL-inline max/mean/p95={sm['auroc_max']:.3f}/{sm['auroc_mean']:.3f}/{sm['auroc_p95']:.3f} "
                    f"| PK-inline={pk['auroc_max']:.3f}/{pk['auroc_mean']:.3f}/{pk['auroc_p95']:.3f}",
                    flush=True,
                )

        all_results["models"][tag] = {"model_id": model_id, "cells": model_cells}
        out_path.write_text(json.dumps(all_results, indent=2) + "\n")
        print(f"[register_surprisal] Saved {out_path} ({time.time()-t_m0:.1f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def _build_woven_prompt_nonrepeating(
    it: TaskItem,
    filler_docs: List[str],
    target_tokens: int,
    tok,
    item_idx: int,
    depth: float,
) -> str:
    """Build a non-repeating 2026 archive prompt of ~target_tokens with clue at given depth."""
    sents = _split_sents(it.prompt)
    clue = " ".join(sents[:-1]) if len(sents) > 1 else it.prompt
    closing = sents[-1] if len(sents) > 1 else ""

    # Estimate ~110 tokens per filler doc; select distinct non-repeating docs starting from item offset
    n_needed = max(4, min(len(filler_docs) - 1, int(target_tokens / 100)))
    start = (item_idx * 17) % len(filler_docs)
    docs = [filler_docs[(start + j) % len(filler_docs)] for j in range(n_needed)]

    # Trim to exact token budget using tokenizer
    chosen: List[str] = []
    cur_toks = len(tok.encode(clue + "\n\n" + closing, add_special_tokens=False))
    for d in docs:
        dt = len(tok.encode(d, add_special_tokens=False)) + 4
        if cur_toks + dt > target_tokens - 32:
            break
        chosen.append(d)
        cur_toks += dt

    ins_pos = max(0, min(len(chosen), int(round(depth * len(chosen)))))
    woven_docs = chosen[:ins_pos] + [clue] + chosen[ins_pos:]
    return "\n\n---\n\n".join(woven_docs) + "\n\n---\n\n" + closing


def _score_chunked_kv(model, tok, prompt_ids: List[int], cand_ids_list: List[List[int]], device: torch.device, chunk_size: int = 4096) -> List[float]:
    """Exact chunked KV-cache prefill + continuation log-prob scoring (low VRAM at 32K)."""
    with torch.no_grad():
        pkv = None
        last_logits = None
        for s in range(0, len(prompt_ids), chunk_size):
            chunk = torch.tensor([prompt_ids[s : s + chunk_size]], dtype=torch.long, device=device)
            out = model(input_ids=chunk, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            last_logits = out.logits[0, -1].float()
        first_lp = F.log_softmax(last_logits, dim=-1)

        lps: List[float] = []
        for ctok in cand_ids_list:
            if not ctok:
                lps.append(-1e9)
                continue
            lp = float(first_lp[ctok[0]].item())
            if len(ctok) > 1:
                # Clone/crop cache length for multi-token candidates? Easier: run 1 step per extra token
                # without mutating pkv by copying DynamicCache or scoring only the few extra tokens.
                # For 1-3 extra tokens, deepcopying pkv is expensive; instead use DynamicCache.crop!
                base_len = len(prompt_ids)
                cur_pkv = pkv
                for j in range(len(ctok) - 1):
                    inp = torch.tensor([[ctok[j]]], dtype=torch.long, device=device)
                    o2 = model(input_ids=inp, past_key_values=cur_pkv, use_cache=True)
                    cur_pkv = o2.past_key_values
                    lp += float(F.log_softmax(o2.logits[0, -1].float(), dim=-1)[ctok[j + 1]].item())
                n_added = len(ctok) - 1
                if hasattr(cur_pkv, "crop") and n_added > 0:
                    try:
                        cur_pkv.crop(-n_added)
                    except ValueError:
                        cur_pkv.crop(base_len)
            lps.append(lp)
    return lps


def run_long_16k_32k(out_dir: Path, n_items: int = 64) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from surprisal_filler_data import FILLER_DOCS

    models = [
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base"),
        ("qwen3_1.7b", "Qwen/Qwen3-1.7B-Base"),
        ("qwen3_4b", "Qwen/Qwen3-4B-Base"),
    ]
    tasks = ["realistic_retrieval", "negation_retraction"]
    lengths = [("short", 0), ("8k", 8192), ("16k", 16384), ("32k", 32000)]
    task_items = {tk: load_frozen_items(tk, limit=n_items) for tk in tasks}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = out_dir / "long_context_16k_32k.json"

    results: Dict[str, object] = {
        "n_items": n_items,
        "tasks": tasks,
        "lengths": [lt for lt, _ in lengths],
        "models": {},
    }

    for tag, model_id in models:
        t_m0 = time.time()
        print(f"\n[long_16k_32k] Loading {tag} ({model_id})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        model.eval()

        m_res: Dict[str, Dict] = {}
        for lt_name, target_toks in lengths:
            m_res[lt_name] = {}
            for tk in tasks:
                t0 = time.time()
                items = task_items[tk]
                pms, accs, actual_lens = [], [], []
                total_toks = 0
                for idx, it in enumerate(items):
                    depth = 0.1 + 0.8 * ((idx + 0.5) / len(items))
                    if target_toks == 0:
                        prompt_str = it.prompt
                    else:
                        prompt_str = _build_woven_prompt_nonrepeating(
                            it, FILLER_DOCS, target_toks, tok, idx, depth
                        )
                    p_ids = tok.encode(prompt_str, add_special_tokens=True)
                    cands = [it.gold, *it.distractors]
                    c_ids = [tok.encode(c, add_special_tokens=False) for c in cands]
                    lps = _score_chunked_kv(model, tok, p_ids, c_ids, device, chunk_size=4096)
                    m = max(lps)
                    exps = [math.exp(v - m) for v in lps]
                    pms.append(exps[0] / sum(exps))
                    accs.append(1.0 if lps[0] > max(lps[1:]) else 0.0)
                    actual_lens.append(len(p_ids))
                    total_toks += len(p_ids)
                    if (idx + 1) % 32 == 0 or (idx + 1) == len(items):
                        dt = max(1e-6, time.time() - t0)
                        print(
                            f"[progress] long {tag} @{lt_name} {tk} {idx+1}/{len(items)} "
                            f"avg_len={np.mean(actual_lens):.0f} tok/s={total_toks/dt:.0f}",
                            flush=True,
                        )
                a_pm = np.asarray(pms, dtype=np.float64)
                a_acc = np.asarray(accs, dtype=np.float64)
                m_res[lt_name][tk] = {
                    "n": len(items),
                    "avg_tokens": round(float(np.mean(actual_lens)), 1),
                    "pm": round(float(a_pm.mean()), 4),
                    "pm_se": round(float(a_pm.std(ddof=1) / math.sqrt(len(a_pm))), 4),
                    "acc": round(float(a_acc.mean()), 4),
                    "acc_se": round(float(a_acc.std(ddof=1) / math.sqrt(len(a_acc))), 4),
                }
                r = m_res[lt_name][tk]
                print(
                    f"  -> {tag} @{lt_name:5s} {tk:20s}: PM={r['pm']*100:.1f}±{r['pm_se']*100:.1f}% "
                    f"Acc={r['acc']*100:.1f}% (avg {r['avg_tokens']:.0f} tok)",
                    flush=True,
                )

        results["models"][tag] = {"model_id": model_id, "by_length": m_res}
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"[long_16k_32k] Saved {out_path} ({time.time()-t_m0:.1f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_olmo2_traj(out_dir: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_icml_accept_sweep import _load_legacy_suites, _score_suite

    revs = [
        ("1B", "stage1-step300-tokens1B"),
        ("21B", "stage1-step10000-tokens21B"),
        ("105B", "stage1-step50000-tokens105B"),
        ("420B", "stage1-step200000-tokens420B"),
        ("1909B", "stage1-step910000-tokens1909B"),
        ("4001B", "stage1-step1907359-tokens4001B"),
    ]
    olmes_6 = ["PIQA", "HellaSwag", "ARC-Easy", "WinoGrande", "BoolQ", "OpenBookQA"]
    olmes_suites = _load_legacy_suites(n=256)
    smol_task_items = {tk: load_frozen_items(tk, limit=256) for tk in ONLINE_6}

    model_id = "allenai/OLMo-2-0425-1B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = out_dir / "olmo2_1b_trajectory_vs_olmes.json"

    traj_rows = []
    for label, rev in revs:
        t0 = time.time()
        print(f"\n[olmo2_traj] Loading {model_id} @ {rev}...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=rev, torch_dtype=torch.bfloat16
        ).to(device)
        model.eval()

        # 1. Score SMOL Online-6 (batched by candidate for speed)
        per_task_smol = {}
        on6_pms, on6_accs = [], []
        on5_pms, on5_accs = [], []
        for tk in ONLINE_6:
            items = smol_task_items[tk]
            # Convert to legacy-suite format to reuse fast _score_suite? Or batched scoring directly:
            bs_items = [
                {"prompt": it.prompt, "cands": [it.gold, *it.distractors], "gold": 0}
                for it in items
            ]
            # Score with exact same raw log-prob scoring
            tk_pms, tk_accs = [], []
            with torch.no_grad():
                for b_it in bs_items:
                    p_ids = tok.encode(b_it["prompt"], add_special_tokens=True)
                    c_ids = [tok.encode(c, add_special_tokens=False) for c in b_it["cands"]]
                    x = torch.tensor([p_ids], device=device)
                    first_lp = F.log_softmax(model(input_ids=x, use_cache=False).logits[0, -1].float(), dim=-1)
                    lps = []
                    for ctok in c_ids:
                        if not ctok:
                            lps.append(-1e9)
                            continue
                        lp = float(first_lp[ctok[0]].item())
                        if len(ctok) > 1:
                            full = torch.tensor([p_ids + ctok], device=device)
                            fo = model(input_ids=full, use_cache=False).logits[0]
                            st = len(p_ids) - 1
                            for j in range(1, len(ctok)):
                                lp += float(F.log_softmax(fo[st + j].float(), dim=-1)[ctok[j]].item())
                        lps.append(lp)
                    m = max(lps)
                    exps = [math.exp(v - m) for v in lps]
                    tk_pms.append(exps[0] / sum(exps))
                    tk_accs.append(1.0 if lps[0] > max(lps[1:]) else 0.0)
            arr_pm = np.asarray(tk_pms, dtype=np.float64)
            arr_acc = np.asarray(tk_accs, dtype=np.float64)
            per_task_smol[tk] = {
                "n": len(arr_pm),
                "pm": round(float(arr_pm.mean()), 4),
                "pm_se": round(float(arr_pm.std(ddof=1) / math.sqrt(len(arr_pm))), 4),
                "acc": round(float(arr_acc.mean()), 4),
                "acc_se": round(float(arr_acc.std(ddof=1) / math.sqrt(len(arr_acc))), 4),
            }
            on6_pms.extend(tk_pms)
            on6_accs.extend(tk_accs)
            if tk in ONLINE_5_AUTHORED:
                on5_pms.extend(tk_pms)
                on5_accs.extend(tk_accs)

        # 2. Score OLMES 6 suites
        olmes_by_bench = {}
        for bname in olmes_6:
            olmes_by_bench[bname] = _score_suite(model, tok, olmes_suites[bname], ablated=False)

        # Stratified SE across suites (matching Table 4's stratified formula)
        a6_pm, a6_acc = np.asarray(on6_pms), np.asarray(on6_accs)
        a5_pm, a5_acc = np.asarray(on5_pms), np.asarray(on5_accs)
        on6_strat_se = math.sqrt(sum(per_task_smol[tk]["pm_se"] ** 2 for tk in ONLINE_6)) / len(ONLINE_6)
        on5_strat_se = math.sqrt(sum(per_task_smol[tk]["pm_se"] ** 2 for tk in ONLINE_5_AUTHORED)) / len(ONLINE_5_AUTHORED)

        olmes_raw_pm = float(np.mean([olmes_by_bench[b]["raw"]["pm"] for b in olmes_6]))
        olmes_raw_pm_se = math.sqrt(sum(olmes_by_bench[b]["raw"]["pm_se"] ** 2 for b in olmes_6)) / len(olmes_6)
        olmes_norm_acc = float(np.mean([olmes_by_bench[b]["byte_norm"]["acc"] for b in olmes_6]))
        olmes_norm_acc_se = math.sqrt(sum(olmes_by_bench[b]["byte_norm"]["acc_se"] ** 2 for b in olmes_6)) / len(olmes_6)

        row = {
            "tokens_label": label,
            "revision": rev,
            "online6": {
                "pm": round(float(a6_pm.mean()), 4),
                "pm_se_strat": round(on6_strat_se, 4),
                "acc": round(float(a6_acc.mean()), 4),
            },
            "online5_authored": {
                "pm": round(float(a5_pm.mean()), 4),
                "pm_se_strat": round(on5_strat_se, 4),
                "acc": round(float(a5_acc.mean()), 4),
            },
            "olmes": {
                "raw_pm": round(olmes_raw_pm, 4),
                "raw_pm_se_strat": round(olmes_raw_pm_se, 4),
                "norm_acc": round(olmes_norm_acc, 4),
                "norm_acc_se_strat": round(olmes_norm_acc_se, 4),
            },
            "per_task_smol": per_task_smol,
            "olmes_by_bench": olmes_by_bench,
        }
        traj_rows.append(row)
        print(
            f"[progress] olmo2_traj {label:5s}: On6={row['online6']['pm']*100:.2f}±{row['online6']['pm_se_strat']*100:.2f}% "
            f"| On5={row['online5_authored']['pm']*100:.2f}±{row['online5_authored']['pm_se_strat']*100:.2f}% "
            f"| OLMES_acc={olmes_norm_acc*100:.2f}±{olmes_norm_acc_se*100:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        out_path.write_text(json.dumps({"model": model_id, "trajectory": traj_rows}, indent=2) + "\n")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Compute summary gain-to-SE ratios (Table 4 definition: Delta / mean(strat_SE))
    def _ratio(vals, ses):
        return (vals[-1] - vals[0]) / statistics.mean(ses)

    summary = {
        "online6_ratio": round(_ratio([r["online6"]["pm"] for r in traj_rows], [r["online6"]["pm_se_strat"] for r in traj_rows]), 2),
        "online5_ratio": round(_ratio([r["online5_authored"]["pm"] for r in traj_rows], [r["online5_authored"]["pm_se_strat"] for r in traj_rows]), 2),
        "olmes_raw_pm_ratio": round(_ratio([r["olmes"]["raw_pm"] for r in traj_rows], [r["olmes"]["raw_pm_se_strat"] for r in traj_rows]), 2),
        "olmes_norm_acc_ratio": round(_ratio([r["olmes"]["norm_acc"] for r in traj_rows], [r["olmes"]["norm_acc_se_strat"] for r in traj_rows]), 2),
    }
    out_path.write_text(json.dumps({"model": model_id, "summary": summary, "trajectory": traj_rows}, indent=2) + "\n")
    print(f"[olmo2_traj] DONE Summary: {summary}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", default="all", choices=["all", "register_surprisal", "long_16k_32k", "olmo2_traj", "long_and_olmo2"])
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "paper_v2_256" / "diagnostics")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.part in ("all", "register_surprisal"):
        run_register_surprisal(args.out_dir, n_items=64)
    if args.part in ("all", "long_16k_32k", "long_and_olmo2"):
        run_long_16k_32k(args.out_dir, n_items=64)
    if args.part in ("all", "olmo2_traj", "long_and_olmo2"):
        run_olmo2_traj(args.out_dir)
    print(f"\n[DONE] run_spotlight_555.py completed in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
