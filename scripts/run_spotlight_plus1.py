"""
ICML Spotlight +1 Diagnostic Sweep (`run_spotlight_plus1.py`):
  1. `surprisal_multitok`: Multi-tokenizer (SmolLM2-360M, Qwen3-0.6B-Base, LFM2-350M),
     multi-task (realistic_retrieval, split_elimination), multi-length (1K, 4K) surprisal-spike
     and blind-detector audit (N=64 items per cell), reporting Peak-NLL AUROC, Window-Mean-NLL
     AUROC, and P95-NLL AUROC vs RULER passkey and RULER KV.
  2. `pythia_online5`: Pythia-410M 6-checkpoint trajectory on Online-6 (N=1,536) and
     Online-5 Authored (N=1,280, excluding Physical Affordance), with per-task breakdowns
     and exact independent & paired-item SNR.
  3. `ref_paired_se`: Exact paired-item SEs, z-scores, two-sided p-values, and 10,000-resample
     paired bootstrap 95% CIs for Modern 2026 Dense minus Classic Pre-LN at 65M (20 TPP) and
     150M (20, 30, 40 TPP) on the frozen 4,608-item v2 corpus.
"""
from __future__ import annotations

import argparse
import json
import math
import re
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

ALL_18 = [
    "realistic_retrieval", "physical_affordance", "analogical_transfer",
    "container_state", "reversal_curse", "split_elimination",
    "negation_retraction", "conditional_modus", "transitive_order",
    "number_pattern", "rule_induction", "set_membership",
    "spatial_frame", "multihop_bridge",
    "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop",
]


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
    """Exact Mann-Whitney U AUROC (no sklearn dependency)."""
    if not pos or not neg:
        return 0.5
    p_arr = np.asarray(pos, dtype=np.float64)
    n_arr = np.asarray(neg, dtype=np.float64)
    # Vectorized pairwise comparison via sorting
    combined = np.concatenate([p_arr, n_arr])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average rank
    sorted_vals = combined[order]
    n_tot = len(combined)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(p_arr)
    n_neg = len(n_arr)
    rank_sum_pos = float(ranks[:n_pos].sum())
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, float]:
    """Paired difference stats for a - b (e.g., modern - vanilla)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_diff = float(diff.mean())
    se_diff = float(diff.std(ddof=1) / math.sqrt(n))
    z = mean_diff / se_diff if se_diff > 0 else 0.0
    p_two_sided = float(math.erfc(abs(z) / math.sqrt(2.0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta": mean_diff,
        "paired_se": se_diff,
        "z": float(z),
        "p_two_sided": p_two_sided,
        "boot_ci95_lo": float(ci_lo),
        "boot_ci95_hi": float(ci_hi),
    }


def _token_nlls_fast(model, ids: List[int], device: torch.device) -> np.ndarray:
    """Single-pass per-token NLLs (len = len(ids) - 1) in bf16 with fp32 loss."""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=x, use_cache=False).logits[0, :-1].float()
        targets = x[0, 1:]
        nlls = F.cross_entropy(logits, targets, reduction="none")
    return nlls.cpu().numpy()


def run_surprisal_multitok(out_dir: Path, n_items: int = 64) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from surprisal_filler_data import FILLER_DOCS

    filler_docs = [t.strip() for t in FILLER_DOCS if len(t.strip()) >= 200]
    assert len(filler_docs) >= 100, f"Need >=100 filler docs, got {len(filler_docs)}"
    print(f"[surprisal_multitok] Loaded {len(filler_docs)} distinct archive filler paragraphs", flush=True)

    models = [
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
        ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ]
    tasks = ["realistic_retrieval", "split_elimination"]
    lengths = [
        ("1k", 10, 5),   # 10 archive docs (~1K tokens), insert at doc 5
        ("4k", 36, 18),  # 36 archive docs (~4K tokens), insert at doc 18
    ]

    task_items = {tk: load_frozen_items(tk, limit=n_items) for tk in tasks}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = out_dir / "surprisal_multitok_audit.json"

    all_results: Dict[str, object] = {
        "n_items": n_items,
        "tasks": tasks,
        "lengths": [lt for lt, _, _ in lengths],
        "models": {},
    }

    for tag, model_id, trust in models:
        t_m0 = time.time()
        print(f"\n[surprisal_multitok] Loading {tag} ({model_id})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=trust
        ).to(device)
        model.eval()

        sep = "\n\n---\n\n"
        sep_ids = tok.encode(sep, add_special_tokens=False)
        bos_ids = [tok.bos_token_id] if tok.bos_token_id is not None else []

        # Pre-tokenize filler docs once per tokenizer for speed
        filler_tok = [tok.encode(d, add_special_tokens=False) for d in filler_docs]

        model_cells: Dict[str, Dict] = {}
        for tk in tasks:
            items = task_items[tk]
            for lt_name, n_fill, ins_pos in lengths:
                t0 = time.time()
                total_toks = 0
                filler_max, filler_mean, filler_p95 = [], [], []
                cond_stats = {
                    c: {"max": [], "mean": [], "p95": []}
                    for c in ("smol", "ruler_pk", "ruler_kv")
                }

                for idx, it in enumerate(items):
                    base_toks = [
                        filler_tok[(idx * 7 + j) % len(filler_tok)]
                        for j in range(n_fill)
                    ]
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
                        "smol": clue_para,
                        "ruler_pk": passkey,
                        "ruler_kv": ruler_kv,
                    }

                    for cname, ctext in cond_texts.items():
                        ctok = tok.encode(ctext, add_special_tokens=False)
                        doc_toks = base_toks[:ins_pos] + [ctok] + base_toks[ins_pos:]
                        # Build flat token sequence & exact span boundaries
                        seq = list(bos_ids)
                        spans: List[Tuple[int, int]] = []
                        for j, dt in enumerate(doc_toks):
                            if j > 0:
                                seq.extend(sep_ids)
                            s_start = len(seq)
                            seq.extend(dt)
                            s_end = len(seq)
                            spans.append((s_start, s_end))
                        # NLL[k] corresponds to predicting seq[k+1]
                        nlls = _token_nlls_fast(model, seq, device)
                        total_toks += len(seq)

                        for j, (s0, s1) in enumerate(spans):
                            # Predict tokens inside span (skipping position 0 if no BOS)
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
                            elif cname == "smol":
                                # Collect filler stats once per item (from smol sequence)
                                filler_max.append(s_max)
                                filler_mean.append(s_mean)
                                filler_p95.append(s_p95)

                    if (idx + 1) % 32 == 0 or (idx + 1) == len(items):
                        dt = max(1e-6, time.time() - t0)
                        print(
                            f"[progress] surprisal {tag} {tk} @{lt_name} "
                            f"{idx+1}/{len(items)} tok/s={total_toks/dt:.0f}",
                            flush=True,
                        )

                def _agg(vals: List[float]) -> Tuple[float, float]:
                    a = np.asarray(vals, dtype=np.float64)
                    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a)))

                f_max_m, f_max_se = _agg(filler_max)
                f_mean_m, f_mean_se = _agg(filler_mean)
                f_p95_m, f_p95_se = _agg(filler_p95)

                cell = {
                    "n_items": len(items),
                    "n_filler_docs": n_fill,
                    "avg_seq_tokens": round(total_toks / (len(items) * 3), 1),
                    "filler": {
                        "max_mean": round(f_max_m, 4),
                        "max_se": round(f_max_se, 4),
                        "mean_mean": round(f_mean_m, 4),
                        "mean_se": round(f_mean_se, 4),
                        "p95_mean": round(f_p95_m, 4),
                        "p95_se": round(f_p95_se, 4),
                    },
                }
                for cname in ("smol", "ruler_pk", "ruler_kv"):
                    c_max_m, c_max_se = _agg(cond_stats[cname]["max"])
                    c_mean_m, c_mean_se = _agg(cond_stats[cname]["mean"])
                    c_p95_m, c_p95_se = _agg(cond_stats[cname]["p95"])
                    cell[cname] = {
                        "max_mean": round(c_max_m, 4),
                        "max_se": round(c_max_se, 4),
                        "mean_mean": round(c_mean_m, 4),
                        "mean_se": round(c_mean_se, 4),
                        "p95_mean": round(c_p95_m, 4),
                        "p95_se": round(c_p95_se, 4),
                        "delta_max": round(c_max_m - f_max_m, 4),
                        "delta_mean": round(c_mean_m - f_mean_m, 4),
                        "auroc_max": round(compute_auroc(cond_stats[cname]["max"], filler_max), 4),
                        "auroc_mean": round(compute_auroc(cond_stats[cname]["mean"], filler_mean), 4),
                        "auroc_p95": round(compute_auroc(cond_stats[cname]["p95"], filler_p95), 4),
                    }
                key = f"{tk}__{lt_name}"
                model_cells[key] = cell
                print(
                    f"  -> {tag} {key}: SMOL auroc(max/mean/p95)="
                    f"{cell['smol']['auroc_max']:.3f}/{cell['smol']['auroc_mean']:.3f}/{cell['smol']['auroc_p95']:.3f} "
                    f"| RULER-PK={cell['ruler_pk']['auroc_max']:.3f}/{cell['ruler_pk']['auroc_mean']:.3f}/{cell['ruler_pk']['auroc_p95']:.3f} "
                    f"| RULER-KV={cell['ruler_kv']['auroc_max']:.3f}/{cell['ruler_kv']['auroc_mean']:.3f}/{cell['ruler_kv']['auroc_p95']:.3f}",
                    flush=True,
                )

        all_results["models"][tag] = {
            "model_id": model_id,
            "vocab_size": int(tok.vocab_size),
            "cells": model_cells,
        }
        out_path.write_text(json.dumps(all_results, indent=2) + "\n")
        print(f"[surprisal_multitok] Saved incremental {out_path} ({time.time()-t_m0:.1f}s)", flush=True)
        del model
        torch.cuda.empty_cache()


def run_pythia_online5(out_dir: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revs = ["step1000", "step8000", "step16000", "step32000", "step64000", "step143000"]
    task_items = {tk: load_frozen_items(tk, limit=256) for tk in ONLINE_6}
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_rev_item_pms: Dict[str, Dict[str, np.ndarray]] = {}
    rows = []
    out_path = out_dir / "pythia410m_online5_authored.json"

    for rev in revs:
        t0 = time.time()
        print(f"[pythia_online5] Pythia-410M @ {rev} (N=1536, per-task)...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            "EleutherAI/pythia-410m", revision=rev, torch_dtype=torch.float32
        ).to(device)
        model.eval()

        per_task_res = {}
        per_rev_item_pms[rev] = {}
        all6_pms, all6_accs, all6_bpbs = [], [], []
        auth5_pms, auth5_accs, auth5_bpbs = [], [], []
        total_toks = 0

        with torch.no_grad():
            for tk in ONLINE_6:
                tk_pms, tk_accs, tk_bpbs = [], [], []
                for it in task_items[tk]:
                    cands = [it.gold, *it.distractors]
                    p_ids = tok.encode(it.prompt, add_special_tokens=True)
                    c_ids = [tok.encode(c, add_special_tokens=False) for c in cands]
                    x = torch.tensor([p_ids], device=device)
                    total_toks += len(p_ids)
                    first_lp = F.log_softmax(model(input_ids=x, use_cache=False).logits[0, -1].float(), dim=-1)
                    lps = []
                    for ctok in c_ids:
                        if not ctok:
                            lps.append(-1e9)
                            continue
                        lp = float(first_lp[ctok[0]].item())
                        if len(ctok) > 1:
                            full = torch.tensor([p_ids + ctok], device=device)
                            total_toks += len(p_ids) + len(ctok)
                            fo = model(input_ids=full, use_cache=False).logits[0]
                            start = len(p_ids) - 1
                            for j, tid in enumerate(ctok):
                                if j == 0:
                                    continue
                                lp += float(F.log_softmax(fo[start + j].float(), dim=-1)[tid].item())
                        lps.append(lp)
                    m = max(lps)
                    exps = [math.exp(v - m) for v in lps]
                    pm = exps[0] / sum(exps)
                    acc = 1.0 if lps[0] == max(lps) else 0.0
                    bpb = (-lps[0] / math.log(2.0)) / max(1, len(it.gold.encode("utf-8")))
                    tk_pms.append(pm)
                    tk_accs.append(acc)
                    tk_bpbs.append(bpb)

                arr_pm = np.asarray(tk_pms, dtype=np.float64)
                arr_acc = np.asarray(tk_accs, dtype=np.float64)
                per_rev_item_pms[rev][tk] = arr_pm
                per_task_res[tk] = {
                    "n": len(arr_pm),
                    "pm": float(arr_pm.mean()),
                    "pm_se": float(arr_pm.std(ddof=1) / math.sqrt(len(arr_pm))),
                    "acc": float(arr_acc.mean()),
                    "acc_se": float(arr_acc.std(ddof=1) / math.sqrt(len(arr_acc))),
                    "bpb": float(np.mean(tk_bpbs)),
                }
                all6_pms.extend(tk_pms)
                all6_accs.extend(tk_accs)
                all6_bpbs.extend(tk_bpbs)
                if tk in ONLINE_5_AUTHORED:
                    auth5_pms.extend(tk_pms)
                    auth5_accs.extend(tk_accs)
                    auth5_bpbs.extend(tk_bpbs)

        a6_pm = np.asarray(all6_pms, dtype=np.float64)
        a6_acc = np.asarray(all6_accs, dtype=np.float64)
        a5_pm = np.asarray(auth5_pms, dtype=np.float64)
        a5_acc = np.asarray(auth5_accs, dtype=np.float64)
        row = {
            "revision": rev,
            "online6": {
                "n": len(a6_pm),
                "pm": float(a6_pm.mean()),
                "pm_se": float(a6_pm.std(ddof=1) / math.sqrt(len(a6_pm))),
                "acc": float(a6_acc.mean()),
                "acc_se": float(a6_acc.std(ddof=1) / math.sqrt(len(a6_acc))),
                "bpb": float(np.mean(all6_bpbs)),
            },
            "online5_authored": {
                "n": len(a5_pm),
                "pm": float(a5_pm.mean()),
                "pm_se": float(a5_pm.std(ddof=1) / math.sqrt(len(a5_pm))),
                "acc": float(a5_acc.mean()),
                "acc_se": float(a5_acc.std(ddof=1) / math.sqrt(len(a5_acc))),
                "bpb": float(np.mean(auth5_bpbs)),
            },
            "per_task": per_task_res,
        }
        rows.append(row)
        dt = max(1e-6, time.time() - t0)
        print(
            f"[progress] pythia_online5 {rev}: Online6={row['online6']['pm']*100:.2f}±{row['online6']['pm_se']*100:.2f}% "
            f"| Online5(authored)={row['online5_authored']['pm']*100:.2f}±{row['online5_authored']['pm_se']*100:.2f}% "
            f"({dt:.1f}s, tok/s={total_toks/dt:.0f})",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Compute independent and paired-item SNR (step143000 - step1000)
    def _snr_block(task_subset: List[str]) -> Dict[str, object]:
        s_start = np.concatenate([per_rev_item_pms["step1000"][tk] for tk in task_subset])
        s_end = np.concatenate([per_rev_item_pms["step143000"][tk] for tk in task_subset])
        se_start = float(s_start.std(ddof=1) / math.sqrt(len(s_start)))
        se_end = float(s_end.std(ddof=1) / math.sqrt(len(s_end)))
        indep_se = math.sqrt(se_start ** 2 + se_end ** 2)
        delta = float(s_end.mean() - s_start.mean())
        ps = paired_stats(s_end, s_start)
        return {
            "n": int(len(s_start)),
            "start_pm": float(s_start.mean()),
            "end_pm": float(s_end.mean()),
            "delta": delta,
            "indep_se": indep_se,
            "indep_snr": delta / indep_se if indep_se > 0 else 0.0,
            "paired_se": ps["paired_se"],
            "paired_snr": ps["z"],
            "p_two_sided": ps["p_two_sided"],
            "boot_ci95_lo": ps["boot_ci95_lo"],
            "boot_ci95_hi": ps["boot_ci95_hi"],
        }

    out = {
        "model": "EleutherAI/pythia-410m",
        "online6_tasks": ONLINE_6,
        "online5_authored_tasks": ONLINE_5_AUTHORED,
        "trajectory": rows,
        "snr_step143k_vs_1k": {
            "online6": _snr_block(ONLINE_6),
            "online5_authored": _snr_block(ONLINE_5_AUTHORED),
            "per_task": {tk: _snr_block([tk]) for tk in ONLINE_6},
        },
    }
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    s6 = out["snr_step143k_vs_1k"]["online6"]
    s5 = out["snr_step143k_vs_1k"]["online5_authored"]
    print(
        f"[pythia_online5] Saved {out_path}\n"
        f"  Online-6 (N=1536): delta=+{s6['delta']*100:.2f} pp, indep SNR={s6['indep_snr']:.2f} sigma, paired SNR={s6['paired_snr']:.2f} sigma\n"
        f"  Online-5 Authored (N=1280, excl. PhysAff): delta=+{s5['delta']*100:.2f} pp, indep SNR={s5['indep_snr']:.2f} sigma, paired SNR={s5['paired_snr']:.2f} sigma",
        flush=True,
    )


def run_ref_paired_se(out_dir: Path) -> None:
    import tiktoken
    from huggingface_hub import hf_hub_download
    from train_ref_baseline import ModelCfg, RefLM, RefLMAdapter

    enc = tiktoken.get_encoding("gpt2")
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
    all_task_items = {tk: load_frozen_items(tk, limit=256) for tk in ALL_18}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_ckpt_pm: Dict[str, Dict[str, np.ndarray]] = {}
    per_ckpt_acc: Dict[str, Dict[str, np.ndarray]] = {}
    summaries: Dict[str, Dict[str, float]] = {}

    for name, repo_file in ckpts:
        t0 = time.time()
        print(f"[ref_paired_se] Scoring {name} ({repo_file}) on 4,608 frozen items...", flush=True)
        local_pt = hf_hub_download(repo_id="ryankim17920/modern2026-ref-baselines", filename=repo_file)
        ckpt = torch.load(local_pt, map_location="cpu", weights_only=False)
        cfg = ModelCfg(**ckpt["cfg"])
        model = RefLM(cfg).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        adapter = RefLMAdapter(model, enc, device=device)

        per_ckpt_pm[name] = {}
        per_ckpt_acc[name] = {}
        max_len = cfg.seq_len
        # Pre-flatten all (task, item_idx, cand_idx, seq, p_len, cand_ids) for batched bf16 scoring
        flat_jobs = []
        for tk in ALL_18:
            for i_idx, it in enumerate(all_task_items[tk]):
                cands = [it.gold, *it.distractors]
                p_ids = enc.encode(it.prompt, allowed_special="all")[-(max_len - 16):]
                for c_idx, c in enumerate(cands):
                    c_ids = enc.encode(c, allowed_special="all")
                    seq = (p_ids + c_ids)[:-1]
                    flat_jobs.append((tk, i_idx, c_idx, seq, len(p_ids), c_ids))

        # Sort by sequence length to minimize padding waste (batch_size=128 -> ~25x faster)
        order = sorted(range(len(flat_jobs)), key=lambda k: len(flat_jobs[k][3]))
        lps_map: Dict[Tuple[str, int, int], float] = {}
        bs = 128
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for start in range(0, len(order), bs):
                batch_idx = order[start : start + bs]
                seqs = [flat_jobs[k][3] for k in batch_idx]
                max_l = max(len(s) for s in seqs)
                x = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
                for b_i, s in enumerate(seqs):
                    x[b_i, : len(s)] = torch.tensor(s, dtype=torch.long)
                logits, _ = model(x)
                for b_i, k in enumerate(batch_idx):
                    tk, i_idx, c_idx, _, p_len, c_ids = flat_jobs[k]
                    sub_logits = logits[b_i, p_len - 1 : p_len - 1 + len(c_ids)].float()
                    lp = F.log_softmax(sub_logits, dim=-1)
                    tot = float(sum(lp[j, tid].item() for j, tid in enumerate(c_ids)))
                    lps_map[(tk, i_idx, c_idx)] = tot

        for tk in ALL_18:
            pms, accs = [], []
            for i_idx, it in enumerate(all_task_items[tk]):
                n_cands = 1 + len(it.distractors)
                lps = [lps_map[(tk, i_idx, c_idx)] for c_idx in range(n_cands)]
                m = max(lps)
                exps = [math.exp(v - m) for v in lps]
                pms.append(exps[0] / sum(exps))
                accs.append(1.0 if lps[0] == max(lps) else 0.0)
            per_ckpt_pm[name][tk] = np.asarray(pms, dtype=np.float64)
            per_ckpt_acc[name][tk] = np.asarray(accs, dtype=np.float64)

        all18_pm = float(np.concatenate([per_ckpt_pm[name][tk] for tk in ALL_18]).mean())
        on6_pm = float(np.concatenate([per_ckpt_pm[name][tk] for tk in ONLINE_6]).mean())
        on5_pm = float(np.concatenate([per_ckpt_pm[name][tk] for tk in ONLINE_5_AUTHORED]).mean())
        summaries[name] = {
            "all18_pm": all18_pm,
            "online6_pm": on6_pm,
            "online5_authored_pm": on5_pm,
            "final_val_nll": ckpt.get("summary", {}).get("final_val_nll"),
        }
        print(
            f"[progress] ref_paired_se {name}: All18={all18_pm*100:.2f}%, "
            f"Online6={on6_pm*100:.2f}%, Online5={on5_pm*100:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del adapter, model, ckpt
        torch.cuda.empty_cache()

    pairs = [
        ("65m_20tpp", "ref65m_modern2026_20tpp", "ref65m_vanilla2017_20tpp"),
        ("150m_20tpp", "ref150m_modern2026_20tpp", "ref150m_vanilla2017_20tpp"),
        ("150m_30tpp", "ref150m_modern2026_30tpp", "ref150m_vanilla2017_30tpp"),
        ("150m_40tpp", "ref150m_modern2026_40tpp", "ref150m_vanilla2017_40tpp"),
    ]
    pair_results = {}
    for label, mod_name, van_name in pairs:
        a18_m = np.concatenate([per_ckpt_pm[mod_name][tk] for tk in ALL_18])
        a18_v = np.concatenate([per_ckpt_pm[van_name][tk] for tk in ALL_18])
        a18_acc_m = np.concatenate([per_ckpt_acc[mod_name][tk] for tk in ALL_18])
        a18_acc_v = np.concatenate([per_ckpt_acc[van_name][tk] for tk in ALL_18])
        on6_m = np.concatenate([per_ckpt_pm[mod_name][tk] for tk in ONLINE_6])
        on6_v = np.concatenate([per_ckpt_pm[van_name][tk] for tk in ONLINE_6])
        on5_m = np.concatenate([per_ckpt_pm[mod_name][tk] for tk in ONLINE_5_AUTHORED])
        on5_v = np.concatenate([per_ckpt_pm[van_name][tk] for tk in ONLINE_5_AUTHORED])

        pair_results[label] = {
            "modern": mod_name,
            "vanilla": van_name,
            "all18_pm": paired_stats(a18_m, a18_v),
            "all18_acc": paired_stats(a18_acc_m, a18_acc_v),
            "online6_pm": paired_stats(on6_m, on6_v),
            "online5_authored_pm": paired_stats(on5_m, on5_v),
        }
        p18 = pair_results[label]["all18_pm"]
        p6 = pair_results[label]["online6_pm"]
        print(
            f"  [PAIRED {label}] All-18 PM: {p18['delta']*100:+.2f} ± {p18['paired_se']*100:.2f} pp (z={p18['z']:.2f}, p={p18['p_two_sided']:.2e}) | "
            f"Online-6 PM: {p6['delta']*100:+.2f} ± {p6['paired_se']*100:.2f} pp (z={p6['z']:.2f}, p={p6['p_two_sided']:.2e})",
            flush=True,
        )

    out = {
        "summaries": summaries,
        "paired_comparisons": pair_results,
    }
    out_path = out_dir / "ref_baselines_v2_paired_se.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[ref_paired_se] Saved {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", default="all", choices=["all", "surprisal_multitok", "pythia_online5", "ref_paired_se"])
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "paper_v2_256" / "diagnostics")
    p.add_argument("--n-surprisal", type=int, default=64)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.part in ("all", "surprisal_multitok"):
        run_surprisal_multitok(args.out_dir, n_items=args.n_surprisal)
    if args.part in ("all", "pythia_online5"):
        run_pythia_online5(args.out_dir)
    if args.part in ("all", "ref_paired_se"):
        run_ref_paired_se(args.out_dir)
    print(f"\n[DONE] run_spotlight_plus1.py completed in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
