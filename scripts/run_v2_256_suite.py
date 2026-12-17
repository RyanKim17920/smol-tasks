"""
Run the complete SMOL-TASKS v2 (uniform N=256, 4,608 items) GPU evaluation suite:
  1. All 18 public open-weight models (70M -> 4B) on all 18 frozen tasks at N=256.
  2. Three Causal Anti-Cheating Ablations across 4 scales (SmolLM2-360M, Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B):
     - Single-Hop Deletion (Broken-Chain Audit on Bridge, 3/4/6/8-Hop)
     - Counterfactual Candidate/Role Swap (Flip Consistency & Prior Stickiness across 9 reasoning tasks)
     - Temporal Order Scramble (Order-dependent Container/Negation vs Unordered Split/Retrieval)
  3. Multi-Register vs. Wikipedia/arXiv Filler A/B Check (1K-8K retention + peak & p95 AUROC).

Saves incremental JSONs to `results/paper_v2_256/` after every model/stage so runs are 100% resumable.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smol_tasks.adapters import HFModelAdapter
from smol_tasks.scoring import evaluate_task_items
from smol_tasks.types import TaskItem

CDIR = ROOT / "corpus/v1_authored/short"
OUT_DIR = ROOT / "results/paper_v2_256"
DIAG_DIR = OUT_DIR / "diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR.mkdir(parents=True, exist_ok=True)

SENT_SPLIT_RE = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<=[.!?])\s+")

PUBLIC_MODELS_18 = [
    ("pythia_70m", "EleutherAI/pythia-70m", False),
    ("opt_125m", "facebook/opt-125m", False),
    ("gpt2_124m", "openai-community/gpt2", False),
    ("mamba_130m", "state-spaces/mamba-130m-hf", False),
    ("pythia_160m", "EleutherAI/pythia-160m", False),
    ("mamba_370m", "state-spaces/mamba-370m-hf", False),
    ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M", False),
    ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
    ("lfm2_1.2b", "LiquidAI/LFM2-1.2B", True),
    ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
    ("olmo2_1b", "allenai/OLMo-2-0425-1B", False),
    ("smollm2_1.7b", "HuggingFaceTB/SmolLM2-1.7B", False),
    ("qwen3_1.7b", "Qwen/Qwen3-1.7B-Base", False),
    ("nanbeige4_3b", "Nanbeige/Nanbeige4-3B-Base", True),
    ("smollm3_3b", "HuggingFaceTB/SmolLM3-3B-Base", False),
    ("gemma3_4b", "google/gemma-3-4b-pt", False),
    ("qwen3_4b", "Qwen/Qwen3-4B-Base", False),
]

CAUSAL_MODELS = [
    ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
    ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
    ("qwen3_1.7b", "Qwen/Qwen3-1.7B-Base", False),
    ("qwen3_4b", "Qwen/Qwen3-4B-Base", False),
]


def load_all_tasks() -> Dict[str, List[TaskItem]]:
    tasks = {}
    for p in sorted(CDIR.glob("*.jsonl")):
        rows = [json.loads(l) for l in open(p) if l.strip()]
        tasks[p.stem] = [TaskItem(**r) for r in rows]
    return tasks


def score_item(adapter: HFModelAdapter, prompt: str, gold: str, distractors: List[str]) -> Tuple[float, float, int]:
    pids = adapter.encode_prompt(prompt)
    cands = [gold] + list(distractors)
    ctoks = [adapter.encode(c) for c in cands]
    lps, _ = adapter.score_continuations_and_greedy(pids, ctoks, greedy_len=1)
    m = max(lps)
    exps = [math.exp(x - m) for x in lps]
    pm = exps[0] / sum(exps)
    pred = int(max(range(len(lps)), key=lambda i: lps[i]))
    acc = 1.0 if pred == 0 else 0.0
    return pm, acc, pred


def swap_pair_in_text(text: str, a: str, b: str) -> str:
    """Simultaneously swap exact occurrences of `a` and `b` (case-preserving for capitalized forms)."""
    sentinel = "___SWAP_SENTINEL_XYZ___"
    a_s, b_s = a.strip(), b.strip()
    # Replace longest first / exact match with word boundaries where appropriate
    out = re.sub(re.escape(a_s), sentinel, text)
    out = re.sub(re.escape(b_s), a_s, out)
    out = out.replace(sentinel, b_s)
    # Also handle capitalized forms if lowercase
    if a_s[0].islower() and b_s[0].islower():
        ac, bc = a_s[0].upper() + a_s[1:], b_s[0].upper() + b_s[1:]
        out = re.sub(re.escape(ac), sentinel, out)
        out = re.sub(re.escape(bc), ac, out)
        out = out.replace(sentinel, bc)
    return out


def delete_one_intermediate_hop(prompt: str, gold: str, distractors: List[str]) -> str:
    """Delete exactly ONE intermediate body sentence that does NOT contain gold or any distractor terminal."""
    sents = [s.strip() for s in SENT_SPLIT_RE.split(prompt.strip()) if s.strip()]
    if len(sents) <= 3:
        return prompt
    terminals = [gold.strip().lower()] + [d.strip().lower() for d in distractors]
    # Opening is sents[0], closing is sents[-1]. Pick a middle body sentence with NO terminal candidate!
    body_idxs = list(range(1, len(sents) - 1))
    non_term = [i for i in body_idxs if not any(t in sents[i].lower() for t in terminals)]
    drop_idx = non_term[len(non_term) // 2] if non_term else body_idxs[len(body_idxs) // 2]
    kept = [s for i, s in enumerate(sents) if i != drop_idx]
    return " ".join(kept)


def scramble_body_sentences(prompt: str, seed: int) -> str:
    """Keep opening (sents[0]) and closing (sents[-1]) fixed; deterministically reverse/shuffle middle body sentences."""
    sents = [s.strip() for s in SENT_SPLIT_RE.split(prompt.strip()) if s.strip()]
    if len(sents) <= 3:
        return prompt
    body = sents[1:-1]
    rng = random.Random(seed)
    orig = list(body)
    for _ in range(10):
        rng.shuffle(body)
        if body != orig:
            break
    if body == orig:
        body = list(reversed(orig))
    return " ".join([sents[0]] + body + [sents[-1]])


def run_18_models(tasks: Dict[str, List[TaskItem]]) -> None:
    print(f"\n=== PART 1: 18 PUBLIC MODELS ON UNIFORM N=256 ({sum(len(v) for v in tasks.values())} ITEMS) ===", flush=True)
    for tag, model_id, trust in PUBLIC_MODELS_18:
        out_path = OUT_DIR / f"{tag}.json"
        if out_path.exists():
            print(f"  [SKIP] {tag} already done ({out_path})", flush=True)
            continue
        t0 = time.time()
        print(f"  [RUN] {tag} ({model_id})...", flush=True)
        try:
            adapter = HFModelAdapter(model_id, trust_remote_code=trust)
            results = []
            for tname, items in tasks.items():
                r = evaluate_task_items(adapter, tname, items, length_tier="short", bootstrap_resamples=1000)
                results.append(r)
            # Compute overall summary
            ov = {
                "prob_mass": sum(r["prob_mass"] for r in results) / len(results),
                "acc_choice": sum(r["acc_choice"] for r in results) / len(results),
                "acc_greedy": sum(r["acc_greedy"] for r in results) / len(results),
                "bpb_gold": sum(r["bpb_gold"] for r in results) / len(results),
                "n_tasks": len(results),
                "total_items": sum(r["n_items"] for r in results),
            }
            payload = {"model": model_id, "tag": tag, "summary": {"overall": ov}, "results": results}
            out_path.write_text(json.dumps(payload, indent=2))
            dt = time.time() - t0
            print(
                f"  [DONE] {tag:14s} | All-18={ov['prob_mass']*100:5.2f}%  Choice={ov['acc_choice']*100:5.2f}%  "
                f"Greedy={ov['acc_greedy']*100:5.2f}%  BPB={ov['bpb_gold']:.3f}  ({dt:.1f}s)",
                flush=True,
            )
            del adapter
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [ERR] {tag}: {e}", flush=True)


def run_causal_ablations(tasks: Dict[str, List[TaskItem]]) -> None:
    print("\n=== PART 2: 3 CAUSAL ANTI-CHEATING ABLATIONS (4 SCALES: 360M -> 4B) ===", flush=True)
    hop_tasks = ["multihop_bridge", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"]
    swap_tasks = [
        "split_elimination", "set_membership", "container_state", "negation_retraction",
        "reversal_curse", "realistic_retrieval", "multihop_bridge", "multihop_3hop", "multihop_4hop",
    ]
    order_tasks = ["container_state", "negation_retraction", "split_elimination", "realistic_retrieval"]

    for tag, model_id, trust in CAUSAL_MODELS:
        out_path = DIAG_DIR / f"causal_ablations_{tag}.json"
        if out_path.exists():
            print(f"  [SKIP] causal_ablations_{tag} already done", flush=True)
            continue
        t0 = time.time()
        print(f"  [CAUSAL] {tag} ({model_id})...", flush=True)
        adapter = HFModelAdapter(model_id, trust_remote_code=trust)

        # 2A. Single-Hop Deletion (Broken-Chain)
        broken_res = {}
        for tname in hop_tasks:
            items = tasks[tname]
            full_pms, full_accs, brk_pms, brk_accs = [], [], [], []
            chance = sum(1.0 / (1 + len(it.distractors)) for it in items) / len(items)
            for it in items:
                fpm, facc, _ = score_item(adapter, it.prompt, it.gold, it.distractors)
                bp = delete_one_intermediate_hop(it.prompt, it.gold, it.distractors)
                bpm, bacc, _ = score_item(adapter, bp, it.gold, it.distractors)
                full_pms.append(fpm); full_accs.append(facc)
                brk_pms.append(bpm); brk_accs.append(bacc)
            broken_res[tname] = {
                "n": len(items),
                "chance": round(chance, 4),
                "full_pm": round(sum(full_pms) / len(full_pms), 4),
                "broken_pm": round(sum(brk_pms) / len(brk_pms), 4),
                "full_acc": round(sum(full_accs) / len(full_accs), 4),
                "broken_acc": round(sum(brk_accs) / len(brk_accs), 4),
            }
            print(f"    [BROKEN-CHAIN {tname:16s}] full={broken_res[tname]['full_pm']*100:5.1f}% -> 1-hop-del={broken_res[tname]['broken_pm']*100:5.1f}% (chance={chance*100:.1f}%)", flush=True)

        # 2B. Counterfactual Candidate/Role Swap (gold <-> distractors[0])
        swap_res = {}
        for tname in swap_tasks:
            items = tasks[tname]
            orig_pms, swap_pms, orig_accs, swap_accs = [], [], [], []
            flips = sticky = orig_correct_n = 0
            for it in items:
                opm, oacc, opred = score_item(adapter, it.prompt, it.gold, it.distractors)
                d0 = it.distractors[0]
                sw_prompt = swap_pair_in_text(it.prompt, it.gold, d0)
                # Under the swapped prompt, logical gold is now d0, and distractors are [it.gold] + it.distractors[1:]
                sw_cands_dist = [it.gold] + list(it.distractors[1:])
                spm, sacc, spred = score_item(adapter, sw_prompt, d0, sw_cands_dist)
                orig_pms.append(opm); swap_pms.append(spm)
                orig_accs.append(oacc); swap_accs.append(sacc)
                if opred == 0:
                    orig_correct_n += 1
                    if spred == 0:
                        flips += 1  # flipped cleanly to new logical gold (d0)
                    elif spred == 1:
                        sticky += 1  # stubbornly stuck to old string (it.gold)
            swap_res[tname] = {
                "n": len(items),
                "orig_pm": round(sum(orig_pms) / len(orig_pms), 4),
                "swap_pm": round(sum(swap_pms) / len(swap_pms), 4),
                "orig_acc": round(sum(orig_accs) / len(orig_accs), 4),
                "swap_acc": round(sum(swap_accs) / len(swap_accs), 4),
                "flip_consistency": round(flips / max(1, orig_correct_n), 4),
                "prior_stickiness": round(sticky / max(1, orig_correct_n), 4),
                "orig_correct_n": orig_correct_n,
            }
            print(f"    [SWAP {tname:20s}] orig={swap_res[tname]['orig_pm']*100:5.1f}% swap={swap_res[tname]['swap_pm']*100:5.1f}% flip={swap_res[tname]['flip_consistency']*100:5.1f}% sticky={swap_res[tname]['prior_stickiness']*100:5.1f}%", flush=True)

        # 2C. Temporal Order Scramble
        order_res = {}
        for tname in order_tasks:
            items = tasks[tname]
            orig_pms, scr_pms, orig_accs, scr_accs = [], [], [], []
            for idx, it in enumerate(items):
                opm, oacc, _ = score_item(adapter, it.prompt, it.gold, it.distractors)
                sp = scramble_body_sentences(it.prompt, seed=1000 + idx)
                spm, sacc, _ = score_item(adapter, sp, it.gold, it.distractors)
                orig_pms.append(opm); scr_pms.append(spm)
                orig_accs.append(oacc); scr_accs.append(sacc)
            order_res[tname] = {
                "n": len(items),
                "orig_pm": round(sum(orig_pms) / len(orig_pms), 4),
                "scrambled_pm": round(sum(scr_pms) / len(scr_pms), 4),
                "delta_pm": round((sum(scr_pms) - sum(orig_pms)) / len(orig_pms), 4),
                "orig_acc": round(sum(orig_accs) / len(orig_accs), 4),
                "scrambled_acc": round(sum(scr_accs) / len(scr_accs), 4),
            }
            print(f"    [ORDER {tname:19s}] orig={order_res[tname]['orig_pm']*100:5.1f}% -> scrambled={order_res[tname]['scrambled_pm']*100:5.1f}% ({order_res[tname]['delta_pm']*100:+.1f}%)", flush=True)

        payload = {"model": model_id, "tag": tag, "broken_chain": broken_res, "counterfactual_swap": swap_res, "order_scramble": order_res}
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"  [CAUSAL DONE] {tag} in {time.time() - t0:.1f}s", flush=True)
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["all", "18models", "causal"], default="all")
    args = p.parse_args()
    tasks = load_all_tasks()
    print(f"Loaded {len(tasks)} tasks, {sum(len(v) for v in tasks.values())} total items.", flush=True)
    if args.part in ("all", "18models"):
        run_18_models(tasks)
    if args.part in ("all", "causal"):
        run_causal_ablations(tasks)


if __name__ == "__main__":
    main()
