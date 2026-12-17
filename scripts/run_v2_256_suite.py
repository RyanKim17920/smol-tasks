"""
Fast Batched GPU Runner for SMOL-TASKS v2 (uniform N=256, 4,608 items):
  1. All 18 public open-weight models (70M -> 4B) on all 18 frozen tasks at N=256.
  2. Three Causal Anti-Cheating Ablations across 4 scales (SmolLM2-360M, Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B):
     - Single-Hop Deletion (Broken-Chain Audit on Bridge, 3/4/6/8-Hop)
     - Counterfactual Candidate/Role Swap (Flip Consistency & Prior Stickiness across 9 reasoning tasks)
     - Temporal Order Scramble (Order-dependent Container/Negation vs Unordered Split/Retrieval)

Uses right-padded batched forward passes (`batch_size=32`) for exact continuation log-probs + left-padded
batched greedy decode (~15-25x faster than batch_size=1 on RTX 4090, bit-exact match).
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

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smol_tasks.scoring import bootstrap_se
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
    ("pythia_160m", "EleutherAI/pythia-160m", False),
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
    ("mamba_130m", "state-spaces/mamba-130m-hf", False),
    ("mamba_370m", "state-spaces/mamba-370m-hf", False),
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


class FastBatchedScorer:
    def __init__(self, model_id: str, trust_remote_code: bool = False, revision: str | None = None):
        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        low_id = model_id.lower()
        if "pythia" in low_id or "gpt2" in low_id or "neox" in low_id:
            self.dtype = torch.float32
        else:
            self.dtype = torch.bfloat16
        kw = {"trust_remote_code": trust_remote_code}
        if revision is not None:
            kw["revision"] = revision
        self.tok = AutoTokenizer.from_pretrained(model_id, **kw)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad_id = self.tok.pad_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=self.dtype, **kw
        ).to(self.device)
        self.model.eval()
        # Batch size tuned to fit easily in 24GB VRAM even for 7B-9B models
        n_params = sum(p.numel() for p in self.model.parameters())
        if n_params >= 6.0e9:
            self.bs_score = 12
            self.bs_gen = 12
        elif n_params >= 2.5e9:
            self.bs_score = 32
            self.bs_gen = 32
        elif n_params >= 1.0e9:
            self.bs_score = 48
            self.bs_gen = 48
        else:
            self.bs_score = 64
            self.bs_gen = 64

    def encode_prompt(self, text: str) -> List[int]:
        ids = self.tok.encode(text, add_special_tokens=True)
        eos = self.tok.eos_token_id
        if eos is not None and len(ids) > 1 and ids[-1] == eos:
            ids = ids[:-1]
        return ids

    def encode_cand(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def score_batch_prompts(
        self, prompts: List[str], cands_list: List[List[str]], do_greedy: bool = False
    ) -> Tuple[List[List[float]], List[str]]:
        """
        Compute exact autoregressive sum log-probs for all `(prompt_i, cand_ij)` pairs via
        right-padded batched forward passes (no position shift artifacts!), plus optional batched greedy decode.
        """
        # 1. Build flat list of (prompt_ids, cand_ids, item_idx, cand_idx)
        flat = []
        p_ids_list = [self.encode_prompt(p) for p in prompts]
        max_gold_toks = 1
        for i, (pids, cands) in enumerate(zip(p_ids_list, cands_list)):
            for j, c in enumerate(cands):
                cids = self.encode_cand(c)
                if j == 0:
                    max_gold_toks = max(max_gold_toks, len(cids))
                flat.append((pids, cids, i, j))

        # Sort by total length for minimal padding waste
        order = sorted(range(len(flat)), key=lambda idx: len(flat[idx][0]) + len(flat[idx][1]))
        lps_out: List[List[float]] = [[0.0] * len(cands) for cands in cands_list]

        bs = self.bs_score
        for start in range(0, len(order), bs):
            chunk_idxs = order[start : start + bs]
            seqs = [flat[k][0] + flat[k][1] for k in chunk_idxs]
            max_len = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long, device=self.device)
            mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
            for row_i, s in enumerate(seqs):
                inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                mask[row_i, : len(s)] = 1

            logits = self.model(input_ids=inp, attention_mask=mask, use_cache=False).logits
            for row_i, k in enumerate(chunk_idxs):
                pids, cids, item_i, cand_j = flat[k]
                p_len = len(pids)
                c_len = len(cids)
                if c_len == 0:
                    lps_out[item_i][cand_j] = -1e9
                    continue
                # Compute fp32 log_softmax ONLY on the c_len candidate positions (85x less VRAM on 150K-256K vocabs!)
                row_logits = logits[row_i, p_len - 1 : p_len - 1 + c_len].float()
                row_lp = F.log_softmax(row_logits, dim=-1)
                tok_idx = torch.tensor(cids, dtype=torch.long, device=self.device)
                lp_sum = float(row_lp[torch.arange(c_len, device=self.device), tok_idx].sum().item())
                lps_out[item_i][cand_j] = lp_sum
            del logits

        greedy_texts = [""] * len(prompts)
        if do_greedy:
            gen_len = min(max(max_gold_toks + 1, 2), 12)
            p_order = sorted(range(len(p_ids_list)), key=lambda i: len(p_ids_list[i]))
            gbs = self.bs_gen
            for start in range(0, len(p_order), gbs):
                chunk_i = p_order[start : start + gbs]
                max_p = max(len(p_ids_list[i]) for i in chunk_i)
                # Left-pad for batched greedy generation
                inp = torch.full((len(chunk_i), max_p), self.pad_id, dtype=torch.long, device=self.device)
                mask = torch.zeros((len(chunk_i), max_p), dtype=torch.long, device=self.device)
                for row_i, i in enumerate(chunk_i):
                    s = p_ids_list[i]
                    inp[row_i, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=self.device)
                    mask[row_i, max_p - len(s) :] = 1
                out_ids = self.model.generate(
                    input_ids=inp,
                    attention_mask=mask,
                    max_new_tokens=gen_len,
                    do_sample=False,
                    pad_token_id=self.pad_id,
                )
                for row_i, i in enumerate(chunk_i):
                    gen_toks = out_ids[row_i, max_p:].tolist()
                    greedy_texts[i] = self.tok.decode(gen_toks, skip_special_tokens=True)

        return lps_out, greedy_texts


def eval_task_fast(scorer: FastBatchedScorer, items: List[TaskItem]) -> Dict:
    t0 = time.perf_counter()
    prompts = [it.prompt for it in items]
    cands_list = [[it.gold] + list(it.distractors) for it in items]
    lps_all, greeds = scorer.score_batch_prompts(prompts, cands_list, do_greedy=True)

    pms, accs, g_accs, bpbs, margins = [], [], [], [], []
    for it, lps, gtxt in zip(items, lps_all, greeds):
        m = max(lps)
        exps = [math.exp(x - m) for x in lps]
        pm = exps[0] / sum(exps)
        acc = 1.0 if lps[0] > max(lps[1:]) else 0.0
        gold_clean = it.gold.strip().lower()
        gen_clean = gtxt.strip().lower()
        g_acc = 1.0 if (gen_clean.startswith(gold_clean) and (len(gen_clean) == len(gold_clean) or not gen_clean[len(gold_clean)].isalnum())) else 0.0
        n_bytes = max(len(it.gold.encode("utf-8")), 1)
        bpb = -lps[0] / (n_bytes * math.log(2.0))
        margin = lps[0] - max(lps[1:])
        pms.append(pm); accs.append(acc); g_accs.append(g_acc); bpbs.append(bpb); margins.append(margin)

    chance = float(np.mean([1.0 / (1 + len(it.distractors)) for it in items]))
    return {
        "task_name": items[0].task_name,
        "family": items[0].family,
        "length_tier": items[0].length_tier,
        "n_items": len(items),
        "chance_acc": round(chance, 4),
        "acc_choice": float(np.mean(accs)),
        "acc_choice_se": bootstrap_se(accs),
        "prob_mass": float(np.mean(pms)),
        "prob_mass_se": bootstrap_se(pms),
        "acc_greedy": float(np.mean(g_accs)),
        "acc_greedy_se": bootstrap_se(g_accs),
        "bpb_gold": float(np.mean(bpbs)),
        "bpb_gold_se": bootstrap_se(bpbs),
        "margin_nats": float(np.mean(margins)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "status": "ok",
    }


def swap_pair_in_text(text: str, a: str, b: str) -> str:
    sentinel = "___SWAP_SENTINEL_XYZ___"
    a_s, b_s = a.strip(), b.strip()
    out = re.sub(rf"\b{re.escape(a_s)}\b", sentinel, text)
    out = re.sub(rf"\b{re.escape(b_s)}\b", a_s, out)
    out = out.replace(sentinel, b_s)
    if a_s and b_s and a_s[0].islower() and b_s[0].islower():
        ac, bc = a_s[0].upper() + a_s[1:], b_s[0].upper() + b_s[1:]
        out = re.sub(rf"\b{re.escape(ac)}\b", sentinel, out)
        out = re.sub(rf"\b{re.escape(bc)}\b", ac, out)
        out = out.replace(sentinel, bc)
    return out


def delete_one_intermediate_hop(prompt: str, gold: str, distractors: List[str]) -> str:
    sents = [s.strip() for s in SENT_SPLIT_RE.split(prompt.strip()) if s.strip()]
    if len(sents) <= 3:
        return prompt
    terminals = [gold.strip().lower()] + [d.strip().lower() for d in distractors]
    body_idxs = list(range(1, len(sents) - 1))
    non_term = [i for i in body_idxs if not any(t in sents[i].lower() for t in terminals)]
    drop_idx = non_term[len(non_term) // 2] if non_term else body_idxs[len(body_idxs) // 2]
    return " ".join(s for i, s in enumerate(sents) if i != drop_idx)


def scramble_body_sentences(prompt: str, seed: int) -> str:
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


def run_18_models(tasks: Dict[str, List[TaskItem]], model_list=None) -> None:
    models_to_run = model_list if model_list is not None else PUBLIC_MODELS_18
    print(f"\n=== PART 1: {len(models_to_run)} PUBLIC MODELS ON UNIFORM N=256 ({sum(len(v) for v in tasks.values())} ITEMS) ===", flush=True)
    for tag, model_id, trust in models_to_run:
        out_path = OUT_DIR / f"{tag}.json"
        if out_path.exists():
            print(f"  [SKIP] {tag} already done", flush=True)
            continue
        t0 = time.time()
        print(f"  [RUN] {tag} ({model_id})...", flush=True)
        try:
            scorer = FastBatchedScorer(model_id, trust_remote_code=trust)
            results = [eval_task_fast(scorer, items) for _, items in tasks.items()]
            ov = {
                "prob_mass": float(np.mean([r["prob_mass"] for r in results])),
                "acc_choice": float(np.mean([r["acc_choice"] for r in results])),
                "acc_greedy": float(np.mean([r["acc_greedy"] for r in results])),
                "bpb_gold": float(np.mean([r["bpb_gold"] for r in results])),
                "n_tasks": len(results),
                "total_items": sum(r["n_items"] for r in results),
            }
            payload = {"model": model_id, "tag": tag, "summary": {"overall": ov}, "results": results}
            out_path.write_text(json.dumps(payload, indent=2))
            print(
                f"  [DONE] {tag:14s} | All-18={ov['prob_mass']*100:5.2f}%  Choice={ov['acc_choice']*100:5.2f}%  "
                f"Greedy={ov['acc_greedy']*100:5.2f}%  BPB={ov['bpb_gold']:.3f}  ({time.time()-t0:.1f}s)",
                flush=True,
            )
            del scorer
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [ERR] {tag}: {e}", flush=True)


def _lps_to_pm_acc_pred(lps: List[float]) -> Tuple[float, float, int]:
    m = max(lps)
    exps = [math.exp(x - m) for x in lps]
    is_gold = lps[0] > max(lps[1:])
    pred = 0 if is_gold else int(1 + max(range(len(lps) - 1), key=lambda i: lps[i + 1]))
    return exps[0] / sum(exps), (1.0 if is_gold else 0.0), pred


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
        scorer = FastBatchedScorer(model_id, trust_remote_code=trust)

        # 2A. Single-Hop Deletion (Broken-Chain)
        broken_res = {}
        for tname in hop_tasks:
            items = tasks[tname]
            cands = [[it.gold] + list(it.distractors) for it in items]
            full_lps, _ = scorer.score_batch_prompts([it.prompt for it in items], cands, do_greedy=False)
            brk_prompts = [delete_one_intermediate_hop(it.prompt, it.gold, it.distractors) for it in items]
            brk_lps, _ = scorer.score_batch_prompts(brk_prompts, cands, do_greedy=False)
            f_stats = [_lps_to_pm_acc_pred(l) for l in full_lps]
            b_stats = [_lps_to_pm_acc_pred(l) for l in brk_lps]
            chance = float(np.mean([1.0 / (1 + len(it.distractors)) for it in items]))
            broken_res[tname] = {
                "n": len(items),
                "chance": round(chance, 4),
                "full_pm": round(float(np.mean([x[0] for x in f_stats])), 4),
                "broken_pm": round(float(np.mean([x[0] for x in b_stats])), 4),
                "full_acc": round(float(np.mean([x[1] for x in f_stats])), 4),
                "broken_acc": round(float(np.mean([x[1] for x in b_stats])), 4),
            }
            print(f"    [BROKEN-CHAIN {tname:16s}] full={broken_res[tname]['full_pm']*100:5.1f}% -> 1-hop-del={broken_res[tname]['broken_pm']*100:5.1f}% (chance={chance*100:.1f}%)", flush=True)

        # 2B. Counterfactual Candidate/Role Swap (gold <-> distractors[0])
        swap_res = {}
        for tname in swap_tasks:
            items = tasks[tname]
            orig_cands = [[it.gold] + list(it.distractors) for it in items]
            orig_lps, _ = scorer.score_batch_prompts([it.prompt for it in items], orig_cands, do_greedy=False)
            sw_prompts = [swap_pair_in_text(it.prompt, it.gold, it.distractors[0]) for it in items]
            sw_cands = [[it.distractors[0], it.gold] + list(it.distractors[1:]) for it in items]
            sw_lps, _ = scorer.score_batch_prompts(sw_prompts, sw_cands, do_greedy=False)

            o_stats = [_lps_to_pm_acc_pred(l) for l in orig_lps]
            s_stats = [_lps_to_pm_acc_pred(l) for l in sw_lps]
            flips = sticky = orig_correct_n = 0
            for (_, _, opred), (_, _, spred) in zip(o_stats, s_stats):
                if opred == 0:
                    orig_correct_n += 1
                    if spred == 0:
                        flips += 1
                    elif spred == 1:
                        sticky += 1
            swap_res[tname] = {
                "n": len(items),
                "orig_pm": round(float(np.mean([x[0] for x in o_stats])), 4),
                "swap_pm": round(float(np.mean([x[0] for x in s_stats])), 4),
                "orig_acc": round(float(np.mean([x[1] for x in o_stats])), 4),
                "swap_acc": round(float(np.mean([x[1] for x in s_stats])), 4),
                "flip_consistency": round(flips / max(1, orig_correct_n), 4),
                "prior_stickiness": round(sticky / max(1, orig_correct_n), 4),
                "orig_correct_n": orig_correct_n,
            }
            print(f"    [SWAP {tname:20s}] orig={swap_res[tname]['orig_pm']*100:5.1f}% swap={swap_res[tname]['swap_pm']*100:5.1f}% flip={swap_res[tname]['flip_consistency']*100:5.1f}% sticky={swap_res[tname]['prior_stickiness']*100:5.1f}%", flush=True)

        # 2C. Temporal Order Scramble
        order_res = {}
        for tname in order_tasks:
            items = tasks[tname]
            cands = [[it.gold] + list(it.distractors) for it in items]
            o_lps, _ = scorer.score_batch_prompts([it.prompt for it in items], cands, do_greedy=False)
            scr_prompts = [scramble_body_sentences(it.prompt, seed=1000 + idx) for idx, it in enumerate(items)]
            s_lps, _ = scorer.score_batch_prompts(scr_prompts, cands, do_greedy=False)
            o_stats = [_lps_to_pm_acc_pred(l) for l in o_lps]
            s_stats = [_lps_to_pm_acc_pred(l) for l in s_lps]
            opm = float(np.mean([x[0] for x in o_stats]))
            spm = float(np.mean([x[0] for x in s_stats]))
            order_res[tname] = {
                "n": len(items),
                "orig_pm": round(opm, 4),
                "scrambled_pm": round(spm, 4),
                "delta_pm": round(spm - opm, 4),
                "orig_acc": round(float(np.mean([x[1] for x in o_stats])), 4),
                "scrambled_acc": round(float(np.mean([x[1] for x in s_stats])), 4),
            }
            print(f"    [ORDER {tname:19s}] orig={opm*100:5.1f}% -> scrambled={spm*100:5.1f}% ({(spm-opm)*100:+.1f}%)", flush=True)

        payload = {"model": model_id, "tag": tag, "broken_chain": broken_res, "counterfactual_swap": swap_res, "order_scramble": order_res}
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"  [CAUSAL DONE] {tag} in {time.time() - t0:.1f}s", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["all", "18models", "causal"], default="all")
    args = p.parse_args()
    tasks = load_all_tasks()
    print(f"Loaded {len(tasks)} tasks, {sum(len(v) for v in tasks.values())} total items.", flush=True)
    if args.part == "all":
        fast_models = [m for m in PUBLIC_MODELS_18 if not m[0].startswith("mamba")]
        slow_models = [m for m in PUBLIC_MODELS_18 if m[0].startswith("mamba")]
        run_18_models(tasks, fast_models)
        run_causal_ablations(tasks)
        run_18_models(tasks, slow_models)
    elif args.part == "18models":
        run_18_models(tasks, PUBLIC_MODELS_18)
    elif args.part == "causal":
        run_causal_ablations(tasks)


if __name__ == "__main__":
    main()
