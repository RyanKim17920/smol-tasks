"""Unified ICML-Accept GPU Evaluation Sweep for SMOL-TASKS.

Modes:
  1. models2026     : Evaluate 2026 base models (Qwen3.5-0.8B/2B/4B/9B-Base, OLMo-3-7B-Base)
                      on the full frozen N=256 (4,608-item) SMOL-TASKS suite.
  2. cot_ceiling    : Evaluate Qwen3-4B (CoT/thinking) on N=64 items/task across the 5
                      single-pass near-chance tasks (Spatial Frame + 3/4/6/8-Hop) to prove solvability.
  3. long128        : Long-context depth & retention at N=128 items/task (Short, 1K, 2K, 4K, 8K)
                      across SmolLM2-135M/360M, LFM2-350M, Qwen3-0.6B, Qwen3-1.7B.
  4. olmes_legacy   : Matched N=256 legacy leakage (raw + OLMES byte-length-normalized PM & Acc + SEs)
                      on Qwen3-0.6B & held-out SmolLM2-360M, PLUS Pythia-410M 6-checkpoint pretraining
                      trajectory comparing full 4,608-item SMOL-TASKS vs. OLMES cloze SNR.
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2_256_suite import (
    FastBatchedScorer,
    eval_task_fast,
    load_all_tasks,
)
from smol_tasks.filler import weave_clues_into_narrative
from smol_tasks.scoring import bootstrap_se as _bootstrap_se
from smol_tasks.types import TaskItem

CDIR = ROOT / "corpus/v1_authored/short"
OUT_ROOT = Path(os.environ.get("SMOL_OUT_DIR", str(ROOT / "results/paper_v2_256")))
DIAG_DIR = OUT_ROOT / "diagnostics"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
DIAG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. 2026 Base Models + 7B-9B Scaling (N=256, 4,608 items)
# ---------------------------------------------------------------------------
MODELS_2026 = [
    ("qwen3.5_0.8b", "Qwen/Qwen3.5-0.8B-Base", 32, True),
    ("qwen3.5_2b", "Qwen/Qwen3.5-2B-Base", 24, True),
    ("qwen3.5_4b", "Qwen/Qwen3.5-4B-Base", 16, True),
    ("olmo3_7b", "allenai/Olmo-3-1025-7B", 12, False),
    ("qwen3.5_9b", "Qwen/Qwen3.5-9B-Base", 8, True),
]


def _eval_one_model(
    tag: str, model_id: str, tasks: Dict[str, List[TaskItem]], trust: bool = False,
    out_path: Path | None = None, revision: str | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"  [RUN] {tag} ({model_id}" + (f" @{revision}" if revision else "") + ")...", flush=True)
    scorer = FastBatchedScorer(model_id, trust_remote_code=trust, revision=revision)
    results = [eval_task_fast(scorer, items) for _, items in tasks.items()]
    ov = {
        "prob_mass": float(np.mean([r["prob_mass"] for r in results])),
        "acc_choice": float(np.mean([r["acc_choice"] for r in results])),
        "acc_greedy": float(np.mean([r["acc_greedy"] for r in results])),
        "bpb_gold": float(np.mean([r["bpb_gold"] for r in results])),
        "n_tasks": len(results),
        "total_items": sum(r["n_items"] for r in results),
    }
    payload = {"model": model_id, "tag": tag, "revision": revision, "summary": {"overall": ov}, "results": results}
    if out_path is not None:
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"  [DONE] {tag:14s} | All-18={ov['prob_mass']*100:5.2f}%  Choice={ov['acc_choice']*100:5.2f}%  "
        f"Greedy={ov['acc_greedy']*100:5.2f}%  BPB={ov['bpb_gold']:.3f}  ({time.time()-t0:.1f}s)",
        flush=True,
    )
    del scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def run_models2026() -> None:
    tasks = load_all_tasks()
    for tag, mid, _bs, trust in MODELS_2026:
        out_path = OUT_ROOT / f"{tag}.json"
        if out_path.exists():
            print(f"[SKIP] {out_path} already exists", flush=True)
            continue
        try:
            _eval_one_model(tag, mid, tasks, trust=trust, out_path=out_path)
        except Exception as e:
            print(f"[WARN] {tag} ({mid}) failed: {e}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. CoT Solvability Ceiling on the 5 Hard Tasks (Spatial Frame + 3/4/6/8-Hop)
# ---------------------------------------------------------------------------
HARD_5 = [
    "spatial_frame",
    "multihop_3hop",
    "multihop_4hop",
    "multihop_6hop",
    "multihop_8hop",
]


@torch.inference_mode()
def run_cot_ceiling(n_per_task: int = 64, model_id: str = "Qwen/Qwen3-4B") -> None:
    out_path = DIAG_DIR / "cot_solvability_qwen3_4b.json"
    if out_path.exists():
        print(f"[SKIP] {out_path} already exists", flush=True)
        return
    t0 = time.time()
    print(f"[COT-CEILING] Loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda").eval()

    results: Dict[str, Any] = {}
    bs = 16
    for tk in HARD_5:
        rows = [json.loads(line) for line in open(CDIR / f"{tk}.jsonl") if line.strip()][:n_per_task]
        correct = []
        prompts = []
        for r in rows:
            cands = [r["gold"]] + list(r["distractors"])
            rng = random.Random(hash(r["item_id"]) & 0xFFFFFFFF)
            rng.shuffle(cands)
            opt_str = ", ".join(cands)
            user_msg = (
                f"Read the passage and determine the single exact completion from these candidates: [{opt_str}].\n\n"
                f"Passage: {r['prompt']} ___\n\n"
                f"Reason step by step, then end with 'Answer: <exact candidate>'."
            )
            msgs = [{"role": "user", "content": user_msg}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))

        for start in range(0, len(prompts), bs):
            batch_p = prompts[start : start + bs]
            batch_r = rows[start : start + bs]
            enc = tok(batch_p, return_tensors="pt", padding=True).to("cuda")
            gen = model.generate(
                **enc,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for gi, r in enumerate(batch_r):
                txt = tok.decode(gen[gi, prompt_len:], skip_special_tokens=True)
                # Extract final Answer: ... or last mentioned candidate
                m = re.findall(r"Answer:\s*([^\n.]+)", txt, flags=re.IGNORECASE)
                pred_span = m[-1].strip().lower() if m else txt[-120:].lower()
                gold_l = r["gold"].strip().lower()
                dists_l = [d.strip().lower() for d in r["distractors"]]
                # Check if gold appears and no distractor matches better
                ok = 1.0 if (gold_l in pred_span and not any(d in pred_span and d != gold_l for d in dists_l)) else 0.0
                correct.append(ok)

        acc = sum(correct) / len(correct)
        se = _bootstrap_se(correct)
        chance = sum(1.0 / (1 + len(r["distractors"])) for r in rows) / len(rows)
        results[tk] = {
            "n": len(rows),
            "chance": round(chance, 4),
            "cot_acc": round(acc, 4),
            "cot_acc_se": round(se, 4),
        }
        print(f"[COT {tk:18s}] chance={chance*100:4.1f}% cot_acc={acc*100:5.1f}% ± {se*100:4.1f}%", flush=True)

    out = {
        "model": model_id,
        "n_per_task": n_per_task,
        "elapsed_s": round(time.time() - t0, 1),
        "tasks": results,
    }
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[COT-CEILING] Saved {out_path} in {out['elapsed_s']}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3. Long-Context at N=128 (Short, 1K, 2K, 4K, 8K) across 5 models
# ---------------------------------------------------------------------------
LONG_TASKS = ["realistic_retrieval", "negation_retraction", "container_state", "reversal_curse"]
LONG_TIERS = [("short", 0), ("1k", 1024), ("2k", 2048), ("4k", 4096), ("8k", 8192)]
LONG_MODELS = [
    ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M", False),
    ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
    ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
    ("qwen3_1.7b", "Qwen/Qwen3-1.7B-Base", False),
]


def _ensure_filler_corpus() -> Path:
    p = ROOT / "data/natural_corpus.jsonl"
    if p.exists() and p.stat().st_size > 100_000:
        return p
    print("[LONG128] Fetching 2026 natural filler corpus...", flush=True)
    import subprocess
    import scripts.fetch_natural_corpus as _fnc_bundle  # noqa: F401 (for vast_bundle import closure)
    subprocess.run([sys.executable, str(ROOT / "scripts/fetch_natural_corpus.py")], check=True)
    return p


@torch.inference_mode()
def run_long128(n_per_task: int = 128) -> None:
    _ensure_filler_corpus()
    # Pre-weave deterministic items once so all 5 models see identical prompts
    woven_cache: Dict[Tuple[str, str], List[Tuple[str, str, List[str], float]]] = {}
    for tk in LONG_TASKS:
        raw_rows = [json.loads(line) for line in open(CDIR / f"{tk}.jsonl") if line.strip()][:n_per_task]
        for tier_name, tgt_toks in LONG_TIERS:
            entries = []
            for idx, r in enumerate(raw_rows):
                if tgt_toks == 0:
                    prompt = r["prompt"]
                    depth = 0.5
                else:
                    sents = [
                        s.strip()
                        for s in re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<=[.!?])\s+", r["prompt"].strip())
                        if s.strip()
                    ]
                    opening = sents[0] if len(sents) > 2 else ""
                    clues = sents[1:-1] if len(sents) > 2 else sents[:-1]
                    closing = sents[-1] if sents else r["prompt"]
                    prompt = weave_clues_into_narrative(
                        opening=opening,
                        clues=clues,
                        closing=closing,
                        target_tokens=tgt_toks,
                        rng=random.Random(42 + idx),
                        forbidden=[r["gold"]] + list(r["distractors"]),
                    )
                    pos = prompt.lower().find(r["gold"].strip().lower())
                    depth = (pos / max(1, len(prompt))) if pos >= 0 else 0.5
                entries.append((prompt, r["gold"], list(r["distractors"]), depth))
            woven_cache[(tk, tier_name)] = entries

    for tag, mid, trust in LONG_MODELS:
        out_path = DIAG_DIR / f"long_depth128_{tag}.json"
        if out_path.exists():
            print(f"[SKIP] {out_path} already exists", flush=True)
            continue
        t0 = time.time()
        print(f"[LONG128] Loading {tag} ({mid})...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(
            mid, torch_dtype=torch.bfloat16, trust_remote_code=trust
        ).to("cuda").eval()
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

        res_rows = []
        for tk in LONG_TASKS:
            for tier_name, _ in LONG_TIERS:
                entries = woven_cache[(tk, tier_name)]
                pms = []
                depths = []
                for prompt, gold, dists, depth in entries:
                    pids = bos + tok.encode(prompt, add_special_tokens=False)
                    # Prefill prompt once via KV cache (chunked if > 2048)
                    input_t = torch.tensor([pids], dtype=torch.long, device="cuda")
                    out_p = model(input_ids=input_t, use_cache=True)
                    pkv = out_p.past_key_values
                    last_lp = F.log_softmax(out_p.logits[0, -1].float(), dim=-1)

                    cands = [gold] + dists
                    lps = []
                    for c in cands:
                        cids = tok.encode(" " + c.lstrip(), add_special_tokens=False)
                        if not cids:
                            cids = tok.encode(c, add_special_tokens=False)
                        score = float(last_lp[cids[0]].item())
                        if len(cids) > 1:
                            # Score remaining tokens without mutating shared pkv (clone or full forward on short tail)
                            full_c = torch.tensor([pids + cids], dtype=torch.long, device="cuda")
                            logits_c = model(input_ids=full_c, use_cache=False).logits[0]
                            sl = logits_c[len(pids) - 1 : len(pids) - 1 + len(cids)].float()
                            lp_c = F.log_softmax(sl, dim=-1)
                            tgt = torch.tensor(cids, dtype=torch.long, device="cuda")
                            score = float(lp_c.gather(-1, tgt.unsqueeze(-1)).sum().item())
                        lps.append(score)
                    m = max(lps)
                    exps = [math.exp(x - m) for x in lps]
                    pm = exps[0] / sum(exps)
                    pms.append(pm)
                    depths.append(depth)
                    del out_p, pkv

                res_rows.append({
                    "task_name": tk,
                    "length_tier": tier_name,
                    "n_items": len(pms),
                    "prob_mass": round(sum(pms) / len(pms), 4),
                    "prob_mass_se": round(_bootstrap_se(pms), 4),
                    "per_item": [{"pm": round(p, 4), "depth": round(d, 4)} for p, d in zip(pms, depths)],
                })
                print(f"  [LONG128 {tag:12s} {tk:19s} {tier_name:5s}] PM={sum(pms)/len(pms)*100:5.1f}% ± {_bootstrap_se(pms)*100:4.1f}%", flush=True)

        out_path.write_text(json.dumps({
            "model": mid,
            "tag": tag,
            "n_per_task": n_per_task,
            "elapsed_s": round(time.time() - t0, 1),
            "results": res_rows,
        }, indent=2) + "\n")
        print(f"[LONG128] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. Matched N=256 OLMES-Normalized Legacy Leakage + Pythia-410M Trajectory
# ---------------------------------------------------------------------------
def _load_legacy_suites(n: int = 256) -> Dict[str, List[Tuple[str, str, List[str], int]]]:
    """Load 7 standard OLMES/cloze suites at matched N=256: (full_prompt, ablated_prompt, candidates, gold_idx)."""
    from datasets import load_dataset

    suites: Dict[str, List[Tuple[str, str, List[str], int]]] = {}

    # 1. BoolQ
    ds = load_dataset("google/boolq", split=f"validation[:{n}]")
    suites["BoolQ"] = [
        (f"Passage: {r['passage']}\nQuestion: {r['question']}?\nAnswer:",
         "Answer:",
         ["yes", "no"],
         0 if r["answer"] else 1)
        for r in ds
    ]
    # 2. PIQA
    ds = load_dataset("ybisk/piqa", split=f"validation[:{n}]", trust_remote_code=True)
    suites["PIQA"] = [
        (f"Goal: {r['goal']}\nSolution:",
         "Solution:",
         [r["sol1"], r["sol2"]],
         int(r["label"]))
        for r in ds
    ]
    # 3. ARC-Easy & 4. ARC-Challenge
    for split_name, cfg in [("ARC-Easy", "ARC-Easy"), ("ARC-Challenge", "ARC-Challenge")]:
        ds = load_dataset("allenai/ai2_arc", cfg, split=f"validation[:{n}]")
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] in labels and len(texts) == 4:
                items.append((f"Question: {r['question']}\nAnswer:", "Answer:", texts, labels.index(r["answerKey"])))
        suites[split_name] = items[:n]
    # 5. OpenBookQA
    ds = load_dataset("allenai/openbookqa", "main", split=f"validation[:{n}]")
    suites["OpenBookQA"] = [
        (f"Question: {r['question_stem']}\nAnswer:",
         "Answer:",
         r["choices"]["text"],
         r["choices"]["label"].index(r["answerKey"]))
        for r in ds if r["answerKey"] in r["choices"]["label"]
    ][:n]
    # 6. HellaSwag
    ds = load_dataset("Rowan/hellaswag", split=f"validation[:{n}]")
    suites["HellaSwag"] = [
        (f"{r['ctx']}",
         "",
         list(r["endings"]),
         int(r["label"]))
        for r in ds if str(r["label"]).isdigit()
    ][:n]
    # 7. WinoGrande
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split=f"validation[:{n}]")
    items_wg = []
    for r in ds:
        sent = r["sentence"]
        idx = sent.find("_")
        if idx >= 0:
            prefix = sent[:idx].rstrip()
            suffix = sent[idx + 1:]
            c1 = r["option1"] + suffix
            c2 = r["option2"] + suffix
            items_wg.append((prefix, "", [c1, c2], int(r["answer"]) - 1))
    suites["WinoGrande"] = items_wg[:n]
    return suites


@torch.inference_mode()
def _score_suite(
    model, tok, items: List[Tuple[str, str, List[str], int]], ablated: bool = False, bs: int = 32
) -> Dict[str, float]:
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    seqs = []
    for idx, (full_p, abl_p, cands, gidx) in enumerate(items):
        p = abl_p if ablated else full_p
        pids = bos + tok.encode(p, add_special_tokens=False)
        if not pids:
            pids = [tok.eos_token_id]
        for ci, c in enumerate(cands):
            cids = tok.encode(" " + c.lstrip(), add_special_tokens=False)
            if not cids:
                cids = tok.encode(c, add_special_tokens=False)
            seqs.append((idx, ci, pids + cids, len(pids), len(cids), max(1, len(c.encode("utf-8")))))

    raw_by_i: List[List[float]] = [[] for _ in items]
    norm_by_i: List[List[float]] = [[] for _ in items]
    for start in range(0, len(seqs), bs):
        chunk = seqs[start : start + bs]
        max_l = max(len(x[2]) for x in chunk)
        inp = torch.full((len(chunk), max_l), tok.pad_token_id, dtype=torch.long, device="cuda")
        att = torch.zeros((len(chunk), max_l), dtype=torch.long, device="cuda")
        for ri, (_, _, fids, _, _, _) in enumerate(chunk):
            inp[ri, : len(fids)] = torch.tensor(fids, dtype=torch.long, device="cuda")
            att[ri, : len(fids)] = 1
        logits = model(input_ids=inp, attention_mask=att).logits
        for ri, (ii, _, fids, plen, clen, nbytes) in enumerate(chunk):
            sl = logits[ri, plen - 1 : plen - 1 + clen].float()
            lp = F.log_softmax(sl, dim=-1)
            tgt = torch.tensor(fids[plen : plen + clen], dtype=torch.long, device="cuda")
            s = float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item())
            raw_by_i[ii].append(s)
            norm_by_i[ii].append(s / nbytes)

    def _agg(score_lists):
        pms, accs = [], []
        for idx, (_, _, _, gidx) in enumerate(items):
            lps = score_lists[idx]
            m = max(lps)
            exps = [math.exp(x - m) for x in lps]
            pms.append(exps[gidx] / sum(exps))
            others = [lps[j] for j in range(len(lps)) if j != gidx]
            accs.append(1.0 if lps[gidx] > max(others) else 0.0)
        return {
            "pm": round(sum(pms) / len(pms), 4),
            "pm_se": round(_bootstrap_se(pms), 4),
            "acc": round(sum(accs) / len(accs), 4),
            "acc_se": round(_bootstrap_se(accs), 4),
        }

    ch = sum(1.0 / len(it[2]) for it in items) / len(items)
    return {"n": len(items), "chance": round(ch, 4), "raw": _agg(raw_by_i), "byte_norm": _agg(norm_by_i)}


def run_olmes_and_legacy(n: int = 256) -> None:
    suites = _load_legacy_suites(n=n)

    # Part A: Matched N=256 raw + byte-length-normalized legacy leakage on Qwen3-0.6B & SmolLM2-360M
    leg_out = DIAG_DIR / "legacy_head_to_head_v2_256.json"
    if not leg_out.exists():
        report = {}
        for tag, mid in [("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base"), ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M")]:
            print(f"[LEGACY-256] Evaluating {tag}...", flush=True)
            tok = AutoTokenizer.from_pretrained(mid)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).to("cuda").eval()
            report[tag] = {}
            for bname, items in suites.items():
                full_r = _score_suite(model, tok, items, ablated=False)
                abl_r = _score_suite(model, tok, items, ablated=True)
                report[tag][bname] = {"full": full_r, "ablated": abl_r}
                print(
                    f"  [{tag:12s} {bname:13s}] raw_abl={abl_r['raw']['pm']*100:5.1f}% "
                    f"norm_abl={abl_r['byte_norm']['pm']*100:5.1f}% (ch={full_r['chance']*100:4.1f}%)",
                    flush=True,
                )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        leg_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[LEGACY-256] Saved {leg_out}", flush=True)

    # Part B: Pythia-410M 6-checkpoint public pretraining trajectory (full 4,608-item SMOL-TASKS vs OLMES)
    traj_out = DIAG_DIR / "pythia410m_olmes_vs_smol.json"
    if not traj_out.exists():
        steps = ["step1000", "step8000", "step16000", "step32000", "step64000", "step143000"]
        olmes_6 = ["PIQA", "HellaSwag", "ARC-Easy", "WinoGrande", "BoolQ", "OpenBookQA"]
        traj = []
        for rev in steps:
            print(f"[TRAJ Pythia-410M {rev}] Evaluating SMOL-TASKS (4,608) + OLMES (6x256)...", flush=True)
            tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision=rev)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            # Pythia uses float32 to avoid bf16 unscaled-logit quantization
            model = AutoModelForCausalLM.from_pretrained(
                "EleutherAI/pythia-410m", revision=rev, torch_dtype=torch.float32
            ).to("cuda").eval()
            olmes_res = {b: _score_suite(model, tok, suites[b], ablated=False) for b in olmes_6}
            del model
            gc.collect()
            torch.cuda.empty_cache()

            # Run full 4,608-item SMOL-TASKS via FastBatchedScorer
            tasks = load_all_tasks()
            smol_res = _eval_one_model(
                f"pythia410m_{rev}", "EleutherAI/pythia-410m", tasks, trust=False,
                out_path=None, revision=rev,
            )
            olmes_acc = sum(olmes_res[b]["byte_norm"]["acc"] for b in olmes_6) / len(olmes_6)
            olmes_se = math.sqrt(sum(olmes_res[b]["byte_norm"]["acc_se"] ** 2 for b in olmes_6)) / len(olmes_6)
            olmes_pm = sum(olmes_res[b]["byte_norm"]["pm"] for b in olmes_6) / len(olmes_6)
            smol_ov = smol_res["summary"]["overall"]
            smol_pm_se = math.sqrt(sum(r["prob_mass_se"] ** 2 for r in smol_res["results"])) / len(smol_res["results"])
            smol_ch_se = math.sqrt(sum(r["acc_choice_se"] ** 2 for r in smol_res["results"])) / len(smol_res["results"])
            traj.append({
                "revision": rev,
                "smol_pm": round(smol_ov["prob_mass"], 4),
                "smol_pm_se": round(smol_pm_se, 4),
                "smol_choice": round(smol_ov["acc_choice"], 4),
                "smol_choice_se": round(smol_ch_se, 4),
                "olmes_acc_norm": round(olmes_acc, 4),
                "olmes_acc_se": round(olmes_se, 4),
                "olmes_pm_norm": round(olmes_pm, 4),
                "olmes_by_bench": olmes_res,
            })
            print(
                f"  [{rev:10s}] SMOL PM={smol_ov['prob_mass']*100:5.2f}±{smol_pm_se*100:.2f}% | "
                f"OLMES acc_norm={olmes_acc*100:5.2f}±{olmes_se*100:.2f}%",
                flush=True,
            )
        traj_out.write_text(json.dumps({"model": "EleutherAI/pythia-410m", "trajectory": traj}, indent=2) + "\n")
        print(f"[TRAJ] Saved {traj_out}", flush=True)


def _ensure_corpus() -> None:
    if CDIR.exists() and len(list(CDIR.glob("*.jsonl"))) >= 18:
        return
    import shutil, subprocess
    tmp = ROOT / f"_corpus_clone_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    print("[SETUP] Fetching frozen N=256 corpus from GitHub...", flush=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/RyanKim17920/smol-tasks.git", str(tmp)],
        check=True,
    )
    CDIR.parent.mkdir(parents=True, exist_ok=True)
    if not (CDIR.exists() and len(list(CDIR.glob("*.jsonl"))) >= 18):
        shutil.copytree(tmp / "corpus/v1_authored/short", CDIR, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[SETUP] Ready: {len(list(CDIR.glob('*.jsonl')))} frozen JSONL files in {CDIR}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["models2026", "cot_ceiling", "long128", "olmes_legacy", "all"])
    args = ap.parse_args()
    _ensure_corpus()
    if args.mode in ("models2026", "all"):
        run_models2026()
    if args.mode in ("cot_ceiling", "all"):
        run_cot_ceiling()
    if args.mode in ("long128", "all"):
        run_long128()
    if args.mode in ("olmes_legacy", "all"):
        run_olmes_and_legacy()


if __name__ == "__main__":
    main()
