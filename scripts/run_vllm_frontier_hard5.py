"""
Fast vLLM Continuous-Batching Frontier Evaluation on the 5 Flat-at-Chance Tasks
(spatial_frame, multihop_3hop, multihop_4hop, multihop_6hop, multihop_8hop):
  1. Direct zero-format continuation (N=256/task) via batched vLLM `prompt_logprobs=1` (~15s/model).
  2. Non-truncated CoT thinking (N=64/task = 320 prompts in ONE continuous batch,
     max_tokens=8192, temperature=0.6, top_p=0.95) (~60-120s/model).
  3. Saves ALL wrong CoT items (full prompt, gold, distractors, pred, full response)
     to `<slug>_wrong_items.json` for manual forensic inspection.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIVE_FLAT = [
    "spatial_frame",
    "multihop_3hop",
    "multihop_4hop",
    "multihop_6hop",
    "multihop_8hop",
]


def ensure_frozen_corpus() -> None:
    short_dir = ROOT / "corpus" / "v1_authored" / "short"
    if short_dir.exists() and len(list(short_dir.glob("*.jsonl"))) >= 18:
        return
    from huggingface_hub import snapshot_download
    print("[setup] Downloading frozen short corpus from HF ryankim17920/smol-tasks...", flush=True)
    short_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="ryankim17920/smol-tasks",
        repo_type="dataset",
        allow_patterns=["short/*.jsonl"],
        local_dir=str(short_dir.parent),
    )


def load_items(task_name: str, limit: int = 256) -> List[Dict]:
    ensure_frozen_corpus()
    fp = ROOT / "corpus" / "v1_authored" / "short" / f"{task_name}.jsonl"
    out = []
    with open(fp, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            out.append(json.loads(line))
    return out


def eval_direct_vllm(llm, tok, task_list: List[str], n_direct: int = 256) -> Dict[str, Dict]:
    from vllm import SamplingParams

    # Build all (prompt + candidate) token sequences in one flat batch!
    flat_token_ids: List[List[int]] = []
    meta = []  # (tk, item_idx, cand_idx, prompt_len, cand_len)
    items_by_task = {tk: load_items(tk, limit=n_direct) for tk in task_list}

    for tk in task_list:
        for i, it in enumerate(items_by_task[tk]):
            p_ids = tok.encode(it["prompt"], add_special_tokens=True)
            cands = [it["gold"], *it["distractors"]]
            for ci, c in enumerate(cands):
                c_ids = tok.encode(c, add_special_tokens=False)
                if not c_ids:
                    c_ids = [tok.eos_token_id or 0]
                flat_token_ids.append(p_ids + c_ids)
                meta.append((tk, i, ci, len(p_ids), len(c_ids)))

    t0 = time.time()
    sp = SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0.0)
    outputs = llm.generate(
        prompts=[{"prompt_token_ids": tids} for tids in flat_token_ids],
        sampling_params=sp,
        use_tqdm=False,
    )
    print(f"  [Direct vLLM] Scored {len(flat_token_ids)} continuations in {time.time()-t0:.1f}s", flush=True)

    # Aggregate candidate log-probs per (tk, item_idx)
    scores_map: Dict[tuple, List[float]] = {}
    for out_obj, (tk, i, ci, p_len, c_len) in zip(outputs, meta):
        plp = out_obj.prompt_logprobs
        tids = out_obj.prompt_token_ids
        lp_sum = 0.0
        for pos in range(p_len, p_len + c_len):
            d_pos = plp[pos]
            tid = tids[pos]
            if d_pos is not None and tid in d_pos:
                val = d_pos[tid]
                lp_sum += float(val.logprob if hasattr(val, "logprob") else val)
            else:
                lp_sum += -50.0
        scores_map.setdefault((tk, i), []).append(lp_sum)

    res: Dict[str, Dict] = {}
    for tk in task_list:
        items = items_by_task[tk]
        pms, accs = [], []
        for i, it in enumerate(items):
            lps = scores_map[(tk, i)]
            m = max(lps)
            exps = [math.exp(v - m) for v in lps]
            pms.append(exps[0] / sum(exps))
            accs.append(1.0 if lps[0] == max(lps) else 0.0)
        ch = float(np.mean([1.0 / (1 + len(it["distractors"])) for it in items]))
        res[tk] = {
            "n": len(items),
            "chance": ch,
            "pm": float(np.mean(pms)),
            "pm_se": float(np.std(pms, ddof=1) / math.sqrt(len(pms))),
            "acc": float(np.mean(accs)),
            "acc_se": float(np.std(accs, ddof=1) / math.sqrt(len(accs))),
        }
        print(f"  [Direct] {tk}: PM={res[tk]['pm']*100:.1f}±{res[tk]['pm_se']*100:.1f}%, Acc={res[tk]['acc']*100:.1f}% (chance={ch*100:.1f}%)", flush=True)
    return res


def eval_cot_vllm(
    llm,
    tok,
    task_list: List[str],
    n_cot: int = 64,
    max_tokens: int = 24576,
    out_dir: Path | None = None,
    out_name: str = "",
    model_name: str = "",
    eff_max_model_len: int = 0,
    direct_res: Dict | None = None,
):
    from vllm import SamplingParams

    cot_res: Dict[str, Dict] = {}
    wrong_items: List[Dict] = []

    for task_idx, tk in enumerate(task_list, 1):
        items = load_items(tk, limit=n_cot)
        prompts: List[str] = []
        for it in items:
            cands = sorted([it["gold"].strip(), *(d.strip() for d in it["distractors"])])
            user_msg = (
                f"Read the passage carefully and determine the exact word or phrase that completes the final sentence.\n\n"
                f"Passage:\n{it['prompt']}\n\n"
                f"Possible completions: {', '.join(cands)}\n"
                f"Reason concisely step by step, then output your final answer on the last line as `FINAL: <choice>`."
            )
            messages = [{"role": "user", "content": user_msg}]
            try:
                txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            except TypeError:
                txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(txt)

        t0 = time.time()
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.6, top_p=0.95)
        outputs = llm.generate(prompts, sampling_params=sp, use_tqdm=True)
        elapsed = max(1e-3, time.time() - t0)

        rows: List[Dict] = []
        for i, (out_obj, it) in enumerate(zip(outputs, items)):
            reply = out_obj.outputs[0].text
            finish_reason = out_obj.outputs[0].finish_reason
            n_gen_toks = len(out_obj.outputs[0].token_ids)
            has_end = "</think>" in reply
            after_think = reply.split("</think>")[-1] if has_end else reply
            m_fin = [m.strip() for m in re.findall(r"FINAL:\s*([^\n\.]+)", after_think, flags=re.I) if "<" not in m]
            if m_fin:
                pred = m_fin[-1].strip("*` ").lower()
                parsed = True
            else:
                lines_nz = [ln.strip("*` ").lower() for ln in after_think.splitlines() if ln.strip()]
                pred = lines_nz[-1] if lines_nz else ""
                parsed = False
            gold_low = it["gold"].strip().lower()
            dist_lows = [d.strip().lower() for d in it["distractors"]]
            hit = (gold_low == pred) or (gold_low in pred and not any(d in pred for d in dist_lows))
            rows.append({
                "hit": hit,
                "parsed": parsed,
                "has_end": has_end,
                "finish_reason": finish_reason,
                "n_toks": n_gen_toks,
                "chance": 1.0 / (1 + len(dist_lows)),
            })
            if not hit:
                wrong_items.append({
                    "task": tk,
                    "item_id": i,
                    "prompt": it["prompt"],
                    "gold": gold_low,
                    "distractors": dist_lows,
                    "pred": pred[:120],
                    "has_end_think": has_end,
                    "finish_reason": finish_reason,
                    "n_gen_toks": n_gen_toks,
                    "after_think": after_think[-500:],
                    "think_tail": reply[-600:] if not has_end else "",
                })

        n = len(rows)
        acc = sum(1 for r in rows if r["hit"]) / n
        se = math.sqrt(acc * (1.0 - acc) / n)
        ch = float(np.mean([r["chance"] for r in rows]))
        fin_th = sum(1 for r in rows if r["has_end"])
        p_fin = sum(1 for r in rows if r["parsed"])
        toks_all = [r["n_toks"] for r in rows]
        toks_corr = [r["n_toks"] for r in rows if r["hit"]]
        n_stop = sum(1 for r in rows if r["finish_reason"] == "stop")
        n_trunc = sum(1 for r in rows if r["finish_reason"] == "length")
        corr_stop = sum(1 for r in rows if r["hit"] and r["finish_reason"] == "stop")
        mean_toks = float(np.mean(toks_all))
        med_toks = float(np.median(toks_all))
        p90_toks = float(np.percentile(toks_all, 90))
        max_toks = int(np.max(toks_all))
        tok_per_s = sum(toks_all) / elapsed
        cot_res[tk] = {
            "n": n,
            "chance": ch,
            "acc": acc,
            "acc_se": se,
            "finished_think": fin_th,
            "finished_stop": n_stop,
            "truncated": n_trunc,
            "acc_if_stop": (corr_stop / n_stop) if n_stop > 0 else 0.0,
            "parsed_final": p_fin,
            "mean_gen_toks": round(mean_toks, 1),
            "median_gen_toks": round(med_toks, 1),
            "p90_gen_toks": round(p90_toks, 1),
            "max_gen_toks": max_toks,
            "mean_toks_correct": round(float(np.mean(toks_corr)), 1) if toks_corr else 0.0,
            "token_counts": toks_all,
            "elapsed_s": round(elapsed, 1),
            "tok_per_s": round(tok_per_s, 1),
        }
        print(
            f"  [progress] {task_idx}/{len(task_list)} [CoT] {tk}: Acc={acc*100:.1f}±{se*100:.1f}% "
            f"(stop={n_stop}/{n}, trunc={n_trunc}/{n}, med={med_toks:.0f}, mean={mean_toks:.0f}, p90={p90_toks:.0f}, max={max_toks}) "
            f"tok/s={tok_per_s:.0f} ({elapsed:.1f}s)",
            flush=True,
        )
        if out_dir is not None and out_name:
            partial_payload = {
                "model": model_name,
                "tasks": list(cot_res.keys()),
                "eff_max_model_len": eff_max_model_len,
                "eff_max_tokens": max_tokens,
                "direct": direct_res or {},
                "cot": cot_res,
                "n_wrong": len(wrong_items),
            }
            (out_dir / f"{out_name}_vllm_hard5.json").write_text(json.dumps(partial_payload, indent=2) + "\n")
            (out_dir / f"{out_name}_wrong_items.json").write_text(json.dumps(wrong_items, indent=2) + "\n")
    return cot_res, wrong_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--out-name", type=str, required=True)
    parser.add_argument("--tasks", type=str, default=",".join(FIVE_FLAT))
    parser.add_argument("--n-direct", type=int, default=256)
    parser.add_argument("--n-cot", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=24576)
    parser.add_argument("--max-model-len", type=int, default=28672)
    parser.add_argument("--skip-direct", action="store_true")
    parser.add_argument("--out-dir", type=str, default="/workspace/results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]

    import torch
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    cfg_max = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "seq_length", None) or args.max_model_len
    eff_max_model_len = min(args.max_model_len, int(cfg_max))
    eff_max_tokens = min(args.max_tokens, max(2048, eff_max_model_len - 2048))

    print(
        f"\n=== [vLLM] Loading {args.model} (cfg_max={cfg_max}, eff_max_model_len={eff_max_model_len}, eff_max_tokens={eff_max_tokens}) ===",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        max_model_len=eff_max_model_len,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
    )

    direct_res = {} if args.skip_direct else eval_direct_vllm(llm, tok, task_list, n_direct=args.n_direct)
    cot_res, wrong_items = eval_cot_vllm(
        llm,
        tok,
        task_list,
        n_cot=args.n_cot,
        max_tokens=eff_max_tokens,
        out_dir=out_dir,
        out_name=args.out_name,
        model_name=args.model,
        eff_max_model_len=eff_max_model_len,
        direct_res=direct_res,
    )

    payload = {
        "model": args.model,
        "tasks": task_list,
        "eff_max_model_len": eff_max_model_len,
        "eff_max_tokens": eff_max_tokens,
        "direct": direct_res,
        "cot": cot_res,
        "n_wrong": len(wrong_items),
    }
    (out_dir / f"{args.out_name}_vllm_hard5.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / f"{args.out_name}_wrong_items.json").write_text(json.dumps(wrong_items, indent=2) + "\n")
    (out_dir / f"{args.out_name}_done.jsonl").write_text(json.dumps({"status": "ok", "model": args.model}) + "\n")
    print(f"=== [{args.out_name}] DONE! Saved {len(wrong_items)} wrong items for inspection ===", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
