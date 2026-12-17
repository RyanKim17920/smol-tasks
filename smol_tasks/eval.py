"""
One-Command CLI Evaluator for SMOL-TASKS (`python -m smol_tasks.eval`).

Example:
  python -m smol_tasks.eval \
      --model HuggingFaceTB/SmolLM2-135M \
      --lengths short,1k,4k \
      --tasks all \
      --n-short 256 --n-long 128 --n-extreme 128 \
      --drop-on-fail \
      --out results/smollm2_135m.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import re
import time
from typing import Dict, List

from .adapters import HFModelAdapter, ScaleLMAdapter
from .filler import weave_clues_into_narrative
from .scoring import evaluate_task_items
from .tasks import TASK_REGISTRY, TIER_PRESETS, list_tasks
from .types import DEFAULT_EXTREME_N, DEFAULT_LONG_N, DEFAULT_SHORT_N, LENGTH_TIERS, TaskItem


def _weave_frozen_short_to_length(items: List[TaskItem], length_tier: str, seed: int) -> List[TaskItem]:
    """Deterministically weave frozen non-templated short passages into domain-matched filler for 1K..4M."""
    target_tok = LENGTH_TIERS[length_tier]
    out: List[TaskItem] = []
    n_items = max(1, len(items))
    for idx, it in enumerate(items):
        rng = random.Random(seed + it.item_id * 131 + target_tok)
        # Split on sentence boundaries while keeping the incomplete final sentence as `closing`
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", it.prompt.strip()) if s.strip()]
        if len(sents) >= 3:
            opening, clues, closing = sents[0], sents[1:-1], sents[-1]
        elif len(sents) == 2:
            opening, clues, closing = sents[0], [], sents[1]
        else:
            opening, clues, closing = "", [], it.prompt
        forbidden = [it.gold.strip(), *(d.strip() for d in it.distractors)]
        woven = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tok,
            rng=rng,
            forbidden=forbidden,
            domain=it.metadata.get("domain"),
            item_idx=idx,
            n_items=n_items,
        )
        out.append(dataclasses.replace(it, length_tier=length_tier, prompt=woven))
    return out


def _compute_autoscore_summary(results: List[Dict]) -> Dict:
    ok = [r for r in results if r["status"] == "ok" and r["family"] != "context_ppl"]
    if not ok:
        return {}
    by_len: Dict[str, List[Dict]] = {}
    by_fam: Dict[str, List[Dict]] = {}
    for r in ok:
        by_len.setdefault(r["length_tier"], []).append(r)
        by_fam.setdefault(r["family"], []).append(r)

    def _agg(rows: List[Dict]) -> Dict:
        n = len(rows)
        return {
            "n_evals": n,
            "prob_mass": round(sum(r["prob_mass"] for r in rows) / n, 4),
            "acc_choice": round(sum(r["acc_choice"] for r in rows) / n, 4),
            "acc_greedy": round(sum(r["acc_greedy"] for r in rows) / n, 4),
            "bpb_gold": round(sum(r["bpb_gold"] for r in rows) / n, 4),
        }

    return {
        "overall": _agg(ok),
        "by_length": {k: _agg(v) for k, v in by_len.items()},
        "by_family": {k: _agg(v) for k, v in by_fam.items()},
    }


def _default_n_for_length(length_tier: str, n_short: int, n_long: int, n_extreme: int) -> int:
    tok = LENGTH_TIERS[length_tier]
    if tok == 0:
        return n_short
    if tok <= 16384:
        return n_long
    return n_extreme


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a base LM on SMOL-TASKS.")
    parser.add_argument("--model", type=str, required=True, help="HF model ID or local path")
    parser.add_argument("--adapter", type=str, default="hf", choices=["hf", "scalelm", "karat"])
    parser.add_argument("--scalelm-mode", type=str, default="ssmax")
    parser.add_argument("--karat-code-dir", type=str, default=None, help="Path to Karat-24K release/code directory")
    parser.add_argument("--karat-lx-k", type=int, default=None, help="Optional Karat-24K runtime loop count K")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code for custom HF models (e.g. LFM2)")
    parser.add_argument("--lengths", type=str, default=None, help="Comma-separated: short,1k,2k,4k,8k,16k,32k,64k,128k,256k,512k,1m,2m,4m")
    parser.add_argument("--tasks", type=str, default="core", help="'core', 'all', family name, or comma-separated task names")
    parser.add_argument(
        "--tier",
        type=str,
        default=None,
        help="Named preset: online | easy | challenge | challenge:<subg> | extreme | extreme:<subg>",
    )
    parser.add_argument("--n-short", type=int, default=DEFAULT_SHORT_N)
    parser.add_argument("--n-long", type=int, default=DEFAULT_LONG_N)
    parser.add_argument("--n-extreme", type=int, default=DEFAULT_EXTREME_N)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus-dir", type=str, default=None, help="Load fixed frozen JSONL items from directory instead of generating on the fly")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--max-ctx", type=int, default=None, help="Override model max context length")
    parser.add_argument(
        "--drop-on-fail",
        action="store_true",
        help="Stop escalating a task to longer lengths if it hits OOM/exceeds_ctx or falls to chance+0.02 at >=64k.",
    )
    parser.add_argument("--save-items", action="store_true", help="Include per-item scores in output JSON")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    # Resolve --tier preset if provided (overrides --tasks and default --lengths)
    if args.tier:
        tkey = args.tier.strip().lower()
        if tkey in TIER_PRESETS:
            selected_presets = [TIER_PRESETS[tkey]]
        elif tkey in ("challenge", "extreme"):
            selected_presets = [v for k, v in TIER_PRESETS.items() if k.startswith(f"{tkey}:")]
        else:
            raise ValueError(f"Unknown --tier '{args.tier}'. Valid: online, easy, challenge, extreme, or {list(TIER_PRESETS.keys())}")
        task_names = []
        tier_lengths = []
        for pr in selected_presets:
            for tn in pr["tasks"]:
                if tn not in task_names:
                    task_names.append(tn)
            for ln in pr["lengths"]:
                if ln not in tier_lengths:
                    tier_lengths.append(ln)
        lengths = [l.strip().lower() for l in args.lengths.split(",") if l.strip()] if args.lengths else tier_lengths
    else:
        lengths = [l.strip().lower() for l in (args.lengths or "short").split(",") if l.strip()]
        if args.tasks == "all":
            task_names = list(TASK_REGISTRY.keys())
        elif args.tasks == "core":
            task_names = list_tasks(core_only=True)
        elif args.tasks in ("logic", "multihop", "math", "state", "icl", "retrieval", "negation", "reversal", "context_ppl", "world"):
            task_names = list_tasks(family=args.tasks)
        else:
            task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
            for t in task_names:
                if t not in TASK_REGISTRY:
                    raise ValueError(f"Unknown task '{t}'. Valid: {list(TASK_REGISTRY.keys())}")

    for l in lengths:
        if l not in LENGTH_TIERS:
            raise ValueError(f"Unknown length tier '{l}'. Valid: {list(LENGTH_TIERS.keys())}")
    lengths.sort(key=lambda x: LENGTH_TIERS[x])

    t_start = time.perf_counter()
    print(f"[SMOL-TASKS] Loading model: {args.model} (adapter={args.adapter})")
    if args.adapter == "hf":
        adapter = HFModelAdapter(args.model, device=args.device, trust_remote_code=args.trust_remote_code)
    elif args.adapter == "karat":
        from .karat_adapter import KaratAdapter

        if not args.karat_code_dir:
            raise ValueError("--karat-code-dir is required when --adapter karat")
        adapter = KaratAdapter(args.model, code_dir=args.karat_code_dir, device=args.device, lx_k=args.karat_lx_k)
    else:
        adapter = ScaleLMAdapter(args.model, mode=args.scalelm_mode, device=args.device)
    print(f"[SMOL-TASKS] Loaded on {adapter.device}, max_pos={adapter.max_position_embeddings}")

    results: List[Dict] = []
    item_logs: Dict[str, List[Dict]] = {}
    dropped_tasks = set()

    for length_tier in lengths:
        print(f"\n=== Length Tier: {length_tier} (target={LENGTH_TIERS[length_tier]} tok) ===")
        for tname in task_names:
            spec = TASK_REGISTRY[tname]
            if length_tier not in spec.supports_lengths:
                continue
            if tname in dropped_tasks:
                print(f"  [{tname:18s}] skipped (dropped at shorter extreme length)")
                continue

            n_items = _default_n_for_length(length_tier, args.n_short, args.n_long, args.n_extreme)
            if args.corpus_dir and not spec.is_ppl_task:
                cpath = os.path.join(args.corpus_dir, length_tier, f"{tname}.jsonl")
                short_path = os.path.join(args.corpus_dir, "short", f"{tname}.jsonl")
                if os.path.exists(cpath):
                    with open(cpath, "r", encoding="utf-8") as cf:
                        items = [TaskItem(**json.loads(line)) for line in cf if line.strip()]
                elif length_tier != "short" and os.path.exists(short_path):
                    with open(short_path, "r", encoding="utf-8") as cf:
                        base_items = [TaskItem(**json.loads(line)) for line in cf if line.strip()][:n_items]
                    items = _weave_frozen_short_to_length(base_items, length_tier, args.seed)
                else:
                    print(f"  [{tname:18s}] skipped (not found in {cpath})")
                    continue
            else:
                items = spec.generator(n_items, length_tier, args.seed)
            res, per_item = evaluate_task_items(
                adapter=adapter,
                items=items,
                chunk_size=args.chunk_size,
                max_ctx_override=args.max_ctx,
            )
            results.append(dataclasses.asdict(res))
            if args.save_items:
                item_logs[f"{tname}@{length_tier}"] = per_item

            if res.status != "ok":
                print(f"  [{tname:18s}] status={res.status} (tok~{res.mean_prompt_tokens:.0f})")
                if args.drop_on_fail:
                    dropped_tasks.add(tname)
                continue

            if spec.is_ppl_task:
                print(
                    f"  [{tname:18s}] delta_nll={res.margin_nats:+.4f}±{res.margin_nats_se:.4f} "
                    f"late_bpb={res.bpb_gold:.3f} tok={res.mean_prompt_tokens:.0f} ({res.elapsed_sec:.1f}s)"
                )
            else:
                print(
                    f"  [{tname:18s}] choice={res.acc_choice*100:5.1f}%±{res.acc_choice_se*100:3.1f} "
                    f"pmass={res.prob_mass*100:5.1f}%±{res.prob_mass_se*100:3.1f} "
                    f"greedy={res.acc_greedy*100:5.1f}% margin={res.margin_nats:+.2f} "
                    f"bpb={res.bpb_gold:.2f} (chance={res.chance_acc*100:.0f}%, {res.elapsed_sec:.1f}s)"
                )
                if args.drop_on_fail and LENGTH_TIERS[length_tier] >= 65536:
                    if not math.isnan(res.prob_mass) and res.prob_mass <= res.chance_acc + 0.02:
                        dropped_tasks.add(tname)

    summary = _compute_autoscore_summary(results)
    payload = {
        "model": args.model,
        "adapter": args.adapter,
        "tier": args.tier,
        "corpus_dir": args.corpus_dir,
        "device": str(adapter.device),
        "max_position_embeddings": adapter.max_position_embeddings,
        "seed": args.seed,
        "lengths": lengths,
        "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
        "summary": summary,
        "results": results,
    }
    if args.save_items:
        payload["items"] = item_logs

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    if summary.get("overall"):
        ov = summary["overall"]
        print(
            f"\n=== AUTOSCORE SUMMARY ({args.model}) ===\n"
            f"  OVERALL : pmass={ov['prob_mass']*100:5.1f}%  choice={ov['acc_choice']*100:5.1f}%  "
            f"greedy={ov['acc_greedy']*100:5.1f}%  bpb={ov['bpb_gold']:.3f} ({ov['n_evals']} evals)"
        )
        for lt, lv in summary["by_length"].items():
            print(
                f"  @{lt:6s} : pmass={lv['prob_mass']*100:5.1f}%  choice={lv['acc_choice']*100:5.1f}%  "
                f"greedy={lv['acc_greedy']*100:5.1f}%  bpb={lv['bpb_gold']:.3f}"
            )
    print(f"\n[SMOL-TASKS] Saved results to {args.out} ({payload['elapsed_total_sec']:.1f}s)")


if __name__ == "__main__":
    main()
