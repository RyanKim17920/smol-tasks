"""
Collect final paper diagnostic datasets on the frozen corpus (`00e93b4`):
  1. Per-sentence NLL / Surprisal-Spike Trace: RULER/NIAH passkey vs SMOL-TASKS woven prose (1K).
  2. Premise-Ablated (Closing-Sentence-Only) Audit across all 15 multi-sentence tasks (Qwen3-0.6B-Base).
  3. Long-Context Decay & Clue-Depth / Recency Sweep (`short, 1k, 2k, 4k, 8k`) across 4 architectures.

All outputs saved to `results/paper_final/diagnostics/`.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List

from smol_tasks.adapters import HFModelAdapter
from smol_tasks.eval import _weave_frozen_short_to_length
from smol_tasks.scoring import evaluate_task_items
from smol_tasks.types import TaskItem

ROOT = Path("/Users/ryankim/Desktop/CODING/papers/smol-tasks")
CDIR = ROOT / "corpus/v1_authored/short"
OUT = ROOT / "results/paper_final/diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def _split_sents(text: str) -> List[str]:
    return [
        s.strip()
        for s in re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<=[.!?])\s+", text.strip())
        if s.strip()
    ]


def collect_surprisal_spike(adapter: HFModelAdapter, tag: str) -> Dict:
    """Compare per-sentence NLL of SMOL-TASKS woven clues vs RULER/NIAH synthetic passkey at 1K."""
    rows = [json.loads(l) for l in open(CDIR / "realistic_retrieval.jsonl")][:16]
    items = [TaskItem(**r) for r in rows]
    woven = _weave_frozen_short_to_length(items, "1k", seed=42)

    filler_nlls, smol_clue_nlls, ruler_clue_nlls = [], [], []
    example_trace = None

    for idx, (orig, wv) in enumerate(zip(items, woven)):
        orig_sents = _split_sents(orig.prompt)
        clue_set = set(orig_sents[:-1])  # all premise/clue sentences
        w_sents = _split_sents(wv.prompt)[:-1]  # exclude incomplete closing query

        # Build matched RULER/NIAH version by replacing the first clue sentence with a synthetic passkey
        passkey = f"The special magic passkey number for record alpha-{100 + idx} is: {738291 + idx * 137}."
        ruler_sents = list(w_sents)
        first_clue_pos = next((i for i, s in enumerate(w_sents) if s in clue_set), len(w_sents) // 2)
        ruler_sents[first_clue_pos] = passkey

        def _per_sent_nll(sents: List[str]) -> List[float]:
            full = " ".join(sents)
            ids = adapter.encode_prompt(full)
            nlls = adapter.token_nlls(ids)
            # Map each sentence to its token span approximately via incremental encoding
            out_s = []
            cur_tok = 0
            prefix = ""
            for s in sents:
                prefix = s if not prefix else prefix + " " + s
                end_tok = len(adapter.encode_prompt(prefix)) - 1
                span = nlls[max(0, cur_tok) : max(cur_tok + 1, min(len(nlls), end_tok))]
                out_s.append(sum(span) / max(len(span), 1))
                cur_tok = end_tok
            return out_s

        smol_s_nlls = _per_sent_nll(w_sents)
        ruler_s_nlls = _per_sent_nll(ruler_sents)

        for i, (s, sn, rn) in enumerate(zip(w_sents, smol_s_nlls, ruler_s_nlls)):
            if s in clue_set:
                smol_clue_nlls.append(sn)
                if i == first_clue_pos:
                    ruler_clue_nlls.append(rn)
            else:
                filler_nlls.append(sn)

        if idx == 0:
            example_trace = {
                "n_sentences": len(w_sents),
                "clue_indices": [i for i, s in enumerate(w_sents) if s in clue_set],
                "ruler_index": first_clue_pos,
                "smol_nlls": [round(x, 4) for x in smol_s_nlls],
                "ruler_nlls": [round(x, 4) for x in ruler_s_nlls],
            }

    mean_f = sum(filler_nlls) / len(filler_nlls)
    mean_s = sum(smol_clue_nlls) / len(smol_clue_nlls)
    mean_r = sum(ruler_clue_nlls) / len(ruler_clue_nlls)
    res = {
        "model": adapter.name,
        "filler_mean_nll": round(mean_f, 4),
        "smol_clue_mean_nll": round(mean_s, 4),
        "ruler_passkey_mean_nll": round(mean_r, 4),
        "smol_delta_nats": round(mean_s - mean_f, 4),
        "ruler_delta_nats": round(mean_r - mean_f, 4),
        "spike_ratio": round((mean_r - mean_f) / max(abs(mean_s - mean_f), 1e-4), 2),
        "example_trace": example_trace,
    }
    with open(OUT / f"surprisal_spike_{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[SURPRISAL {tag}] filler={mean_f:.3f}, smol={mean_s:.3f} (+{mean_s-mean_f:.3f}), ruler={mean_r:.3f} (+{mean_r-mean_f:.3f}), ratio={res['spike_ratio']}x", flush=True)
    return res


def collect_premise_ablated(adapter: HFModelAdapter) -> Dict:
    multi_tasks = [
        "conditional_modus", "container_state", "multihop_3hop", "multihop_4hop",
        "multihop_6hop", "multihop_8hop", "multihop_bridge", "negation_retraction",
        "realistic_retrieval", "reversal_curse", "rule_induction", "set_membership",
        "spatial_frame", "split_elimination", "transitive_order",
    ]
    report = {}
    for name in multi_tasks:
        rows = [json.loads(l) for l in open(CDIR / f"{name}.jsonl")]
        pms, chs = [], []
        for r in rows:
            sents = _split_sents(r["prompt"])
            closing = sents[-1] if sents else r["prompt"]
            pids = adapter.encode_prompt(closing)
            cands = [r["gold"]] + list(r["distractors"])
            ctoks = [adapter.encode(c) for c in cands]
            lps, _ = adapter.score_continuations_and_greedy(pids, ctoks, greedy_len=1)
            m = max(lps)
            exps = [math.exp(x - m) for x in lps]
            pms.append(exps[0] / sum(exps))
            chs.append(1.0 if lps[0] == max(lps) else 0.0)
        chance = 1.0 / (1 + len(rows[0]["distractors"]))
        report[name] = {
            "n": len(rows),
            "chance": round(chance, 4),
            "close_prob_mass": round(sum(pms) / len(pms), 4),
            "close_acc_choice": round(sum(chs) / len(chs), 4),
        }
        print(f"[ABLATED {name:20s}] chance={chance*100:4.1f}% close_pm={report[name]['close_prob_mass']*100:5.1f}%", flush=True)
    with open(OUT / "premise_ablated_qwen3_0.6b.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def collect_length_and_depth(models: List[tuple]) -> None:
    """Evaluate `realistic_retrieval` + `negation_retraction` + `container_state` + `reversal_curse` at short,1k,2k,4k,8k with clue depth."""
    tasks = ["realistic_retrieval", "negation_retraction", "container_state", "reversal_curse"]
    lengths = ["short", "1k", "2k", "4k", "8k"]
    for tag, mid, trust in models:
        print(f"\n>>> [LONG+DEPTH] Loading {tag} ({mid})...", flush=True)
        adapter = HFModelAdapter(mid, trust_remote_code=trust)
        out_model = {"model": mid, "tag": tag, "results": []}
        for lt in lengths:
            for tname in tasks:
                raw = [json.loads(l) for l in open(CDIR / f"{tname}.jsonl")][:24]
                items = [TaskItem(**r) for r in raw]
                if lt != "short":
                    items = _weave_frozen_short_to_length(items, lt, seed=42)
                summary, per_item = evaluate_task_items(adapter, items, chunk_size=4096)
                # Annotate each item with its gold char depth in prompt (0.0=start, 1.0=end)
                for it, pi in zip(items, per_item):
                    p = it.prompt.lower()
                    g = it.gold.strip().lower()
                    pos = p.rfind(g)
                    pi["gold_depth"] = round(pos / max(len(p), 1), 4) if pos >= 0 else -1.0
                rec = summary.to_dict()
                rec["items"] = per_item
                out_model["results"].append(rec)
                print(f"  [{tag:12s} @{lt:5s} {tname:20s}] pmass={summary.prob_mass*100:5.1f}% choice={summary.acc_choice*100:5.1f}%", flush=True)
        with open(OUT / f"long_depth_{tag}.json", "w") as f:
            json.dump(out_model, f, indent=2)


if __name__ == "__main__":
    print("=== 1. Surprisal Spike + Premise-Ablated Audit ===", flush=True)
    smol_ad = HFModelAdapter("HuggingFaceTB/SmolLM2-135M")
    collect_surprisal_spike(smol_ad, "smollm2_135m")
    del smol_ad

    qwen_ad = HFModelAdapter("Qwen/Qwen3-0.6B-Base")
    collect_surprisal_spike(qwen_ad, "qwen3_0.6b")
    collect_premise_ablated(qwen_ad)
    del qwen_ad

    print("=== 2. Long-Context & Clue-Depth Decay Sweep ===", flush=True)
    collect_length_and_depth([
        ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M", False),
        ("lfm2_350m",    "LiquidAI/LFM2-350M", True),
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("qwen3_0.6b",   "Qwen/Qwen3-0.6B-Base", False),
    ])
    print("ALL PAPER DIAGNOSTICS DONE!", flush=True)
