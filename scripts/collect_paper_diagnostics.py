"""
Collect final paper diagnostic datasets on the frozen corpus (`00e93b4`):
  1. Per-sentence NLL / Surprisal-Spike Trace: RULER/NIAH passkey vs SMOL-TASKS woven prose (1K).
  2. Premise-Ablated (Closing-Sentence-Only) Audit across all 15 multi-sentence tasks (Qwen3-0.6B-Base).
  3. Long-Context Decay & Clue-Depth / Recency Sweep (`short, 1k, 2k, 4k, 8k`) across 4 architectures.

Runs each model in an isolated subprocess to prevent MPS memory accumulation.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path("/Users/ryankim/Desktop/CODING/papers/smol-tasks")
CDIR = ROOT / "corpus/v1_authored/short"
OUT = ROOT / "results/paper_final/diagnostics"
OUT.mkdir(parents=True, exist_ok=True)


def _choice_correct(lps: List[float]) -> float:
    """1.0 only when the gold (index 0) strictly beats every distractor; an exact tie is wrong, as in
    run_v2_256_suite.py and the paper's acc_choice definition."""
    return 1.0 if lps[0] > max(lps[1:]) else 0.0


def _split_sents(text: str) -> List[str]:
    return [
        s.strip()
        for s in re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<=[.!?])\s+", text.strip())
        if s.strip()
    ]


def collect_surprisal_spike(model_id: str, tag: str) -> Dict:
    from smol_tasks.adapters import HFModelAdapter
    from smol_tasks.eval import _weave_frozen_short_to_length
    from smol_tasks.types import TaskItem

    adapter = HFModelAdapter(model_id)
    rows = [json.loads(l) for l in open(CDIR / "realistic_retrieval.jsonl")][:16]
    items = [TaskItem(**r) for r in rows]
    woven = _weave_frozen_short_to_length(items, "1k", seed=42)

    filler_nlls, smol_clue_nlls, ruler_clue_nlls = [], [], []
    example_trace = None

    for idx, (orig, wv) in enumerate(zip(items, woven)):
        # Use distinct Wikipedia/general documents separated by archive boundaries (`---`)
        # so every filler document is an independent realistic text (matching >=16K archive weaving)
        wiki_docs = []
        for l in open(ROOT / "data/natural_corpus.jsonl"):
            rec = json.loads(l)
            if rec.get("domain") == "general":
                for para in rec["text"].split("\n"):
                    para = para.strip()
                    if len(para) > 220 and para[0].isupper() and para[-1] in ".!?":
                        wiki_docs.append(para)
                        break
        # Pick 10 distinct documents (1 per article -> no single-article repetition collapse)
        base_docs = [wiki_docs[(idx * 3 + j) % len(wiki_docs)] for j in range(10)]
        orig_sents = _split_sents(orig.prompt)
        clue_para = " ".join(orig_sents[:-1])
        passkey = f"One of the special magic numbers for emerald-falcon-{100 + idx} is: {738291 + idx * 137}."
        ins_pos = 5
        smol_docs = base_docs[:ins_pos] + [clue_para] + base_docs[ins_pos:]
        ruler_docs = base_docs[:ins_pos] + [passkey] + base_docs[ins_pos:]

        def _per_doc_stats(docs: List[str]):
            full = "\n\n---\n\n".join(docs)
            ids = adapter.encode_prompt(full)
            nlls = adapter.token_nlls(ids, chunk_size=512)
            means, p95s, maxs = [], [], []
            cur_tok = 0
            prefix = ""
            for d_ in docs:
                prefix = d_ if not prefix else prefix + "\n\n---\n\n" + d_
                end_tok = len(adapter.encode_prompt(prefix)) - 1
                span = sorted(nlls[max(0, cur_tok) : max(cur_tok + 1, min(len(nlls), end_tok))])
                means.append(sum(span) / len(span))
                p95s.append(span[min(len(span) - 1, int(0.95 * len(span)))])
                maxs.append(span[-1])
                cur_tok = end_tok
            return means, p95s, maxs

        sm_m, sm_p95, sm_max = _per_doc_stats(smol_docs)
        ru_m, ru_p95, ru_max = _per_doc_stats(ruler_docs)

        for j in range(len(sm_m)):
            if j == ins_pos:
                smol_clue_nlls.append((sm_m[j], sm_p95[j], sm_max[j]))
                ruler_clue_nlls.append((ru_m[j], ru_p95[j], ru_max[j]))
            else:
                filler_nlls.append((sm_m[j], sm_p95[j], sm_max[j]))

        if idx == 0:
            example_trace = {
                "n_docs": len(sm_m),
                "insert_index": ins_pos,
                "smol_mean_nlls": [round(x, 4) for x in sm_m],
                "ruler_mean_nlls": [round(x, 4) for x in ru_m],
                "smol_p95_nlls": [round(x, 4) for x in sm_p95],
                "ruler_p95_nlls": [round(x, 4) for x in ru_p95],
            }

    mf = sum(x[0] for x in filler_nlls) / len(filler_nlls)
    ms = sum(x[0] for x in smol_clue_nlls) / len(smol_clue_nlls)
    mr = sum(x[0] for x in ruler_clue_nlls) / len(ruler_clue_nlls)
    pf = sum(x[1] for x in filler_nlls) / len(filler_nlls)
    ps = sum(x[1] for x in smol_clue_nlls) / len(smol_clue_nlls)
    pr = sum(x[1] for x in ruler_clue_nlls) / len(ruler_clue_nlls)
    xf = sum(x[2] for x in filler_nlls) / len(filler_nlls)
    xs = sum(x[2] for x in smol_clue_nlls) / len(smol_clue_nlls)
    xr = sum(x[2] for x in ruler_clue_nlls) / len(ruler_clue_nlls)
    res = {
        "model": adapter.name,
        "filler_mean_nll": round(mf, 4),
        "smol_clue_mean_nll": round(ms, 4),
        "ruler_passkey_mean_nll": round(mr, 4),
        "filler_p95_nll": round(pf, 4),
        "smol_clue_p95_nll": round(ps, 4),
        "ruler_passkey_p95_nll": round(pr, 4),
        "filler_max_nll": round(xf, 4),
        "smol_clue_max_nll": round(xs, 4),
        "ruler_passkey_max_nll": round(xr, 4),
        "example_trace": example_trace,
    }
    with open(OUT / f"surprisal_spike_{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[SURPRISAL {tag}] mean(f/s/r)={mf:.2f}/{ms:.2f}/{mr:.2f}  p95(f/s/r)={pf:.2f}/{ps:.2f}/{pr:.2f}  max(f/s/r)={xf:.2f}/{xs:.2f}/{xr:.2f}", flush=True)
    return res


def collect_premise_ablated(model_id: str) -> Dict:
    from smol_tasks.adapters import HFModelAdapter

    adapter = HFModelAdapter(model_id)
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
            chs.append(_choice_correct(lps))
        chance = sum(1.0 / (1 + len(r["distractors"])) for r in rows) / len(rows)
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


def collect_length_and_depth_one(tag: str, model_id: str, trust: bool) -> None:
    from smol_tasks.adapters import HFModelAdapter
    from smol_tasks.eval import _weave_frozen_short_to_length
    from smol_tasks.scoring import evaluate_task_items
    from smol_tasks.types import TaskItem

    tasks = ["realistic_retrieval", "negation_retraction", "container_state", "reversal_curse"]
    lengths = ["short", "1k", "2k", "4k", "8k"]
    print(f"\n>>> [LONG+DEPTH] Loading {tag} ({model_id})...", flush=True)
    adapter = HFModelAdapter(model_id, trust_remote_code=trust)
    out_model = {"model": model_id, "tag": tag, "results": []}
    for lt in lengths:
        for tname in tasks:
            raw = [json.loads(l) for l in open(CDIR / f"{tname}.jsonl")][:24]
            items = [TaskItem(**r) for r in raw]
            if lt != "short":
                items = _weave_frozen_short_to_length(items, lt, seed=42)
            summary, per_item = evaluate_task_items(adapter, items, chunk_size=1024)
            for it, pi in zip(items, per_item):
                p = it.prompt.lower()
                g = it.gold.strip().lower()
                pos = p.rfind(g)
                pi["gold_depth"] = round(pos / max(len(p), 1), 4) if pos >= 0 else -1.0
            rec = dataclasses.asdict(summary)
            rec["items"] = per_item
            out_model["results"].append(rec)
            print(f"  [{tag:12s} @{lt:5s} {tname:20s}] pmass={summary.prob_mass*100:5.1f}% choice={summary.acc_choice*100:5.1f}%", flush=True)
    with open(OUT / f"long_depth_{tag}.json", "w") as f:
        json.dump(out_model, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="all", choices=["all", "surprisal", "ablated", "long"])
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--model", type=str, default="")
    p.add_argument("--trust", action="store_true")
    args = p.parse_args()

    if args.mode == "surprisal":
        collect_surprisal_spike(args.model, args.tag)
    elif args.mode == "ablated":
        collect_premise_ablated(args.model)
    elif args.mode == "long":
        collect_length_and_depth_one(args.tag, args.model, args.trust)
    else:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        script = str(Path(__file__).resolve())
        steps = [
            ["--mode", "surprisal", "--tag", "smollm2_135m", "--model", "HuggingFaceTB/SmolLM2-135M"],
            ["--mode", "surprisal", "--tag", "smollm2_360m", "--model", "HuggingFaceTB/SmolLM2-360M"],
            ["--mode", "ablated", "--model", "Qwen/Qwen3-0.6B-Base"],
            ["--mode", "long", "--tag", "smollm2_135m", "--model", "HuggingFaceTB/SmolLM2-135M"],
            ["--mode", "long", "--tag", "lfm2_350m", "--model", "LiquidAI/LFM2-350M", "--trust"],
            ["--mode", "long", "--tag", "smollm2_360m", "--model", "HuggingFaceTB/SmolLM2-360M"],
            ["--mode", "long", "--tag", "qwen3_0.6b", "--model", "Qwen/Qwen3-0.6B-Base"],
        ]
        for s in steps:
            subprocess.run([sys.executable, "-u", script, *s], env=env, check=True)
        print("ALL PAPER DIAGNOSTICS DONE!", flush=True)


if __name__ == "__main__":
    main()
