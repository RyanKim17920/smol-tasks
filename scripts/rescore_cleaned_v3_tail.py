"""Finish the remaining 7 models (8 edited tasks) + OLMo-2-1B trajectory with HF cache eviction after each model."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rescore_cleaned_v3 import EDITED_8, load_tasks_17
from run_spotlight_plus1 import ONLINE_5_AUTHORED, ONLINE_6
from run_v2_256_suite import FastBatchedScorer, eval_task_fast


def _evict_hf_cache() -> None:
    for p in [
        Path.home() / ".cache/huggingface/hub",
        Path.home() / ".cache/huggingface/xet",
        Path(os.environ.get("HF_HOME", "/tmp/hf")) / "hub",
    ]:
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)


def run_tail_models(tasks, out_root: Path) -> None:
    models = [
        ("nanbeige4_3b", "Nanbeige/Nanbeige4-3B-Base", True),
        ("smollm3_3b", "HuggingFaceTB/SmolLM3-3B-Base", False),
        ("gemma3_4b", "google/gemma-3-4b-pt", False),
        ("qwen3_4b", "Qwen/Qwen3-4B-Base", False),
        ("mamba_130m", "state-spaces/mamba-130m-hf", False),
        ("mamba_370m", "state-spaces/mamba-370m-hf", False),
        ("olmo3_7b", "allenai/Olmo-3-1025-7B", False),
    ]
    models_out = out_root / "models_edited8"
    models_out.mkdir(parents=True, exist_ok=True)
    for idx, (tag, mid, trust) in enumerate(models, 1):
        t0 = time.time()
        print(f"step {idx}/{len(models)} [TAIL MODEL] {tag} ({mid})", flush=True)
        scorer = FastBatchedScorer(mid, trust_remote_code=trust)
        res = [eval_task_fast(scorer, tasks[tk]) for tk in EDITED_8]
        (models_out / f"{tag}.json").write_text(json.dumps({"model": mid, "tag": tag, "results": res}, indent=2))
        print(f"  [DONE] {tag:14s} 8-edited mean PM={np.mean([r['prob_mass'] for r in res])*100:5.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        _evict_hf_cache()


def run_olmo2_traj(tasks, out_root: Path) -> None:
    olmo_revs = [
        ("1B", "stage1-step300-tokens1B"),
        ("21B", "stage1-step10000-tokens21B"),
        ("105B", "stage1-step50000-tokens105B"),
        ("420B", "stage1-step200000-tokens420B"),
        ("1909B", "stage1-step910000-tokens1909B"),
        ("4001B", "stage1-step1907359-tokens4001B"),
    ]
    ol_out = []
    for idx, (lbl, rev) in enumerate(olmo_revs, 1):
        t0 = time.time()
        print(f"step {idx}/{len(olmo_revs)} [OLMO2] {lbl} ({rev})", flush=True)
        scorer = FastBatchedScorer("allenai/OLMo-2-0425-1B", revision=rev)
        by_tk = {tk: eval_task_fast(scorer, tasks[tk]) for tk in ONLINE_6}
        ol_out.append({
            "tokens_label": lbl,
            "revision": rev,
            "online6_pm": round(float(np.mean([by_tk[t]["prob_mass"] for t in ONLINE_6])), 4),
            "online6_acc": round(float(np.mean([by_tk[t]["acc_choice"] for t in ONLINE_6])), 4),
            "online5_pm": round(float(np.mean([by_tk[t]["prob_mass"] for t in ONLINE_5_AUTHORED])), 4),
            "online5_acc": round(float(np.mean([by_tk[t]["acc_choice"] for t in ONLINE_5_AUTHORED])), 4),
        })
        print(f"  [OLMO2 {lbl:5s}] On6={ol_out[-1]['online6_pm']*100:5.2f}% On5={ol_out[-1]['online5_pm']*100:5.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        _evict_hf_cache()
    (out_root / "olmo2_1b_traj_v3.json").write_text(json.dumps(ol_out, indent=2))
    print("[DONE] olmo2_1b_traj_v3.json", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["tail_models", "olmo2_traj"], required=True)
    args = ap.parse_args()
    out_root = Path("/workspace/results")
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks_17()
    if args.part == "tail_models":
        run_tail_models(tasks, out_root)
    else:
        run_olmo2_traj(tasks, out_root)


if __name__ == "__main__":
    main()
