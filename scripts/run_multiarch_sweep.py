"""
11-Model Multi-Architecture Validation & Redundancy Sweep (`run_multiarch_sweep.py`).

Evaluates the finalized Plain-English frozen corpus (`corpus/v1_authored`) across
6 distinct architecture families & data eras:
  - GPTNeoX (The Pile 2020)       : Pythia-70M, Pythia-160M, Pythia-410M
  - GPT-2 (WebText 2019)          : GPT-2 124M
  - OPT (Meta 2022)               : OPT-125M
  - SSM / Mamba (zero attention!) : Mamba-130M, Mamba-370M
  - Hybrid Conv+Attn (LiquidAI)   : LFM2-350M
  - Modern Dense Transformers     : SmolLM2-135M, SmolLM2-360M, Qwen3-0.6B-Base

Gracefully skips any model that fails to load/download (e.g., missing custom ops),
resumes cleanly if result JSON already exists, and runs cross-architecture
calibration + pairwise redundancy analysis at the end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CDIR = os.path.join(ROOT, "corpus", "v1_authored")
RDIR = os.path.join(ROOT, "results", "multiarch_v1")
os.makedirs(RDIR, exist_ok=True)

TASKS = ",".join([
    "split_elimination",
    "set_membership",
    "container_state",
    "realistic_retrieval",
    "conditional_modus",
    "transitive_order",
    "spatial_frame",
    "rule_induction",
    "multihop_bridge",
    "negation_retraction",
    "reversal_curse",
    "physical_affordance",
])

MODELS = [
    ("pythia_70m", "EleutherAI/pythia-70m-deduped", False),
    ("gpt2_124m", "openai-community/gpt2", False),
    ("opt_125m", "facebook/opt-125m", False),
    ("pythia_160m", "EleutherAI/pythia-160m-deduped", False),
    ("mamba_130m", "state-spaces/mamba-130m-hf", False),
    ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M", False),
    ("mamba_370m", "state-spaces/mamba-370m-hf", False),
    ("lfm2_350m", "LiquidAI/LFM2-350M", True),
    ("pythia_410m", "EleutherAI/pythia-410m-deduped", False),
    ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
    ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
]


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    completed = []
    for tag, mid, trust in MODELS:
        out_p = os.path.join(RDIR, f"{tag}.json")
        if os.path.exists(out_p):
            print(f"[SWEEP] Skipping {tag} (already exists)", flush=True)
            completed.append(out_p)
            continue
        print(f"\n{'='*76}\n[SWEEP] Evaluating {tag} ({mid})\n{'='*76}", flush=True)
        cmd = [
            sys.executable, "-m", "smol_tasks.eval",
            "--model", mid,
            "--corpus-dir", CDIR,
            "--lengths", "short",
            "--tasks", TASKS,
            "--out", out_p,
        ]
        if trust:
            cmd.append("--trust-remote-code")
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and os.path.exists(out_p):
            completed.append(out_p)
        else:
            print(f"[WARN] {tag} ({mid}) exited with code {res.returncode}; continuing sweep.", flush=True)

    if len(completed) >= 2:
        print(f"\n{'='*76}\n[SWEEP] Cross-Architecture Calibration & Redundancy Report ({len(completed)} models)\n{'='*76}", flush=True)
        rep_out = os.path.join(RDIR, "multiarch_calibration_report.json")
        subprocess.run(
            [
                sys.executable, "-m", "smol_tasks.calibrate",
                *completed,
                "--length", "short",
                "--metric", "prob_mass",
                "--out", rep_out,
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
