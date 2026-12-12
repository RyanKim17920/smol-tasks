"""
Run the full SMOL-TASKS Scale + Data-Quality Calibration Ladder on small base models:
  - Old-data baselines:  Pythia-70M (Pile), GPT-2 (124M, WebText), Pythia-160M (Pile), Pythia-410M (Pile)
  - Modern-data models:  SmolLM2-135M (FineWeb-Edu), SmolLM2-360M (FineWeb-Edu), Qwen3-0.6B-Base (2025/26)

Resume-friendly: skips models whose output JSON already exists unless --force is passed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)

LADDER = [
    # (short_name, hf_model_id, lengths, n_short, n_long)
    ("pythia_70m", "EleutherAI/pythia-70m-deduped", "short,1k", 128, 32),
    ("gpt2_124m", "openai-community/gpt2", "short", 128, 32),
    ("pythia_160m", "EleutherAI/pythia-160m-deduped", "short,1k", 128, 32),
    ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M", "short,1k,4k", 128, 32),
    ("pythia_410m", "EleutherAI/pythia-410m-deduped", "short,1k", 128, 32),
    ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", "short,1k,4k", 128, 32),
    ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", "short,1k,4k", 128, 32),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    for tag, model_id, lengths, n_short, n_long in LADDER:
        out_path = os.path.join(RES_DIR, f"cal_{tag}.json")
        if os.path.exists(out_path) and not args.force:
            print(f"[LADDER] Skipping {tag} (already exists: {out_path})", flush=True)
            continue
        print(f"\n{'='*80}\n[LADDER] Evaluating {tag} ({model_id}) | lengths={lengths}\n{'='*80}", flush=True)
        cmd = [
            sys.executable, "-m", "smol_tasks.eval",
            "--model", model_id,
            "--lengths", lengths,
            "--tasks", "all",
            "--n-short", str(n_short),
            "--n-long", str(n_long),
            "--seed", "42",
            "--drop-on-fail",
            "--out", out_path,
        ]
        subprocess.run(cmd, env=env, check=True)

    print(f"\n{'='*80}\n[LADDER] Running Calibration & Pruning Analysis\n{'='*80}", flush=True)
    for tier in ("short", "1k", "4k"):
        tier_files = [
            os.path.join(RES_DIR, f"cal_{tag}.json")
            for tag, _, lengths, _, _ in LADDER
            if tier in lengths.split(",") and os.path.exists(os.path.join(RES_DIR, f"cal_{tag}.json"))
        ]
        if len(tier_files) >= 2:
            subprocess.run(
                [
                    sys.executable, "-m", "smol_tasks.calibrate",
                    *tier_files,
                    "--length", tier,
                    "--metric", "prob_mass",
                    "--out", os.path.join(RES_DIR, f"calibration_report_{tier}.json"),
                ],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
