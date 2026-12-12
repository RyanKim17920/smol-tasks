"""
Frozen Benchmark Corpus Builder & Sample-Size Noise Calculator (`build_frozen_corpus.py`).

1. Optionally reads calibration JSONs to compute the exact per-task sample count `N`
   needed so bootstrap `SE <= target_se` (e.g., 1.0% per task -> ~0.29% aggregate SE).
2. Exports a fixed, deterministic, SHA256-checksummed JSONL benchmark corpus
   (`corpus/<version>/<length_tier>/<task>.jsonl` + `manifest.json`) suitable for
   direct HuggingFace Datasets release and `--corpus-dir` evaluation.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from typing import Dict, List

from smol_tasks.tasks import TASK_REGISTRY, list_tasks
from smol_tasks.types import LENGTH_TIERS


def recommend_sample_sizes(cal_paths: List[str], target_se: float = 0.01, length_tier: str = "short") -> Dict[str, int]:
    """Compute N needed per task so mean SE <= target_se using SE(N) = SE(n0) * sqrt(n0 / N)."""
    per_task_var: Dict[str, List[float]] = {}
    for p in cal_paths:
        with open(p) as f:
            d = json.load(f)
        for r in d["results"]:
            if r["length_tier"] != length_tier or r["status"] != "ok" or r["family"] == "context_ppl":
                continue
            se = r["prob_mass_se"]
            n0 = r["n_items"]
            # Implied per-item std sigma = se * sqrt(n0)
            sigma = se * math.sqrt(n0)
            per_task_var.setdefault(r["task_name"], []).append(sigma)

    recs: Dict[str, int] = {}
    for tname, sigmas in sorted(per_task_var.items()):
        max_sigma = max(sigmas)
        n_req = int(math.ceil((max_sigma / target_se) ** 2))
        # Round up to a clean multiple of 32 (minimum 128)
        n_clean = max(128, ((n_req + 31) // 32) * 32)
        recs[tname] = n_clean
    return recs


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a frozen, checksummed SMOL-TASKS corpus.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory (e.g., corpus/v0.2)")
    parser.add_argument("--lengths", type=str, default="short,1k,4k,16k", help="Length tiers to materialize")
    parser.add_argument("--tasks", type=str, default="core", choices=["core", "all"])
    parser.add_argument("--n-short", type=int, default=256)
    parser.add_argument("--n-long", type=int, default=64)
    parser.add_argument("--n-extreme", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cal-files", nargs="*", default=[], help="Optional calibration JSONs to print N recommendations")
    parser.add_argument("--target-se", type=float, default=0.01, help="Target per-task SE (default 1.0%)")
    args = parser.parse_args()

    if args.cal_files:
        recs = recommend_sample_sizes(args.cal_files, target_se=args.target_se)
        print(f"\n=== Recommended N per Task for SE <= {args.target_se*100:.1f}% (prob_mass) ===")
        for t, n in recs.items():
            print(f"  {t:22s}: N = {n}")
        print(f"  Total short items across {len(recs)} tasks: {sum(recs.values())}\n")

    lengths = [l.strip().lower() for l in args.lengths.split(",") if l.strip()]
    task_names = list_tasks(core_only=(args.tasks == "core"))
    os.makedirs(args.out_dir, exist_ok=True)

    manifest = {
        "seed": args.seed,
        "tasks": args.tasks,
        "lengths": lengths,
        "files": [],
    }

    for tier in lengths:
        tok = LENGTH_TIERS[tier]
        n_items = args.n_short if tok == 0 else (args.n_long if tok <= 16384 else args.n_extreme)
        tier_dir = os.path.join(args.out_dir, tier)
        os.makedirs(tier_dir, exist_ok=True)
        for tname in task_names:
            spec = TASK_REGISTRY[tname]
            if tier not in spec.supports_lengths:
                continue
            items = spec.generator(n_items, tier, args.seed)
            out_path = os.path.join(tier_dir, f"{tname}.jsonl")
            with open(out_path, "w", encoding="utf-8") as f:
                for it in items:
                    f.write(json.dumps(dataclasses.asdict(it), ensure_ascii=False) + "\n")
            rel = os.path.relpath(out_path, args.out_dir)
            manifest["files"].append(
                {
                    "path": rel,
                    "task": tname,
                    "length_tier": tier,
                    "n_items": len(items),
                    "sha256": sha256_file(out_path),
                }
            )
            print(f"[FROZEN] {rel:35s} | n={len(items):4d}")

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[DONE] Frozen corpus manifest saved to {manifest_path} ({len(manifest['files'])} files)")


if __name__ == "__main__":
    main()
