"""
Stage 1 + Stage 3 Pipeline CLI (`pipeline/build_corpus.py`) for SMOL-TASKS.

Workflow:
  1. `scaffold`: Deterministically generate parametric JSONL scaffolds from `smol_tasks/tasks/*.py`
     using a fixed seed (Stage 1).
  2. (Stage 2) Apply rubric-guided natural-prose authoring/rewriting per `pipeline/prompts.md`.
  3. `finalize`: Run `pipeline/audit.py` mechanical gate and write SHA256 `manifest.json` (Stage 3).

Usage:
  python3 -m pipeline.build_corpus scaffold --out-dir corpus/v_new --seed 42
  python3 -m pipeline.build_corpus finalize --corpus-dir corpus/v_new --version v_new
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path

from smol_tasks.tasks import TASK_REGISTRY
from pipeline.audit import audit_mechanical

DEFAULT_COUNTS = {
    "split_elimination": 64,
    "set_membership": 64,
    "realistic_retrieval": 64,
    "container_state": 64,
    "negation_retraction": 64,
    "reversal_curse": 64,
    "conditional_modus": 32,
    "transitive_order": 32,
    "spatial_frame": 32,
    "rule_induction": 32,
    "multihop_bridge": 32,
    "multihop_3hop": 32,
    "multihop_4hop": 32,
    "multihop_6hop": 16,
    "multihop_8hop": 16,
    "physical_affordance": 128,
    "analogical_transfer": 128,
    "number_pattern": 128,
}


def cmd_scaffold(out_dir: str, seed: int) -> None:
    short_dir = Path(out_dir) / "short"
    short_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, n in DEFAULT_COUNTS.items():
        gen = TASK_REGISTRY[name]
        items = gen(n=n, length_tier="short", seed=seed)
        out_path = short_dir / f"{name}.jsonl"
        with open(out_path, "w") as f:
            for it in items:
                f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
        total += len(items)
        print(f"  [scaffold] {name:22s} -> {len(items):3d} items ({out_path})")
    print(f"[OK] Generated {total} deterministic parametric scaffold items in {short_dir}")


def cmd_finalize(corpus_dir: str, version: str) -> None:
    report = audit_mechanical(corpus_dir)
    manifest = {"version": version, "tasks": {}, "total_items": 0}
    for path in sorted(glob.glob(os.path.join(corpus_dir, "short", "*.jsonl"))):
        name = os.path.basename(path)[:-6]
        data = open(path, "rb").read()
        manifest["tasks"][name] = {
            "n": report[name]["n"],
            "sha256": hashlib.sha256(data).hexdigest(),
            "cross_item_4gram_div": report[name]["div4"],
        }
        manifest["total_items"] += report[name]["n"]
    mpath = os.path.join(corpus_dir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Wrote SHA256 manifest to {mpath} ({len(manifest['tasks'])} tasks, {manifest['total_items']} items)")


def main() -> None:
    p = argparse.ArgumentParser(description="SMOL-TASKS deterministic scaffold & finalization pipeline.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("scaffold", help="Generate Stage 1 deterministic parametric scaffolds")
    p_sc.add_argument("--out-dir", type=str, required=True)
    p_sc.add_argument("--seed", type=int, default=42)

    p_fin = sub.add_parser("finalize", help="Run mechanical audit and write SHA256 manifest.json")
    p_fin.add_argument("--corpus-dir", type=str, required=True)
    p_fin.add_argument("--version", type=str, default="v1_frozen")

    args = p.parse_args()
    if args.cmd == "scaffold":
        cmd_scaffold(args.out_dir, args.seed)
    else:
        cmd_finalize(args.corpus_dir, args.version)


if __name__ == "__main__":
    main()
