"""
Calibration, Dynamic Range, SNR & Redundancy-Pruning Analyzer (`calibrate.py`).

Given evaluation JSONs across a ladder of small base models (e.g., 70M -> 135M -> 360M -> 500M),
computes for every task at each length tier:
  - Dynamic range across models (`min`, `max`, `% gap = max - min`)
  - Floor / Ceiling classification (`too_hard`, `too_easy`, `healthy`)
  - Signal-to-Noise Ratio (`SNR = gap / (2 * mean_SE)`)
  - Pairwise correlation across models to detect redundant / too-similar tasks
  - Concrete KEEP / PRUNE / REVISE recommendations
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from typing import Dict, List, Tuple


def _pearson(a: List[float], b: List[float]) -> float:
    n = len(a)
    if n < 2:
        return 0.0
    ma, mb = sum(a) / n, sum(b) / n
    da = [x - ma for x in a]
    db = [y - mb for y in b]
    va = sum(x * x for x in da)
    vb = sum(y * y for y in db)
    if va < 1e-18 or vb < 1e-18:
        return 0.0
    return sum(x * y for x, y in zip(da, db)) / math.sqrt(va * vb)


def analyze_calibration(
    result_paths: List[str],
    length_tier: str = "short",
    metric: str = "prob_mass",
    min_gap: float = 0.08,
    min_snr: float = 4.0,
    max_corr: float = 0.985,
) -> Dict:
    models: List[str] = []
    # task -> model -> record
    by_task: Dict[str, Dict[str, Dict]] = {}

    for p in result_paths:
        with open(p) as f:
            data = json.load(f)
        mname = data["model"]
        models.append(mname)
        for rec in data["results"]:
            if rec["length_tier"] != length_tier or rec["status"] != "ok":
                continue
            if rec["family"] == "context_ppl":
                continue
            by_task.setdefault(rec["task_name"], {})[mname] = rec

    se_key = f"{metric}_se"
    summary: List[Dict] = []
    task_vectors: Dict[str, List[float]] = {}

    for tname, m_map in sorted(by_task.items()):
        if len(m_map) < 2:
            continue
        vals = [m_map[m][metric] for m in models if m in m_map]
        ses = [m_map[m].get(se_key, 0.0) for m in models if m in m_map]
        choice_vals = [m_map[m]["acc_choice"] for m in models if m in m_map]
        greedy_vals = [m_map[m]["acc_greedy"] for m in models if m in m_map]
        chance = m_map[next(iter(m_map))]["chance_acc"]
        family = m_map[next(iter(m_map))]["family"]

        vmin, vmax = min(vals), max(vals)
        gap = vmax - vmin
        choice_gap = max(choice_vals) - min(choice_vals)
        mean_se = float(statistics.mean(ses)) if ses else 0.0
        snr = gap / (2.0 * mean_se + 1e-9)

        # Classify floor / ceiling / small-gap / healthy
        flags: List[str] = []
        if vmax < chance + 0.06:
            flags.append("FLOOR_TOO_HARD")
        if vmin > 0.92:
            flags.append("CEILING_TOO_EASY")
        if gap < min_gap and choice_gap < min_gap:
            flags.append("SMALL_GAP")
        if snr < min_snr:
            flags.append("LOW_SNR")

        verdict = "KEEP" if not flags else "REVIEW/PRUNE"
        task_vectors[tname] = vals
        summary.append(
            {
                "task": tname,
                "family": family,
                "chance": round(chance, 3),
                "min": round(vmin, 4),
                "max": round(vmax, 4),
                "gap": round(gap, 4),
                "choice_min": round(min(choice_vals), 4),
                "choice_max": round(max(choice_vals), 4),
                "choice_gap": round(choice_gap, 4),
                "greedy_max": round(max(greedy_vals), 4),
                "mean_se": round(mean_se, 4),
                "snr": round(snr, 2),
                "flags": flags,
                "verdict": verdict,
                "per_model": {m: round(m_map[m][metric], 4) for m in models if m in m_map},
                "per_model_choice": {m: round(m_map[m]["acc_choice"], 4) for m in models if m in m_map},
            }
        )

    # Check pairwise correlation within same family (or overall) for redundancy
    redundant_pairs: List[Dict] = []
    tnames = sorted(task_vectors.keys())
    for i in range(len(tnames)):
        for j in range(i + 1, len(tnames)):
            t1, t2 = tnames[i], tnames[j]
            v1, v2 = task_vectors[t1], task_vectors[t2]
            if len(v1) != len(v2):
                continue
            r = _pearson(v1, v2)
            # Also check absolute score proximity
            mad = sum(abs(x - y) for x, y in zip(v1, v2)) / len(v1)
            if r >= max_corr and mad < 0.06:
                redundant_pairs.append(
                    {"task_a": t1, "task_b": t2, "pearson_r": round(r, 4), "mean_abs_diff": round(mad, 4)}
                )

    return {
        "length_tier": length_tier,
        "metric": metric,
        "models": models,
        "tasks": sorted(summary, key=lambda x: -x["gap"]),
        "redundant_pairs": redundant_pairs,
    }


def print_report(report: Dict) -> None:
    print(f"\n=== SMOL-TASKS Calibration Report (length={report['length_tier']}, metric={report['metric']}) ===")
    print("Models:", ", ".join(report["models"]))
    print(
        f"{'Task':18s} {'Family':9s} {'Ch%':>4s} {'Min%':>6s} {'Max%':>6s} "
        f"{'Gap%':>6s} {'ChGap%':>6s} {'GrdMax':>6s} {'SE%':>5s} {'SNR':>5s}  Status"
    )
    print("-" * 98)
    for row in report["tasks"]:
        flags_str = ",".join(row["flags"]) if row["flags"] else "OK"
        print(
            f"{row['task']:18s} {row['family']:9s} {row['chance']*100:4.0f} "
            f"{row['min']*100:6.1f} {row['max']*100:6.1f} {row['gap']*100:6.1f} "
            f"{row['choice_gap']*100:6.1f} {row['greedy_max']*100:6.1f} "
            f"{row['mean_se']*100:5.2f} {row['snr']:5.1f}  {row['verdict']} ({flags_str})"
        )
    if report["redundant_pairs"]:
        print("\nPotential Redundant Pairs (high correlation + close scores):")
        for pair in report["redundant_pairs"]:
            print(
                f"  {pair['task_a']} <-> {pair['task_b']}: "
                f"r={pair['pearson_r']:.4f}, mean_abs_diff={pair['mean_abs_diff']*100:.2f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SMOL-TASKS calibration & pruning.")
    parser.add_argument("files", nargs="+", help="Evaluation JSON files from smol_tasks.eval")
    parser.add_argument("--length", type=str, default="short")
    parser.add_argument("--metric", type=str, default="prob_mass", choices=["prob_mass", "acc_choice", "acc_greedy"])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    rep = analyze_calibration(args.files, length_tier=args.length, metric=args.metric)
    print_report(rep)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
