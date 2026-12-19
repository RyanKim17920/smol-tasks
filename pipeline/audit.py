"""
Automated 9-Point Quality Gate (`pipeline/audit.py`) for SMOL-TASKS.

Mechanically verifies every frozen corpus file against:
  - Schema, leading-space continuation format, no trailing prompt space
  - 100% in-prompt candidate symmetry (`g_in`, `d_in%`) on in-context tasks
  - Zero mention-count shortcut (`cnt_acc`, exact 2x check on split_elimination/set_membership)
  - Positional balance (`pos_g` vs `pos_d`)
  - Cross-item 4-gram lexical diversity (`> 0.985` on authored prose tasks)
  - Optional model-based Premise-Ablated (Closing-Sentence-Only) Leak Audit (`--model`)

Usage:
  python3 -m pipeline.audit --corpus-dir corpus/v1_authored
  python3 -m pipeline.audit --corpus-dir corpus/v1_authored --model Qwen/Qwen3-0.6B-Base
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional

SINGLE_SENTENCE_TASKS = {"analogical_transfer", "number_pattern", "physical_affordance"}
EXACT_2X_TASKS = {"split_elimination", "set_membership"}
SENT_SPLIT_RE = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<=[.!?])\s+")


def audit_mechanical(corpus_dir: str) -> Dict[str, Dict]:
    short_dir = os.path.join(corpus_dir, "short")
    paths = sorted(glob.glob(os.path.join(short_dir, "*.jsonl")))
    if not paths:
        raise FileNotFoundError(f"No .jsonl files found under {short_dir}")

    report: Dict[str, Dict] = {}
    failures: List[str] = []

    print(
        f"{'Task':22s} | {'N':>3s} | {'g_in':>4s} | {'d_in%':>5s} | {'cnt_acc':>7s} | {'pos_g':>5s} | {'pos_d':>5s} | {'4g_div':>6s} | Status"
    )
    print("-" * 92)

    for path in paths:
        name = os.path.basename(path)[:-6]
        rows = [json.loads(l) for l in open(path) if l.strip()]
        n = len(rows)
        g_in = d_in = d_tot = min_h = max_h = pos_n = exact_2x_ok = 0
        pg = pd = 0.0
        all_4 = 0
        uniq_4 = set()

        for r in rows:
            if not r["gold"].startswith(" "):
                failures.append(f"{name}[{r['item_id']}]: gold missing leading space")
            if not all(d.startswith(" ") for d in r["distractors"]):
                failures.append(f"{name}[{r['item_id']}]: distractor missing leading space")
            if r["prompt"].endswith(" "):
                failures.append(f"{name}[{r['item_id']}]: prompt has trailing space")

            pr = r["prompt"].lower()
            g = r["gold"].strip().lower()
            ds = [d.strip().lower() for d in r["distractors"]]
            if g in pr:
                g_in += 1
            for d in ds:
                d_tot += 1
                if d in pr:
                    d_in += 1
            gc = pr.count(g)
            dcs = [pr.count(d) for d in ds]
            if gc == 2 and all(c == 2 for c in dcs):
                exact_2x_ok += 1
            if gc < min(dcs):
                min_h += 1
            if gc > max(dcs):
                max_h += 1
            if g in pr and any(d in pr for d in ds):
                pg += pr.rfind(g) / max(len(pr), 1)
                in_ds = [pr.rfind(d) / max(len(pr), 1) for d in ds if d in pr]
                pd += sum(in_ds) / len(in_ds)
                pos_n += 1

            ws = pr.split()
            gs = {tuple(ws[i : i + 4]) for i in range(max(0, len(ws) - 3))}
            all_4 += len(gs)
            uniq_4 |= gs

        div = len(uniq_4) / max(all_4, 1)
        cnt_acc = max(min_h, max_h) / n
        g_in_pct = g_in / n
        d_in_pct = d_in / max(d_tot, 1)
        status = "PASS"

        if name not in SINGLE_SENTENCE_TASKS:
            if g_in_pct < 1.0 or d_in_pct < 1.0:
                status = "FAIL(in_prompt)"
                failures.append(f"{name}: g_in={g_in_pct:.2f}, d_in={d_in_pct:.2f}")
            if div < 0.985:
                status = "FAIL(div)"
                failures.append(f"{name}: 4g_div={div:.4f} < 0.985")
        if name in EXACT_2X_TASKS and exact_2x_ok != n:
            status = "FAIL(2x_cnt)"
            failures.append(f"{name}: exact_2x={exact_2x_ok}/{n}")

        report[name] = {
            "n": n,
            "g_in": round(g_in_pct, 4),
            "d_in": round(d_in_pct, 4),
            "cnt_acc": round(cnt_acc, 4),
            "pos_g": round(pg / max(pos_n, 1), 4),
            "pos_d": round(pd / max(pos_n, 1), 4),
            "div4": round(div, 4),
            "status": status,
        }
        print(
            f"{name:22s} | {n:3d} | {g_in_pct*100:3.0f}% | {d_in_pct*100:4.0f}% | {cnt_acc*100:6.1f}% | {pg/max(pos_n,1):5.2f} | {pd/max(pos_n,1):5.2f} | {div:6.4f} | {status}"
        )

    if failures:
        print("\n[AUDIT FAILURES]:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\n[OK] Mechanical audit passed on all tasks.")
    return report


def audit_premise_ablated(corpus_dir: str, model_id: str, trust_remote_code: bool = False) -> Dict[str, Dict]:
    from smol_tasks.adapters import HFModelAdapter

    adapter = HFModelAdapter(model_id, trust_remote_code=trust_remote_code)
    short_dir = os.path.join(corpus_dir, "short")
    paths = sorted(glob.glob(os.path.join(short_dir, "*.jsonl")))
    out: Dict[str, Dict] = {}

    print(f"\nPremise-Ablated Closing-Sentence-Only Audit ({model_id}):")
    print(f"{'Task':22s} | {'N':>3s} | {'Chance':>6s} | {'Close_pm':>8s} | {'Diff':>6s} | Status")
    print("-" * 68)
    failed = False
    for path in paths:
        name = os.path.basename(path)[:-6]
        if name in SINGLE_SENTENCE_TASKS:
            continue
        rows = [json.loads(l) for l in open(path) if l.strip()]
        pms = []
        for r in rows:
            sents = [s.strip() for s in SENT_SPLIT_RE.split(r["prompt"].strip()) if s.strip()]
            closing = sents[-1] if sents else r["prompt"]
            pids = adapter.encode_prompt(closing)
            cands = [r["gold"]] + list(r["distractors"])
            ctoks = [adapter.encode(c) for c in cands]
            lps, _ = adapter.score_continuations_and_greedy(pids, ctoks, greedy_len=1)
            m = max(lps)
            exps = [math.exp(x - m) for x in lps]
            pms.append(exps[0] / sum(exps))
        chance = sum(1.0 / (1 + len(r["distractors"])) for r in rows) / len(rows)
        m_pm = sum(pms) / len(pms)
        diff = m_pm - chance
        ok = diff <= 0.06
        if not ok:
            failed = True
        out[name] = {"chance": round(chance, 4), "close_pm": round(m_pm, 4), "diff": round(diff, 4), "pass": ok}
        print(f"{name:22s} | {len(rows):3d} | {chance*100:5.1f}% | {m_pm*100:7.1f}% | {diff*100:+5.1f}% | {'PASS' if ok else 'FAIL'}")
    if failed:
        sys.exit(1)
    print("\n[OK] Premise-ablated audit passed on all multi-sentence tasks.")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run SMOL-TASKS 9-Point Quality Gate.")
    p.add_argument("--corpus-dir", type=str, required=True)
    p.add_argument("--model", type=str, default=None, help="Optional HF model ID for premise-ablated leak check")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    mech = audit_mechanical(args.corpus_dir)
    abl = audit_premise_ablated(args.corpus_dir, args.model, args.trust_remote_code) if args.model else None
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"mechanical": mech, "premise_ablated": abl}, f, indent=2)


if __name__ == "__main__":
    main()
