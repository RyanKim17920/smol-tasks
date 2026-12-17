"""Held-out (non-Qwen) premise-ablated closing-sentence-only audit across all 15 multi-sentence tasks (N=256)."""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CDIR = ROOT / "corpus/v1_authored/short"
OUT = ROOT / "results/paper_v2_256/diagnostics/premise_ablated_heldout_smollm2_360m.json"

MULTI_TASKS = [
    "conditional_modus", "container_state", "multihop_3hop", "multihop_4hop",
    "multihop_6hop", "multihop_8hop", "multihop_bridge", "negation_retraction",
    "realistic_retrieval", "reversal_curse", "rule_induction", "set_membership",
    "spatial_frame", "split_elimination", "transitive_order",
]


def _split_sents(text: str) -> list[str]:
    return [
        s.strip()
        for s in re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bMrs)(?<=[.!?])\s+", text.strip())
        if s.strip()
    ]


@torch.inference_mode()
def main() -> None:
    model_id = "HuggingFaceTB/SmolLM2-360M"
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "mps" else (torch.bfloat16 if device == "cuda" else torch.float32)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True).to(device).eval()
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    report: dict[str, dict] = {}
    bs = 16
    for name in MULTI_TASKS:
        rows = [json.loads(line) for line in open(CDIR / f"{name}.jsonl") if line.strip()]
        seqs: list[tuple[int, int, list[int], int, int]] = []
        for idx, r in enumerate(rows):
            sents = _split_sents(r["prompt"])
            closing = sents[-1] if sents else r["prompt"]
            pids = bos + tok.encode(closing, add_special_tokens=False)
            cands = [r["gold"]] + list(r["distractors"])
            for ci, c in enumerate(cands):
                cids = tok.encode(" " + c.lstrip(), add_special_tokens=False)
                if not cids:
                    cids = tok.encode(c, add_special_tokens=False)
                seqs.append((idx, ci, pids + cids, len(pids), len(cids)))

        lps_by_item: list[list[float]] = [[] for _ in rows]
        for start in range(0, len(seqs), bs):
            chunk = seqs[start : start + bs]
            max_len = max(len(x[2]) for x in chunk)
            input_ids = torch.full((len(chunk), max_len), tok.pad_token_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for row_i, (_, _, full_ids, _, _) in enumerate(chunk):
                L = len(full_ids)
                input_ids[row_i, :L] = torch.tensor(full_ids, dtype=torch.long, device=device)
                attn[row_i, :L] = 1
            logits = model(input_ids=input_ids, attention_mask=attn).logits
            for row_i, (item_i, _, full_ids, p_len, c_len) in enumerate(chunk):
                sl = logits[row_i, p_len - 1 : p_len - 1 + c_len].float()
                lp = F.log_softmax(sl, dim=-1)
                tgt = torch.tensor(full_ids[p_len : p_len + c_len], dtype=torch.long, device=device)
                score = float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item())
                lps_by_item[item_i].append(score)

        pms, chs = [], []
        for lps in lps_by_item:
            m = max(lps)
            exps = [math.exp(x - m) for x in lps]
            pms.append(exps[0] / sum(exps))
            chs.append(1.0 if lps[0] > max(lps[1:]) else 0.0)
        chance = sum(1.0 / (1 + len(r["distractors"])) for r in rows) / len(rows)
        close_pm = sum(pms) / len(pms)
        report[name] = {
            "n": len(rows),
            "chance": round(chance, 4),
            "close_pm": round(close_pm, 4),
            "diff": round(close_pm - chance, 4),
            "close_acc_choice": round(sum(chs) / len(chs), 4),
        }
        print(f"[HELDOUT SmolLM2-360M {name:20s}] chance={chance*100:4.1f}% close_pm={close_pm*100:5.1f}% diff={(close_pm-chance)*100:+5.1f}%", flush=True)
        if device == "mps":
            torch.mps.empty_cache()

    mean_ch = sum(v["chance"] for v in report.values()) / len(report)
    mean_pm = sum(v["close_pm"] for v in report.values()) / len(report)
    mean_abs = sum(abs(v["diff"]) for v in report.values()) / len(report)
    out = {
        "model": model_id,
        "role": "held_out_non_qwen_premise_ablated_audit",
        "device": device,
        "elapsed_s": round(time.time() - t0, 1),
        "summary": {
            "n_tasks": len(report),
            "n_items": sum(v["n"] for v in report.values()),
            "mean_chance": round(mean_ch, 4),
            "mean_close_pm": round(mean_pm, 4),
            "mean_diff": round(mean_pm - mean_ch, 4),
            "mean_abs_diff": round(mean_abs, 4),
            "min_diff": round(min(v["diff"] for v in report.values()), 4),
            "max_diff": round(max(v["diff"] for v in report.values()), 4),
        },
        "tasks": report,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT} in {out['elapsed_s']}s | mean_diff={out['summary']['mean_diff']*100:+.2f}% mean_abs={mean_abs*100:.2f}%")


if __name__ == "__main__":
    main()
