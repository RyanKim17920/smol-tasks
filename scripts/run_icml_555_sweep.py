"""
Targeted 5/5/5 ICML Polish Sweep (`run_icml_555_sweep.py`):
  1. `online_olmes`: Budget-matched N=1,536 (6 Online tasks x 256) Pythia-410M trajectory
     alongside existing OLMES (6 suites x 256 = 1,536) for exact 1:1 item-budget parity.
  2. `legacy_smol_norm`: OLMES byte-normalized premise-ablated PM on SMOL-TASKS
     (Qwen3-0.6B + SmolLM2-360M) so Table 1 has zero `---` cells.
  3. `ref150m_v2`: Re-score all 6 saved 150M + 2 65M WSD checkpoints from
     `ryankim17920/modern2026-ref-baselines` on the exact frozen 4,608-item v2 corpus.
  4. `solvability_14b`: Solvability proof on the 5 flat-at-chance tasks
     (spatial_frame, multihop_{3,4,6,8}hop) using Qwen3-14B-Base (zero-format, N=256)
     and Qwen3-8B (CoT thinking, N=64/task).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from smol_tasks.adapters import HFModelAdapter
from smol_tasks.types import TaskItem

ONLINE_6 = [
    "split_elimination",
    "realistic_retrieval",
    "negation_retraction",
    "container_state",
    "reversal_curse",
    "physical_affordance",
]

FIVE_FLAT = [
    "spatial_frame",
    "multihop_3hop",
    "multihop_4hop",
    "multihop_6hop",
    "multihop_8hop",
]

ALL_18 = [
    "realistic_retrieval", "physical_affordance", "analogical_transfer",
    "container_state", "reversal_curse", "split_elimination",
    "negation_retraction", "conditional_modus", "transitive_order",
    "number_pattern", "rule_induction", "set_membership",
    "spatial_frame", "multihop_bridge",
    "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop",
]

MULTI_SENT_15 = [t for t in ALL_18 if t not in ("physical_affordance", "analogical_transfer", "number_pattern")]


def ensure_frozen_corpus() -> None:
    short_dir = ROOT / "corpus" / "v1_authored" / "short"
    if short_dir.exists() and len(list(short_dir.glob("*.jsonl"))) >= 18:
        return
    from huggingface_hub import snapshot_download
    print("[setup] Downloading frozen 4,608-item short corpus from HF ryankim17920/smol-tasks...", flush=True)
    short_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="ryankim17920/smol-tasks",
        repo_type="dataset",
        allow_patterns=["short/*.jsonl"],
        local_dir=str(short_dir.parent),
    )


def load_frozen_items(task_name: str, limit: int = 256) -> List[TaskItem]:
    ensure_frozen_corpus()
    fp = ROOT / "corpus" / "v1_authored" / "short" / f"{task_name}.jsonl"
    items: List[TaskItem] = []
    with open(fp, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            r = json.loads(line)
            items.append(
                TaskItem(
                    task_name=task_name,
                    family=r.get("family", ""),
                    item_id=i,
                    length_tier="short",
                    prompt=r["prompt"],
                    gold=r["gold"],
                    distractors=r["distractors"],
                    metadata=r.get("metadata", {}),
                )
            )
    return items


def score_items_pm_choice(adapter, items: List[TaskItem], byte_norm: bool = False) -> Dict[str, float]:
    pms: List[float] = []
    accs: List[float] = []
    bpbs: List[float] = []
    for it in items:
        cands = [it.gold, *it.distractors]
        p_ids = adapter.encode(it.prompt)
        c_ids = [adapter.encode(c) for c in cands]
        lps, _ = adapter.score_continuations_and_greedy(p_ids, c_ids, greedy_len=0)
        if byte_norm:
            norm_lps = [lp / max(1, len(c.encode("utf-8"))) for lp, c in zip(lps, cands)]
        else:
            norm_lps = lps
        m = max(norm_lps)
        exps = [math.exp(x - m) for x in norm_lps]
        pm = exps[0] / sum(exps)
        acc = 1.0 if norm_lps[0] == max(norm_lps) else 0.0
        bpb = (-lps[0] / math.log(2.0)) / max(1, len(it.gold.encode("utf-8")))
        pms.append(pm)
        accs.append(acc)
        bpbs.append(bpb)
    arr_pm = np.array(pms)
    arr_acc = np.array(accs)
    return {
        "n": len(items),
        "pm": float(arr_pm.mean()),
        "pm_se": float(arr_pm.std(ddof=1) / math.sqrt(len(arr_pm))),
        "acc": float(arr_acc.mean()),
        "acc_se": float(arr_acc.std(ddof=1) / math.sqrt(len(arr_acc))),
        "bpb": float(np.mean(bpbs)),
    }


def run_online_olmes(out_dir: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revs = ["step1000", "step8000", "step16000", "step32000", "step64000", "step143000"]
    items_all = []
    for tk in ONLINE_6:
        items_all.extend(load_frozen_items(tk, limit=256))
    assert len(items_all) == 1536

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for rev in revs:
        t0 = time.time()
        print(f"[online_olmes] Pythia-410M @ {rev} (N=1536)...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            "EleutherAI/pythia-410m", revision=rev, torch_dtype=torch.float32
        ).to(device)
        model.eval()
        pms, accs, bpbs = [], [], []
        with torch.no_grad():
            for it in items_all:
                cands = [it.gold, *it.distractors]
                p_ids = tok.encode(it.prompt, add_special_tokens=True)
                c_ids = [tok.encode(c, add_special_tokens=False) for c in cands]
                x = torch.tensor([p_ids], device=device)
                first_lp = F.log_softmax(model(input_ids=x, use_cache=False).logits[0, -1].float(), dim=-1)
                lps = []
                for ctok in c_ids:
                    if not ctok:
                        lps.append(-1e9)
                        continue
                    lp = float(first_lp[ctok[0]].item())
                    if len(ctok) > 1:
                        full = torch.tensor([p_ids + ctok], device=device)
                        fo = model(input_ids=full, use_cache=False).logits[0]
                        start = len(p_ids) - 1
                        for j, tid in enumerate(ctok):
                            if j == 0:
                                continue
                            lp += float(F.log_softmax(fo[start + j].float(), dim=-1)[tid].item())
                    lps.append(lp)
                m = max(lps)
                exps = [math.exp(v - m) for v in lps]
                pms.append(exps[0] / sum(exps))
                accs.append(1.0 if lps[0] == max(lps) else 0.0)
                bpbs.append((-lps[0] / math.log(2.0)) / max(1, len(it.gold.encode("utf-8"))))
        arr_pm = np.array(pms)
        arr_acc = np.array(accs)
        res = {
            "revision": rev,
            "n": len(items_all),
            "pm": float(arr_pm.mean()),
            "pm_se": float(arr_pm.std(ddof=1) / math.sqrt(len(arr_pm))),
            "acc": float(arr_acc.mean()),
            "acc_se": float(arr_acc.std(ddof=1) / math.sqrt(len(arr_acc))),
            "bpb": float(np.mean(bpbs)),
        }
        rows.append(res)
        print(f"  -> Online-6 PM={res['pm']*100:.2f}±{res['pm_se']*100:.2f}%, Acc={res['acc']*100:.2f}±{res['acc_se']*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    out = {"model": "EleutherAI/pythia-410m", "tasks": ONLINE_6, "n_items": 1536, "trajectory": rows}
    out_path = out_dir / "pythia410m_online1536_vs_olmes.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[online_olmes] Saved {out_path}", flush=True)


def run_legacy_smol_norm(out_dir: Path) -> None:
    out = {}
    for label, model_id in [("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base"), ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M")]:
        print(f"[legacy_smol_norm] {model_id} on 15 multi-sentence close-only tasks...", flush=True)
        adapter = HFModelAdapter(model_id, dtype="bfloat16")
        per_task = {}
        raw_pms, norm_pms, chances = [], [], []
        for tk in MULTI_SENT_15:
            items = load_frozen_items(tk, limit=256)
            abl_items = []
            for it in items:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", it.prompt.strip()) if s.strip()]
                close_only = sents[-1] if sents else it.prompt
                abl_items.append(
                    TaskItem(
                        task_name=it.task_name, family=it.family, item_id=it.item_id,
                        length_tier="short", prompt=close_only, gold=it.gold,
                        distractors=it.distractors, metadata=it.metadata,
                    )
                )
            r_raw = score_items_pm_choice(adapter, abl_items, byte_norm=False)
            r_norm = score_items_pm_choice(adapter, abl_items, byte_norm=True)
            ch = float(np.mean([1.0 / (1 + len(it.distractors)) for it in abl_items]))
            per_task[tk] = {"chance": ch, "raw_pm": r_raw["pm"], "norm_pm": r_norm["pm"]}
            raw_pms.append(r_raw["pm"])
            norm_pms.append(r_norm["pm"])
            chances.append(ch)
        out[label] = {
            "model": model_id,
            "mean_chance": float(np.mean(chances)),
            "mean_raw_pm": float(np.mean(raw_pms)),
            "mean_norm_pm": float(np.mean(norm_pms)),
            "diff_raw": float(np.mean(raw_pms) - np.mean(chances)),
            "diff_norm": float(np.mean(norm_pms) - np.mean(chances)),
            "tasks": per_task,
        }
        print(f"  -> {label}: chance={out[label]['mean_chance']*100:.2f}%, raw={out[label]['mean_raw_pm']*100:.2f}%, norm={out[label]['mean_norm_pm']*100:.2f}%", flush=True)
        del adapter
        torch.cuda.empty_cache()

    out_path = out_dir / "smol_norm_ablated.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[legacy_smol_norm] Saved {out_path}", flush=True)


def run_ref150m_v2(out_dir: Path) -> None:
    import tiktoken
    from huggingface_hub import hf_hub_download
    from train_ref_baseline import ModelCfg, RefLM, RefLMAdapter

    enc = tiktoken.get_encoding("gpt2")

    ckpts = [
        ("ref65m_vanilla2017_20tpp", "65m/vanilla2017_20tpp.pt"),
        ("ref65m_modern2026_20tpp", "65m/modern2026_20tpp.pt"),
        ("ref150m_vanilla2017_20tpp", "150m/vanilla2017_20tpp.pt"),
        ("ref150m_vanilla2017_30tpp", "150m/vanilla2017_30tpp.pt"),
        ("ref150m_vanilla2017_40tpp", "150m/vanilla2017_40tpp.pt"),
        ("ref150m_modern2026_20tpp", "150m/modern2026_20tpp.pt"),
        ("ref150m_modern2026_30tpp", "150m/modern2026_30tpp.pt"),
        ("ref150m_modern2026_40tpp", "150m/modern2026_40tpp.pt"),
    ]
    all_task_items = {tk: load_frozen_items(tk, limit=256) for tk in ALL_18}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for name, repo_file in ckpts:
        t0 = time.time()
        print(f"[ref150m_v2] Evaluating {name} ({repo_file}) on frozen 4,608-item v2 corpus...", flush=True)
        local_pt = hf_hub_download(repo_id="ryankim17920/modern2026-ref-baselines", filename=repo_file)
        ckpt = torch.load(local_pt, map_location="cpu", weights_only=False)
        cfg = ModelCfg(**ckpt["cfg"])
        model = RefLM(cfg).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        adapter = RefLMAdapter(model, enc, device=device)

        per_task = {}
        for tk in ALL_18:
            per_task[tk] = score_items_pm_choice(adapter, all_task_items[tk], byte_norm=False)
        all18_pm = float(np.mean([per_task[tk]["pm"] for tk in ALL_18]))
        all18_acc = float(np.mean([per_task[tk]["acc"] for tk in ALL_18]))
        all18_bpb = float(np.mean([per_task[tk]["bpb"] for tk in ALL_18]))
        online_pm = float(np.mean([per_task[tk]["pm"] for tk in ONLINE_6]))
        summary = ckpt.get("summary", {})
        results[name] = {
            "repo_file": repo_file,
            "final_val_nll": summary.get("final_val_nll"),
            "all18_pm": all18_pm,
            "all18_acc": all18_acc,
            "all18_bpb": all18_bpb,
            "online_pm": online_pm,
            "per_task": per_task,
        }
        print(f"  -> {name}: All-18 PM={all18_pm*100:.2f}%, Online PM={online_pm*100:.2f}%, Acc={all18_acc*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del adapter, model, ckpt
        torch.cuda.empty_cache()

    out_path = out_dir / "ref_baselines_v2_4608.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[ref150m_v2] Saved {out_path}", flush=True)


def run_solvability_14b(out_dir: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out: Dict[str, object] = {"tasks": FIVE_FLAT}

    # 1. Qwen3-14B-Base (zero-format continuation, N=256/task)
    print("[solvability_14b] Loading Qwen/Qwen3-14B-Base (device_map=auto, bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B-Base")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-14B-Base", torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    base_res = {}
    for tk in FIVE_FLAT:
        items = load_frozen_items(tk, limit=256)
        pms, accs = [], []
        for it in items:
            cands = [it.gold, *it.distractors]
            p_ids = tok.encode(it.prompt, add_special_tokens=True)
            c_ids = [tok.encode(c, add_special_tokens=False) for c in cands]
            # Fast single-prefill scoring via past_key_values
            with torch.no_grad():
                x = torch.tensor([p_ids], device=model.device)
                o = model(input_ids=x, use_cache=True)
                first_lp = F.log_softmax(o.logits[0, -1].float(), dim=-1)
                pkv = o.past_key_values
                lps = []
                for ctok in c_ids:
                    if not ctok:
                        lps.append(-1e9)
                        continue
                    lp = float(first_lp[ctok[0]].item())
                    if len(ctok) > 1:
                        # Score remaining tokens without mutating shared cache
                        full = torch.tensor([p_ids + ctok], device=model.device)
                        fo = model(input_ids=full, use_cache=False)
                        start = len(p_ids) - 1
                        for j, tid in enumerate(ctok):
                            if j == 0:
                                continue
                            lp += float(F.log_softmax(fo.logits[0, start + j].float(), dim=-1)[tid].item())
                    lps.append(lp)
            m = max(lps)
            exps = [math.exp(v - m) for v in lps]
            pms.append(exps[0] / sum(exps))
            accs.append(1.0 if lps[0] == max(lps) else 0.0)
        ch = float(np.mean([1.0 / (1 + len(it.distractors)) for it in items]))
        base_res[tk] = {
            "n": len(items),
            "chance": ch,
            "pm": float(np.mean(pms)),
            "pm_se": float(np.std(pms, ddof=1) / math.sqrt(len(pms))),
            "acc": float(np.mean(accs)),
            "acc_se": float(np.std(accs, ddof=1) / math.sqrt(len(accs))),
        }
        print(f"  [Qwen3-14B-Base] {tk}: PM={base_res[tk]['pm']*100:.1f}±{base_res[tk]['pm_se']*100:.1f}%, Acc={base_res[tk]['acc']*100:.1f}% (chance={ch*100:.1f}%)", flush=True)
    out["qwen3_14b_base"] = base_res
    del model, tok
    torch.cuda.empty_cache()

    # 2. Qwen3-8B with CoT scratchpad (N=64/task, batched B=16 for ~10x speedup)
    print("[solvability_14b] Loading Qwen/Qwen3-8B for batched CoT solvability check (N=64/task, B=16)...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    cot_res = {}
    batch_size = 16
    for tk in FIVE_FLAT:
        items = load_frozen_items(tk, limit=64)
        correct = 0
        texts = []
        for it in items:
            cands = sorted([it.gold.strip(), *(d.strip() for d in it.distractors)])
            user_msg = (
                f"Read the passage carefully and determine the exact word or phrase that completes the final sentence.\n\n"
                f"Passage:\n{it.prompt}\n\n"
                f"Possible completions: {', '.join(cands)}\n"
                f"Think step by step, then end your response with `FINAL: <answer>`."
            )
            messages = [{"role": "user", "content": user_msg}]
            texts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True))
        for start in range(0, len(items), batch_size):
            batch_texts = texts[start : start + batch_size]
            batch_items = items[start : start + batch_size]
            inp = tok(batch_texts, return_tensors="pt", padding=True).to(model.device)
            in_len = inp.input_ids.shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **inp, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id
                )
            for j, it in enumerate(batch_items):
                reply = tok.decode(gen[j][in_len:], skip_special_tokens=True)
                m_fin = re.findall(r"FINAL:\s*([^\n\.]+)", reply, flags=re.I)
                pred = m_fin[-1].strip().lower() if m_fin else (reply.strip().lower().splitlines()[-1] if reply.strip() else "")
                gold_low = it.gold.strip().lower()
                hit = (gold_low == pred) or (gold_low in pred and not any(d.strip().lower() in pred for d in it.distractors))
                if hit:
                    correct += 1
        ch = float(np.mean([1.0 / (1 + len(it.distractors)) for it in items]))
        acc = correct / len(items)
        se = math.sqrt(acc * (1.0 - acc) / len(items))
        cot_res[tk] = {"n": len(items), "chance": ch, "acc": acc, "acc_se": se}
        print(f"  [Qwen3-8B CoT] {tk}: Acc={acc*100:.1f}±{se*100:.1f}% (chance={ch*100:.1f}%)", flush=True)
    out["qwen3_8b_cot"] = cot_res

    out_path = out_dir / "solvability_5tasks_14b_cot.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[solvability_14b] Saved {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "online_olmes", "legacy_smol_norm", "ref150m_v2", "solvability_14b"], default="all")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "paper_v2_256" / "diagnostics"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = ["online_olmes", "legacy_smol_norm", "ref150m_v2", "solvability_14b"] if args.mode == "all" else [args.mode]
    for m in modes:
        if m == "online_olmes":
            run_online_olmes(out_dir)
        elif m == "legacy_smol_norm":
            run_legacy_smol_norm(out_dir)
        elif m == "ref150m_v2":
            run_ref150m_v2(out_dir)
        elif m == "solvability_14b":
            run_solvability_14b(out_dir)
    (out_dir / "icml_555_done.jsonl").write_text(json.dumps({"status": "ok", "modes": modes}) + "\n")
    print("[ALL DONE] Wrote icml_555_done.jsonl", flush=True)


if __name__ == "__main__":
    main()
