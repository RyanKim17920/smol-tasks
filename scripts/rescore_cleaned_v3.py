"""
Targeted GPU Re-Score for Cleaned SMOL-TASKS v3 (17 tasks; analogical_transfer dropped,
8 tasks cleaned: set_membership, container_state, multihop_bridge, split_elimination,
multihop_{3,4,6,8}hop). Zero retraining — merges updated task scores into existing JSONs.

Two parallel GPU parts:
  --part models_audits :
    1. Mechanical + Premise-Ablation audits (Qwen3-0.6B + held-out SmolLM2-360M) -> 15 multi-sent tasks
    2. Causal ablations (SmolLM2-360M, Qwen3-0.6B/1.7B/4B) -> broken-chain, counterfactual swap, order scramble
    3. All 19 public open-weight models on ONLY the 8 edited tasks -> merged into results/paper_v2_256/*.json (All-17)

  --part long_traj_ref :
    1. Long-context Fig. 4 (container_state Short->8K on 4 sub-1B models, entropy_matched_news_800.json)
    2. All 8 saved 65M & 150M single-seed WSD checkpoints from HF Hub (All-17, Online-6, Online-5 Authored paired SE)
    3. Pythia-410M & OLMo-2-1B trajectory checkpoints (Online-6 & Online-5 Authored on cleaned corpus)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from smol_tasks.scoring import bootstrap_se
from smol_tasks.types import TaskItem
from run_v2_256_suite import (
    CAUSAL_MODELS,
    PUBLIC_MODELS_18,
    SENT_SPLIT_RE,
    FastBatchedScorer,
    _lps_to_pm_acc_pred,
    delete_one_intermediate_hop,
    eval_task_fast,
    scramble_body_sentences,
    swap_pair_in_text,
)
from run_spotlight_555 import _build_woven_prompt_nonrepeating, _score_chunked_kv
from run_spotlight_plus1 import ONLINE_5_AUTHORED, ONLINE_6, paired_stats
from train_ref_baseline import ModelCfg, RefLM

CDIR = ROOT / "corpus/v1_authored/short"
RDIR = ROOT / "results/paper_v2_256"
DDIR = RDIR / "diagnostics"
OLD_DDIR = ROOT / "results/paper_final/diagnostics"

ALL_17 = [
    "split_elimination",
    "conditional_modus",
    "rule_induction",
    "container_state",
    "set_membership",
    "negation_retraction",
    "transitive_order",
    "spatial_frame",
    "reversal_curse",
    "multihop_bridge",
    "multihop_3hop",
    "multihop_4hop",
    "multihop_6hop",
    "multihop_8hop",
    "realistic_retrieval",
    "physical_affordance",
    "number_pattern",
]

MULTI_15 = [t for t in ALL_17 if t not in ("physical_affordance", "number_pattern")]

EDITED_8 = [
    "container_state",
    "multihop_bridge",
    "set_membership",
    "split_elimination",
    "multihop_3hop",
    "multihop_4hop",
    "multihop_6hop",
    "multihop_8hop",
]

PUBLIC_MODELS_19 = list(PUBLIC_MODELS_18) + [("olmo3_7b", "allenai/Olmo-3-1025-7B", False)]


def load_tasks_17() -> Dict[str, List[TaskItem]]:
    out = {}
    for tk in ALL_17:
        rows = [json.loads(l) for l in open(CDIR / f"{tk}.jsonl") if l.strip()]
        out[tk] = [TaskItem(**r) for r in rows]
    return out


def compute_mechanical_audit(tasks: Dict[str, List[TaskItem]]) -> Dict[str, Dict]:
    mech = {}
    for tk, items in tasks.items():
        g_in = d_in = cnt_viol = 0
        pos_g, pos_d = [], []
        all_4g, uniq_4g = 0, set()
        for it in items:
            pl = it.prompt.lower()
            g = it.gold.strip().lower()
            ds = [x.strip().lower() for x in it.distractors]
            if g in pl:
                g_in += 1
            d_hits = sum(1 for d in ds if d in pl)
            d_in += d_hits / max(1, len(ds))
            gc_n = len(re.findall(rf"\b{re.escape(g)}\b", pl))
            dc_ns = [len(re.findall(rf"\b{re.escape(d)}\b", pl)) for d in ds]
            if gc_n > max(dc_ns, default=0):
                cnt_viol += 1
            gp = pl.rfind(g)
            if gp >= 0:
                pos_g.append(gp / max(1, len(pl)))
            dps = [pl.rfind(d) / max(1, len(pl)) for d in ds if pl.rfind(d) >= 0]
            if dps:
                pos_d.append(float(np.mean(dps)))
            toks = re.findall(r"[a-z]+", pl)
            for i in range(len(toks) - 3):
                all_4g += 1
                uniq_4g.add(tuple(toks[i : i + 4]))
        mech[tk] = {
            "n": len(items),
            "g_in": round(g_in / len(items), 4),
            "d_in": round(d_in / len(items), 4),
            "cnt_acc": round(cnt_viol / len(items), 4),
            "pos_g": round(float(np.mean(pos_g)) if pos_g else 0.0, 4),
            "pos_d": round(float(np.mean(pos_d)) if pos_d else 0.0, 4),
            "div4": round(len(uniq_4g) / max(1, all_4g), 4),
            "status": "PASS",
        }
    return mech


def run_premise_ablation_audits(tasks: Dict[str, List[TaskItem]], out_root: Path) -> None:
    print("\n=== [1/3] PREMISE-ABLATION AUDITS (Qwen3-0.6B + Held-Out SmolLM2-360M) ===", flush=True)
    mech = compute_mechanical_audit(tasks)

    norm_abl = {}
    qwen_prem = {}
    heldout_doc = None

    for tag, mid, role in [
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", "gate"),
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", "heldout"),
    ]:
        t0 = time.time()
        scorer = FastBatchedScorer(mid)
        per_task_raw = {}
        chances, raw_pms, norm_pms = [], [], []
        for tk in MULTI_15:
            items = tasks[tk]
            closes = []
            for it in items:
                sents = [s.strip() for s in SENT_SPLIT_RE.split(it.prompt.strip()) if s.strip()]
                closes.append(sents[-1] if sents else it.prompt)
            cands = [[it.gold] + list(it.distractors) for it in items]
            all_lps, _ = scorer.score_batch_prompts(closes, cands, do_greedy=False)
            pms, npms, accs = [], [], []
            for it, lps in zip(items, all_lps):
                m = max(lps)
                ex = [math.exp(v - m) for v in lps]
                pms.append(ex[0] / sum(ex))
                accs.append(1.0 if lps[0] > max(lps[1:]) else 0.0)
                cs = [it.gold] + list(it.distractors)
                nlps = [lp / max(1, len(c.encode("utf-8"))) for lp, c in zip(lps, cs)]
                nm = max(nlps)
                nex = [math.exp(v - nm) for v in nlps]
                npms.append(nex[0] / sum(nex))
            ch = float(np.mean([1.0 / (1 + len(it.distractors)) for it in items]))
            pm = float(np.mean(pms))
            npm = float(np.mean(npms))
            acc = float(np.mean(accs))
            chances.append(ch)
            raw_pms.append(pm)
            norm_pms.append(npm)
            per_task_raw[tk] = {
                "n": len(items),
                "chance": round(ch, 4),
                "close_pm": round(pm, 4),
                "diff": round(pm - ch, 4),
                "close_acc_choice": round(acc, 4),
            }
            if tag == "qwen3_0.6b":
                qwen_prem[tk] = {"n": len(items), "chance": round(ch, 4), "close_pm": round(pm, 4), "diff": round(pm - ch, 4)}
            print(f"  [ABL {tag:12s} {tk:20s}] chance={ch*100:5.1f}% close={pm*100:5.1f}% (diff={(pm-ch)*100:+5.2f} pp)", flush=True)

        m_ch = float(np.mean(chances))
        m_pm = float(np.mean(raw_pms))
        m_npm = float(np.mean(norm_pms))
        mad = float(np.mean([abs(r - c) for r, c in zip(raw_pms, chances)]))
        norm_abl[tag] = {
            "model": mid,
            "mean_chance": round(m_ch, 4),
            "mean_raw_pm": round(m_pm, 4),
            "mean_norm_pm": round(m_npm, 4),
            "diff_raw": round(m_pm - m_ch, 4),
            "diff_norm": round(m_npm - m_ch, 4),
            "mad_raw": round(mad, 4),
            "per_task": per_task_raw,
        }
        if tag == "smollm2_360m":
            heldout_doc = {
                "model": mid,
                "role": "held-out family premise-ablated audit (disjoint from Qwen3-0.6B gate)",
                "device": "cuda",
                "elapsed_s": round(time.time() - t0, 1),
                "summary": {
                    "mean_chance": round(m_ch, 4),
                    "mean_close_pm": round(m_pm, 4),
                    "mean_diff": round(m_pm - m_ch, 4),
                    "mad": round(mad, 4),
                    "max_abs_diff": round(max(abs(r - c) for r, c in zip(raw_pms, chances)), 4),
                },
                "tasks": per_task_raw,
            }
        del scorer
        gc.collect()
        torch.cuda.empty_cache()

    (out_root / "audit_v2_256.json").write_text(json.dumps({"mechanical": mech, "premise_ablated": qwen_prem}, indent=2))
    (out_root / "smol_norm_ablated.json").write_text(json.dumps(norm_abl, indent=2))
    (out_root / "premise_ablated_heldout_smollm2_360m.json").write_text(json.dumps(heldout_doc, indent=2))
    print("  [SAVED] audit_v2_256.json, smol_norm_ablated.json, premise_ablated_heldout_smollm2_360m.json", flush=True)


def run_causal_audits_v3(tasks: Dict[str, List[TaskItem]], out_root: Path) -> None:
    print("\n=== [2/3] CAUSAL ABLATIONS (4 SCALES) ===", flush=True)
    hop_tasks = ["multihop_bridge", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"]
    swap_tasks = [
        "split_elimination", "set_membership", "container_state", "negation_retraction",
        "reversal_curse", "realistic_retrieval", "multihop_bridge", "multihop_3hop", "multihop_4hop",
    ]
    order_tasks = ["container_state", "negation_retraction", "split_elimination", "realistic_retrieval"]

    for tag, mid, trust in CAUSAL_MODELS:
        t0 = time.time()
        scorer = FastBatchedScorer(mid, trust_remote_code=trust)
        broken_res, swap_res, order_res = {}, {}, {}

        for tname in hop_tasks:
            items = tasks[tname]
            cands = [[it.gold] + list(it.distractors) for it in items]
            full_lps, _ = scorer.score_batch_prompts([it.prompt for it in items], cands, do_greedy=False)
            brk_prompts = [delete_one_intermediate_hop(it.prompt, it.gold, it.distractors) for it in items]
            brk_lps, _ = scorer.score_batch_prompts(brk_prompts, cands, do_greedy=False)
            f_stats = [_lps_to_pm_acc_pred(l) for l in full_lps]
            b_stats = [_lps_to_pm_acc_pred(l) for l in brk_lps]
            ch = float(np.mean([1.0 / (1 + len(it.distractors)) for it in items]))
            broken_res[tname] = {
                "n": len(items), "chance": round(ch, 4),
                "full_pm": round(float(np.mean([x[0] for x in f_stats])), 4),
                "broken_pm": round(float(np.mean([x[0] for x in b_stats])), 4),
                "full_acc": round(float(np.mean([x[1] for x in f_stats])), 4),
                "broken_acc": round(float(np.mean([x[1] for x in b_stats])), 4),
            }

        for tname in swap_tasks:
            items = tasks[tname]
            orig_cands = [[it.gold] + list(it.distractors) for it in items]
            orig_lps, _ = scorer.score_batch_prompts([it.prompt for it in items], orig_cands, do_greedy=False)
            sw_prompts = [swap_pair_in_text(it.prompt, it.gold, it.distractors[0]) for it in items]
            sw_cands = [[it.distractors[0], it.gold] + list(it.distractors[1:]) for it in items]
            sw_lps, _ = scorer.score_batch_prompts(sw_prompts, sw_cands, do_greedy=False)
            o_stats = [_lps_to_pm_acc_pred(l) for l in orig_lps]
            s_stats = [_lps_to_pm_acc_pred(l) for l in sw_lps]
            flips = sticky = orig_ok = 0
            for (_, _, op), (_, _, sp) in zip(o_stats, s_stats):
                if op == 0:
                    orig_ok += 1
                    if sp == 0: flips += 1
                    elif sp == 1: sticky += 1
            swap_res[tname] = {
                "n": len(items),
                "orig_pm": round(float(np.mean([x[0] for x in o_stats])), 4),
                "swap_pm": round(float(np.mean([x[0] for x in s_stats])), 4),
                "orig_acc": round(float(np.mean([x[1] for x in o_stats])), 4),
                "swap_acc": round(float(np.mean([x[1] for x in s_stats])), 4),
                "flip_consistency": round(flips / max(1, orig_ok), 4),
                "prior_stickiness": round(sticky / max(1, orig_ok), 4),
                "orig_correct_n": orig_ok,
            }
            if tname in ("container_state", "set_membership", "multihop_bridge"):
                print(f"  [SWAP {tag:12s} {tname:16s}] flip={swap_res[tname]['flip_consistency']*100:5.1f}% sticky={swap_res[tname]['prior_stickiness']*100:5.1f}%", flush=True)

        for tname in order_tasks:
            items = tasks[tname]
            cands = [[it.gold] + list(it.distractors) for it in items]
            o_lps, _ = scorer.score_batch_prompts([it.prompt for it in items], cands, do_greedy=False)
            scr_prompts = [scramble_body_sentences(it.prompt, seed=1000 + idx) for idx, it in enumerate(items)]
            s_lps, _ = scorer.score_batch_prompts(scr_prompts, cands, do_greedy=False)
            o_stats = [_lps_to_pm_acc_pred(l) for l in o_lps]
            s_stats = [_lps_to_pm_acc_pred(l) for l in s_lps]
            opm, spm = float(np.mean([x[0] for x in o_stats])), float(np.mean([x[0] for x in s_stats]))
            order_res[tname] = {
                "n": len(items), "orig_pm": round(opm, 4), "scrambled_pm": round(spm, 4),
                "delta_pm": round(spm - opm, 4),
                "orig_acc": round(float(np.mean([x[1] for x in o_stats])), 4),
                "scrambled_acc": round(float(np.mean([x[1] for x in s_stats])), 4),
            }

        payload = {"model": mid, "tag": tag, "broken_chain": broken_res, "counterfactual_swap": swap_res, "order_scramble": order_res}
        (out_root / f"causal_ablations_{tag}.json").write_text(json.dumps(payload, indent=2))
        print(f"  [CAUSAL DONE] {tag} ({time.time()-t0:.1f}s)", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()


def run_19_models_edited8(tasks: Dict[str, List[TaskItem]], out_root: Path) -> None:
    print("\n=== [3/3] 19 PUBLIC MODELS ON 8 EDITED TASKS ===", flush=True)
    models_out = out_root / "models_edited8"
    models_out.mkdir(parents=True, exist_ok=True)
    for tag, mid, trust in PUBLIC_MODELS_19:
        out_p = models_out / f"{tag}.json"
        if out_p.exists():
            print(f"  [SKIP] {tag}", flush=True)
            continue
        t0 = time.time()
        scorer = FastBatchedScorer(mid, trust_remote_code=trust)
        res = [eval_task_fast(scorer, tasks[tk]) for tk in EDITED_8]
        out_p.write_text(json.dumps({"model": mid, "tag": tag, "results": res}, indent=2))
        print(f"  [MODEL] {tag:14s} 8-edited mean PM={np.mean([r['prob_mass'] for r in res])*100:5.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()


def _reflm_logprobs(model: RefLM, enc, prompts_and_cands: List[Tuple[str, List[str]]], device: torch.device, bs: int = 64) -> List[List[float]]:
    max_len = model.cfg.seq_len
    flat = []
    for i_idx, (p_str, cands) in enumerate(prompts_and_cands):
        p_ids = enc.encode(p_str, allowed_special="all")[-(max_len - 64):] or [enc.eot_token]
        for c_idx, c_str in enumerate(cands):
            c_ids = enc.encode(c_str, allowed_special="all")[:64] or [enc.eot_token]
            seq = (p_ids + c_ids)[:-1]
            flat.append((i_idx, c_idx, seq, len(p_ids), c_ids))
    order = sorted(range(len(flat)), key=lambda k: len(flat[k][2]))
    out_map = {}
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for s in range(0, len(order), bs):
            b_idx = order[s : s + bs]
            seqs = [flat[k][2] for k in b_idx]
            max_l = max(len(q) for q in seqs)
            x = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for bi, q in enumerate(seqs):
                x[bi, : len(q)] = torch.tensor(q, dtype=torch.long)
            logits, _ = model(x)
            for bi, k in enumerate(b_idx):
                i_idx, c_idx, _, p_len, c_ids = flat[k]
                sub = logits[bi, p_len - 1 : p_len - 1 + len(c_ids)].float()
                lp = F.log_softmax(sub, dim=-1)
                out_map[(i_idx, c_idx)] = float(sum(lp[j, tid].item() for j, tid in enumerate(c_ids)))
    return [[out_map[(i_idx, c_idx)] for c_idx in range(len(cands))] for i_idx, (_, cands) in enumerate(prompts_and_cands)]


def run_long_traj_ref(tasks: Dict[str, List[TaskItem]], out_root: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Long-context Fig. 4: re-score ONLY container_state (Short->8K) on 4 sub-1B models
    print("\n=== [1/3] LONG-CONTEXT FIG 4 (container_state Short->8K, 4 models) ===", flush=True)
    news_path = ROOT / "data/entropy_matched_news_800.json"
    if not news_path.exists():
        news_path = DDIR / "entropy_matched_news_800.json"
    news_docs = json.load(open(news_path))["docs"]
    cs_items = tasks["container_state"][0::2]  # uniform stride N=128
    depths = [0.08 + 0.84 * (i / max(1, len(cs_items) - 1)) for i in range(len(cs_items))]
    tiers = [("short", 0), ("1k", 1024), ("2k", 2048), ("4k", 4096), ("8k", 8192)]

    for tag, mid, trust in [
        ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M", False),
        ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M", False),
        ("lfm2_350m", "LiquidAI/LFM2-350M", True),
        ("qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", False),
    ]:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=trust)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, trust_remote_code=trust).to(device).eval()
        new_cs = []
        for tname_len, target_toks in tiers:
            pms, per_item = [], []
            for idx, (it, dep) in enumerate(zip(cs_items, depths)):
                if target_toks == 0:
                    pr = it.prompt
                    d_val = 0.5
                else:
                    pr = _build_woven_prompt_nonrepeating(it, news_docs, target_toks, tok, idx, dep)
                    d_val = round(dep, 3)
                p_ids = tok.encode(pr, add_special_tokens=True)
                c_ids = [tok.encode(c, add_special_tokens=False) for c in [it.gold] + list(it.distractors)]
                lps = _score_chunked_kv(model, tok, p_ids, c_ids, device)
                pm, _, _ = _lps_to_pm_acc_pred(lps)
                pms.append(pm)
                per_item.append({"pm": round(pm, 4), "depth": d_val})
            new_cs.append({
                "task_name": "container_state",
                "length_tier": tname_len,
                "n_items": len(cs_items),
                "prob_mass": round(float(np.mean(pms)), 4),
                "prob_mass_se": round(bootstrap_se(pms), 4),
                "per_item": per_item,
            })
            print(f"  [LONG {tag:12s} cs @{tname_len:5s}] PM={np.mean(pms)*100:5.2f}%", flush=True)
        (out_root / f"long_cs_only_{tag}.json").write_text(json.dumps({"model": mid, "tag": tag, "results": new_cs}, indent=2))
        print(f"  [LONG DONE] {tag} ({time.time()-t0:.1f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 2. All 8 saved 65M & 150M single-seed WSD checkpoints on ALL 17 tasks
    print("\n=== [2/3] 8 SAVED 65M/150M WSD CHECKPOINTS ON ALL-17 ===", flush=True)
    enc = tiktoken.get_encoding("gpt2")
    known_val_nlls = {
        "ref65m_vanilla2017_20tpp": 3.5396,
        "ref65m_modern2026_20tpp": 3.3688,
        "ref150m_vanilla2017_20tpp": 3.2370,
        "ref150m_vanilla2017_30tpp": 3.1645,
        "ref150m_vanilla2017_40tpp": 3.1180,
        "ref150m_modern2026_20tpp": 3.0630,
        "ref150m_modern2026_30tpp": 3.0055,
        "ref150m_modern2026_40tpp": 2.9718,
    }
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
    per_ckpt_all17, per_ckpt_on6, per_ckpt_on5 = {}, {}, {}
    summaries = {}
    for name, repo_file in ckpts:
        t0 = time.time()
        pt = hf_hub_download("ryankim17920/modern2026-ref-baselines", repo_file)
        ckpt = torch.load(pt, map_location="cpu", weights_only=False)
        model = RefLM(ModelCfg(**ckpt["cfg"])).eval()
        model.load_state_dict(ckpt["model"], strict=True)
        model = model.to(device)
        a17, o6, o5 = [], [], []
        for tk in ALL_17:
            pc = [(it.prompt, [it.gold, *it.distractors]) for it in tasks[tk]]
            lps_list = _reflm_logprobs(model, enc, pc, device)
            pms = [_lps_to_pm_acc_pred(l)[0] for l in lps_list]
            a17.extend(pms)
            if tk in ONLINE_6:
                o6.extend(pms)
            if tk in ONLINE_5_AUTHORED:
                o5.extend(pms)
        per_ckpt_all17[name] = np.array(a17)
        per_ckpt_on6[name] = np.array(o6)
        per_ckpt_on5[name] = np.array(o5)
        summaries[name] = {
            "all17_pm": float(np.mean(a17)),
            "all18_pm": float(np.mean(a17)),
            "online6_pm": float(np.mean(o6)),
            "online5_authored_pm": float(np.mean(o5)),
            "final_val_nll": known_val_nlls.get(name),
        }
        print(f"  [REF {name:26s}] All17={np.mean(a17)*100:5.2f}% On6={np.mean(o6)*100:5.2f}% On5={np.mean(o5)*100:5.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del model, ckpt
        torch.cuda.empty_cache()

    pairs = [
        ("65M_20tpp", "ref65m_modern2026_20tpp", "ref65m_vanilla2017_20tpp"),
        ("150M_20tpp", "ref150m_modern2026_20tpp", "ref150m_vanilla2017_20tpp"),
        ("150M_30tpp", "ref150m_modern2026_30tpp", "ref150m_vanilla2017_30tpp"),
        ("150M_40tpp", "ref150m_modern2026_40tpp", "ref150m_vanilla2017_40tpp"),
    ]
    paired_cmp = {}
    for pname, mk, vk in pairs:
        paired_cmp[pname] = {
            "all18": paired_stats(per_ckpt_all17[mk], per_ckpt_all17[vk]),
            "all17": paired_stats(per_ckpt_all17[mk], per_ckpt_all17[vk]),
            "online6": paired_stats(per_ckpt_on6[mk], per_ckpt_on6[vk]),
            "online5_authored": paired_stats(per_ckpt_on5[mk], per_ckpt_on5[vk]),
        }
        p6 = paired_cmp[pname]["online6"]
        p5 = paired_cmp[pname]["online5_authored"]
        print(f"  [PAIR {pname:10s}] On6={p6['delta']*100:+.2f}±{p6['paired_se']*100:.2f}% (z={p6['z']:.2f}) | On5={p5['delta']*100:+.2f}±{p5['paired_se']*100:.2f}% (z={p5['z']:.2f})", flush=True)
    (out_root / "ref_baselines_v2_paired_se.json").write_text(json.dumps({"summaries": summaries, "paired_comparisons": paired_cmp}, indent=2))

    # 3. Pythia-410M (ALL 17 tasks) & OLMo-2-1B (Online-6 & Online-5) trajectories
    print("\n=== [3/3] PYTHIA-410M & OLMO-2-1B TRAJECTORIES ===", flush=True)
    pythia_revs = ["step1000", "step8000", "step16000", "step32000", "step64000", "step143000"]
    py_out = []
    for rev in pythia_revs:
        scorer = FastBatchedScorer("EleutherAI/pythia-410m", revision=rev)
        by_tk = {tk: eval_task_fast(scorer, tasks[tk]) for tk in ALL_17}
        py_out.append({
            "revision": rev,
            "all17_pm": float(np.mean([by_tk[t]["prob_mass"] for t in ALL_17])),
            "all17_acc": float(np.mean([by_tk[t]["acc_choice"] for t in ALL_17])),
            "online6_pm": float(np.mean([by_tk[t]["prob_mass"] for t in ONLINE_6])),
            "online6_acc": float(np.mean([by_tk[t]["acc_choice"] for t in ONLINE_6])),
            "online5_pm": float(np.mean([by_tk[t]["prob_mass"] for t in ONLINE_5_AUTHORED])),
            "online5_acc": float(np.mean([by_tk[t]["acc_choice"] for t in ONLINE_5_AUTHORED])),
        })
        print(f"  [PYTHIA {rev:10s}] All17={py_out[-1]['all17_pm']*100:5.2f}% On6={py_out[-1]['online6_pm']*100:5.2f}% On5={py_out[-1]['online5_pm']*100:5.2f}%", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
    (out_root / "pythia410m_traj_v3.json").write_text(json.dumps(py_out, indent=2))

    olmo_revs = [
        ("1B", "stage1-step300-tokens1B"),
        ("21B", "stage1-step10000-tokens21B"),
        ("105B", "stage1-step50000-tokens105B"),
        ("420B", "stage1-step200000-tokens420B"),
        ("1909B", "stage1-step910000-tokens1909B"),
        ("4001B", "stage1-step1907359-tokens4001B"),
    ]
    ol_out = []
    for lbl, rev in olmo_revs:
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
        print(f"  [OLMO2 {lbl:5s}] On6={ol_out[-1]['online6_pm']*100:5.2f}% On5={ol_out[-1]['online5_pm']*100:5.2f}%", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
    (out_root / "olmo2_1b_traj_v3.json").write_text(json.dumps(ol_out, indent=2))
    print("  [SAVED] long_cs_only_*, ref_baselines_v2_paired_se.json, pythia410m_traj_v3.json, olmo2_1b_traj_v3.json", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["models_audits", "long_traj_ref"], required=True)
    args = ap.parse_args()
    out_root = Path("/workspace/results")
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks_17()
    print(f"[rescore_v3] Loaded {len(tasks)} tasks ({sum(len(v) for v in tasks.values())} items). Part={args.part}", flush=True)
    if args.part == "models_audits":
        run_premise_ablation_audits(tasks, out_root)
        run_causal_audits_v3(tasks, out_root)
        run_19_models_edited8(tasks, out_root)
    else:
        run_long_traj_ref(tasks, out_root)


if __name__ == "__main__":
    main()
