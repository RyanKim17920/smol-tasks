"""Fast local MPS re-score of ONLY the 8 edited tasks on the 4 extra 65M 3-seed checkpoints."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np
import tiktoken
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_ref_baseline import ModelCfg, RefLM
from eval_65m_3seed_olmes import _batched_logprobs
from rescore_cleaned_v3 import ALL_17, EDITED_8, load_tasks_17
from run_spotlight_plus1 import ONLINE_5_AUTHORED, ONLINE_6

COT_5 = {"spatial_frame", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"}
BASE_12 = [t for t in ALL_17 if t not in COT_5]


def main() -> None:
    device = torch.device("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")
    tasks = load_tasks_17()
    dpath = ROOT / "results/paper_v2_256/diagnostics/ref65m_3seed_smol_vs_olmes.json"
    doc = json.load(open(dpath))

    specs = [
        ("vanilla2017_s43", str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12192148-p85592/ckpts/ref65m_vanilla2017_s43.pt")),
        ("vanilla2017_s137", str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12191945-p93335/ckpts/ref65m_vanilla2017_s137.pt")),
        ("modern2026_s137", str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12192048-p89400/ckpts/ref65m_modern2026_s137.pt")),
        ("modern2026_s2026", str(ROOT / "results/vast/smol-tasks-train_ref_baseline-12192048-p89400/ckpts/ref65m_modern2026_s2026.pt")),
    ]
    for key, pt_path in specs:
        t0 = time.time()
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        model = RefLM(ModelCfg(**ckpt["cfg"])).eval()
        model.load_state_dict(ckpt["model"], strict=True)
        model = model.to(device=device, dtype=torch.float16 if device.type == "mps" else torch.float32)

        per_task = dict(doc["runs"][key]["per_task_smol"])
        per_task.pop("analogical_transfer", None)
        for tk in EDITED_8:
            pc = [(it.prompt, [it.gold, *it.distractors]) for it in tasks[tk]]
            all_lps = _batched_logprobs(model, enc, pc, device)
            pms, accs = [], []
            for lps in all_lps:
                m = max(lps)
                ex = [math.exp(v - m) for v in lps]
                pms.append(ex[0] / sum(ex))
                accs.append(1.0 if lps[0] > max(lps[1:]) else 0.0)
            per_task[tk] = {"pm": float(np.mean(pms)), "acc": float(np.mean(accs))}

        r = doc["runs"][key]
        r["per_task_smol"] = per_task
        r["all17_pm"] = float(np.mean([per_task[t]["pm"] for t in ALL_17]))
        r["all18_pm"] = r["all17_pm"]
        r["base12_pm"] = float(np.mean([per_task[t]["pm"] for t in BASE_12]))
        r["base13_pm"] = r["base12_pm"]
        r["online6_pm"] = float(np.mean([per_task[t]["pm"] for t in ONLINE_6]))
        r["online5_pm"] = float(np.mean([per_task[t]["pm"] for t in ONLINE_5_AUTHORED]))
        print(f"  [3SEED-LOCAL {key:16s}] All17={r['all17_pm']*100:.2f}% On6={r['online6_pm']*100:.2f}% On5={r['online5_pm']*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del model, ckpt
        if device.type == "mps":
            torch.mps.empty_cache()

    dpath.write_text(json.dumps(doc, indent=2) + "\n")
    print("[DONE] Updated 4 extra 65M seeds in ref65m_3seed_smol_vs_olmes.json", flush=True)


if __name__ == "__main__":
    main()
