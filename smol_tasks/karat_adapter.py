"""
Karat-24K Model Adapter (`karat_adapter.py`) for SMOL-TASKS.

Evaluates Karat-24K (248M looped KDA + copy-head pointer mixture) checkpoints
from `ryankim17920/karat24k-checkpoints` using the exact training/inference
LM + copy-head mixture log-probabilities from `sft_eval_v2/sampler/logprobs.py`.

Requires CUDA + Karat-24K runtime (torch 2.15, tilelang, flash-linear-attention).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .adapters import BaseLMAdapter


@torch.no_grad()
def _mixture_argmax_at_pos(policy, x: torch.Tensor, h: torch.Tensor, logits: torch.Tensor, pos: int) -> int:
    """Exact LM + copy-head mixture argmax at a single sequence position `pos` (B=1).

    Matches `sft_eval_v2/sampler/logprobs.py:mixture_entropy(..., want_argmax=True)`
    but computes only the single target row `pos` instead of all `T` rows.
    """
    m, TR = policy.model, policy.TR
    D_ = TR.NX_CP_D
    sc = D_ ** -0.5
    ROW = TR.NX_CP_ROW
    t = x.shape[1]

    h_ = h.detach()
    logits_ = logits.detach()
    with torch.autocast("cuda", torch.bfloat16):
        ql = m.nx_cp_q(h_[:, pos : pos + 1])
        kl = m.nx_cp_k(h_)
    q = F.rms_norm(ql.float(), (D_,), eps=1e-6) * m.gold_nd_nxcp_g.float()
    k = F.rms_norm(kl.float(), (D_,), eps=1e-6)
    r = m.nx_cp_ramp.float().clamp(1e-6, 1.0)
    s0 = (q[0, 0] @ m.gold_nd_nxcp_sink.float()) * sc + torch.log(r)
    qb = q[0, 0].to(torch.bfloat16).float()  # [D_]
    kb = k[0].to(torch.bfloat16).float()     # [t, D_]

    tok = x[0].long()
    doc = torch.cumsum((tok == TR.NX_CP_EOT).long(), 0)
    P = lambda n: F.pad(tok, (n, 0), value=-1)[:t]
    p1, p2, p3 = P(1), P(2), P(3)
    be = m.gold_nd_nxcp_beta.float()
    cum = torch.cumsum(torch.cat([be.new_zeros(1), be]), 0)
    ar = torch.arange(t, device=x.device)

    S = (qb @ kb.T) * sc  # [t]
    m1 = p1 == tok[pos]
    m2 = m1 & (p2 == p1[pos])
    m3 = m2 & (p3 == p2[pos])
    S = S + cum[m1.long() + m2.long() + m3.long()]
    valid = (ar < pos) & (doc == doc[pos])
    S = torch.where(valid, S, torch.full_like(S, -1e9))
    la = torch.logsumexp(S, -1)
    ltot = torch.logaddexp(la, s0)

    lf = logits_[0, pos].float()
    lse = torch.logsumexp(lf, -1)
    logc = lf[ROW] - lse
    log1mc = torch.log1p(-torch.exp(logc).clamp_max(1 - 1e-6))
    lam = (r * torch.exp(logc + la - ltot)).clamp_max(1 - 1e-6)
    plm = torch.exp(lf - (lse + log1mc))
    plm[ROW] = 0.0
    W = torch.exp(S - ltot) * valid
    cp = torch.zeros_like(plm).scatter_add_(0, tok, W)
    p = (1.0 - lam) * plm + (r * torch.exp(logc)) * cp
    return int(p.argmax().item())


class KaratAdapter(BaseLMAdapter):
    """SMOL-TASKS adapter for Karat-24K (`ryankim17920/karat24k-checkpoints`)."""

    def __init__(
        self,
        ckpt_path: str,
        code_dir: str,
        device: Optional[str] = None,
        lx_k: Optional[int] = None,
    ):
        self.name = str(ckpt_path)
        code = Path(code_dir).resolve()
        os.environ["SFT_EVAL_TRAIN_PY"] = str(code / "train.py")
        os.environ["SFT_EVAL_GOLDEN"] = str(code / "golden")
        os.environ["LS_KDA_PATH"] = str(code / "kda_port")
        sampler_parent = str(code / "sft_eval_v2")
        if sampler_parent not in sys.path:
            sys.path.insert(0, sampler_parent)

        from sampler import logprobs as _lp
        from sampler import policy as _pol

        # Karat-24K uses KDA (--local_mixer kda), not GDN, but AttnKDAL.__init__ eagerly
        # calls _nxgdn_ops() which imports optional `flash_qla`. Install a lazy stub if
        # `flash_qla` is absent so `load_policy` still reads model_config.json env vars first.
        try:
            import flash_qla  # noqa: F401
        except ImportError:
            import types as _types

            for _mod in (
                "flash_qla",
                "flash_qla.ops",
                "flash_qla.ops.gated_delta_rule",
                "flash_qla.ops.gated_delta_rule.chunk",
            ):
                if _mod not in sys.modules:
                    m_ = _types.ModuleType(_mod)
                    if _mod.endswith(".chunk"):
                        m_.CHUNK_SIZE = 64
                    sys.modules[_mod] = m_

        self._lp = _lp
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = _pol.load_policy(
            ckpt_path,
            device=dev,
            dtype=torch.float32,
            kda_path=str(code / "kda_port"),
            lx_k=lx_k,
        )
        self.device = self.policy.device
        self.max_position_embeddings = int(self.policy.cfg.get("ctx_len", 32768))

    def encode(self, text: str) -> List[int]:
        return list(self.policy.encode(text))

    def encode_prompt(self, text: str) -> List[int]:
        # Karat-24K uses EOT (`<|endoftext|>`) to open every document under `--doc_mask`.
        return [int(self.policy.eos)] + list(self.policy.encode(text))

    def decode(self, token_ids: List[int]) -> str:
        return self.policy.decode(token_ids)

    @torch.no_grad()
    def score_continuations_and_greedy(
        self,
        prompt_ids: List[int],
        candidate_token_lists: List[List[int]],
        greedy_len: int,
        chunk_size: int = 4096,
    ) -> Tuple[List[float], List[int]]:
        plen = len(prompt_ids)
        seqs = [prompt_ids + cand for cand in candidate_token_lists]
        plens = [plen] * len(seqs)
        # Keep micro-batch within safe memory budget (<= 32768 padded tokens)
        max_toks = max(32768, max(len(s) for s in seqs) + 128)
        logp_list = self._lp.seq_logprobs(self.policy, seqs, plens, grad=False, max_tokens=max_toks)
        cand_logprobs = [float(lp.sum().item()) for lp in logp_list]

        # Strict autoregressive greedy decode under the exact LM + copy-head mixture
        greedy_ids: List[int] = []
        cur = list(prompt_ids)
        for _ in range(greedy_len):
            x, y, _ = self._lp._pad_batch([cur], self.policy.eos, self.device)
            cap = {}
            self._lp.forward_token_logp(self.policy, x, y, capture=cap)
            next_tok = _mixture_argmax_at_pos(self.policy, x, cap["h"], cap["logits"], len(cur) - 1)
            greedy_ids.append(next_tok)
            cur.append(next_tok)
        return cand_logprobs, greedy_ids

    @torch.no_grad()
    def token_nlls(self, token_ids: List[int], chunk_size: int = 4096) -> List[float]:
        if len(token_ids) < 2:
            return []
        max_toks = max(32768, len(token_ids) + 128)
        lp = self._lp.seq_logprobs(self.policy, [token_ids], [1], grad=False, max_tokens=max_toks)[0]
        return [float(-v) for v in lp.tolist()]
