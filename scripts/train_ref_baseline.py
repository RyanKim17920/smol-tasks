"""
Controlled Reference Baseline Trainer (`scripts/train_ref_baseline.py`).

Trains parameter-matched `Vanilla-2017` vs `Modern-2026-Dense` reference models on
identical non-repeating `HuggingFaceFW/fineweb-edu` (`sample-10BT`) streams with
WSD (5% warmup / 75% plateau / 20% linear decay to 0.1x), evaluating:
  - Validation NLL over exact `eval_tokens = 1,048,576`
  - Online SMOL-TASKS (6 flagship tasks) trajectory during training
  - Full 18-task SMOL-TASKS at final checkpoint (`20 TPP`)

Architectures:
  - `vanilla2017`: Learned pos emb, LayerNorm, standard MHA, GELU MLP (4d), AdamW.
  - `modern2026` : 3:1 Local Window (W=512, 25% Partial RoPE) / Global (NoPE + SSMax),
                   Pre-RMSNorm + QK-Norm, GQA (4:1), Qwen Gated Attention, Block AttnRes,
                   SwiGLU, mild z-loss (1e-4), Muon (2D matrices) + AdamW (aux).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    _HAS_FLEX = not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12)
except Exception:
    _HAS_FLEX = False

_PAPERS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # holds shared/ (Vast sets PYTHONPATH)
if _PAPERS_ROOT not in sys.path:
    sys.path.append(_PAPERS_ROOT)
from shared.run_logger import run_meta  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smol_tasks.adapters import BaseLMAdapter
from smol_tasks.scoring import evaluate_task_items
from smol_tasks.types import TaskItem


def ceil_64(x: int) -> int:
    return ((x + 63) // 64) * 64


@dataclass
class ModelCfg:
    arch: str = "modern2026"
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 8
    n_kv_head: int = 2
    d_model: int = 512
    seq_len: int = 1024
    window_size: int = 512
    partial_rope_frac: float = 0.25
    n_attnres_blocks: int = 4
    z_loss_weight: float = 1e-4
    tied_embed: bool = True


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _apply_partial_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int):
    if rope_dim <= 0:
        return q, k
    q_r, q_p = q[..., :rope_dim], q[..., rope_dim:]
    k_r, k_p = k[..., :rope_dim], k[..., rope_dim:]
    half = rope_dim // 2
    q1, q2 = q_r[..., :half], q_r[..., half:]
    k1, k2 = k_r[..., :half], k_r[..., half:]
    q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
    k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
    return torch.cat([q_rot, q_p], dim=-1), torch.cat([k_rot, k_p], dim=-1)


class Modern2026Block(nn.Module):
    def __init__(self, cfg: ModelCfg, layer_idx: int):
        super().__init__()
        self.is_global = (layer_idx % 4 == 3)
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.d_head = cfg.d_model // cfg.n_head
        self.rope_dim = 0 if self.is_global else int(self.d_head * cfg.partial_rope_frac) // 2 * 2
        self.window_size = cfg.window_size

        self.ln1 = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * self.d_head, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.d_head, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.d_head, bias=False)
        # Qwen Gated Attention: headwise sigmoid output gate
        self.g_proj = nn.Linear(cfg.d_model, cfg.n_head, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * self.d_head, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        if self.is_global:
            # SSMax log-length query scaling on global NoPE layers
            self.ssmax_s = nn.Parameter(torch.full((1, cfg.n_head, 1, 1), 0.1))

        self.ln2 = RMSNorm(cfg.d_model)
        # Reallocate GQA (4:1) KV savings (1.5 d^2) into SwiGLU width to match MHA+4d-MLP (12 d^2/layer):
        # 2.5 d^2 + 3 d * hid = 12 d^2  =>  hid = (19 / 6) * d
        hid = ceil_64(int(19 * cfg.d_model / 6))
        self.w_gate = nn.Linear(cfg.d_model, hid, bias=False)
        self.w_up = nn.Linear(cfg.d_model, hid, bias=False)
        self.w_down = nn.Linear(hid, cfg.d_model, bias=False)

    def attn(self, x: torch.Tensor, cos: Optional[torch.Tensor], sin: Optional[torch.Tensor], mask: Optional[torch.Tensor], block_mask=None) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.n_head, self.d_head)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, T, self.n_kv_head, self.d_head)).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)

        if self.rope_dim > 0 and cos is not None and sin is not None:
            q, k = _apply_partial_rope(q, k, cos, sin, self.rope_dim)
        if self.is_global:
            pos = torch.arange(1, T + 1, device=x.device, dtype=q.dtype).view(1, 1, T, 1)
            q = q * (1.0 + self.ssmax_s.to(q.dtype) * torch.log(pos + 1.0))

        q, k = q.to(v.dtype), k.to(v.dtype)
        if (not self.is_global) and (block_mask is not None) and _HAS_FLEX:
            y = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=(self.n_kv_head != self.n_head))
        else:
            if self.n_kv_head != self.n_head:
                rep = self.n_head // self.n_kv_head
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            if self.is_global or mask is None:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        gate = torch.sigmoid(self.g_proj(h)).transpose(1, 2).unsqueeze(-1)
        y = (y * gate).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln2(x)
        return self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class Vanilla2017Block(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_head = cfg.d_model // cfg.n_head
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=True)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class RefLM(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.arch == "vanilla2017":
            self.wpe = nn.Embedding(cfg.seq_len, cfg.d_model)
            self.blocks = nn.ModuleList([Vanilla2017Block(cfg) for _ in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.d_model)
        else:
            self.blocks = nn.ModuleList([Modern2026Block(cfg, i) for i in range(cfg.n_layer)])
            # Block AttnRes: learned query per sublayer over completed block summaries + current partial block
            self.block_size = max(1, cfg.n_layer // cfg.n_attnres_blocks)
            self.attnres_q_attn = nn.ParameterList([nn.Parameter(torch.zeros(cfg.d_model)) for _ in range(cfg.n_layer)])
            self.attnres_q_mlp = nn.ParameterList([nn.Parameter(torch.zeros(cfg.d_model)) for _ in range(cfg.n_layer)])
            self.attnres_norm = RMSNorm(cfg.d_model)
            self.ln_f = RMSNorm(cfg.d_model)
            d_head = cfg.d_model // cfg.n_head
            rope_dim = int(d_head * cfg.partial_rope_frac) // 2 * 2
            if rope_dim > 0:
                inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2).float() / rope_dim))
                self.register_buffer("inv_freq", inv_freq, persistent=False)
            else:
                self.register_buffer("inv_freq", torch.empty(0), persistent=False)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tied_embed:
            self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _block_attnres_mix(self, blocks: List[torch.Tensor], partial: torch.Tensor, q_vec: nn.Parameter) -> torch.Tensor:
        cands = blocks + [partial]
        V = torch.stack(cands, dim=0)  # [M, B, T, D]
        K = self.attnres_norm(V)
        logits = torch.einsum("d,mbtd->mbt", q_vec.to(K.dtype), K) / math.sqrt(self.cfg.d_model)
        w = torch.softmax(logits.float(), dim=0).to(V.dtype)
        return torch.einsum("mbt,mbtd->btd", w, V)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        x = self.wte(idx)
        if self.cfg.arch == "vanilla2017":
            pos = torch.arange(T, device=idx.device)
            x = x + self.wpe(pos)[None, :, :]
            for blk in self.blocks:
                x = blk(x)
        else:
            cos = sin = None
            if self.inv_freq.numel() > 0:
                t = torch.arange(T, device=idx.device, dtype=self.inv_freq.dtype)
                freqs = torch.outer(t, self.inv_freq)
                cos = freqs.cos()[None, None, :, :].to(x.dtype)
                sin = freqs.sin()[None, None, :, :].to(x.dtype)
            # Sliding-window causal mask: use fast compiled flex_attention block_mask when available on CUDA
            block_mask = None
            win_mask = None
            if T > self.cfg.window_size:
                if _HAS_FLEX and x.is_cuda and self.training and T == self.cfg.seq_len:
                    if not hasattr(self, "_cached_block_mask") or self._cached_block_mask_T != T:
                        W = self.cfg.window_size
                        self._cached_block_mask = create_block_mask(
                            lambda b, h, q_idx, kv_idx: (q_idx >= kv_idx) & ((q_idx - kv_idx) < W),
                            B=None, H=None, Q_LEN=T, KV_LEN=T, device=idx.device,
                        )
                        self._cached_block_mask_T = T
                    block_mask = self._cached_block_mask
                else:
                    q_pos = torch.arange(T, device=idx.device)[:, None]
                    k_pos = torch.arange(T, device=idx.device)[None, :]
                    win_mask = (k_pos <= q_pos) & ((q_pos - k_pos) < self.cfg.window_size)

            completed_blocks: List[torch.Tensor] = [x]
            partial = torch.zeros_like(x)
            for i, blk in enumerate(self.blocks):
                h_in = self._block_attnres_mix(completed_blocks, partial, self.attnres_q_attn[i])
                partial = partial + blk.attn(h_in, cos, sin, win_mask, block_mask)
                h_in2 = self._block_attnres_mix(completed_blocks, partial, self.attnres_q_mlp[i])
                partial = partial + blk.mlp(h_in2)
                if (i + 1) % self.block_size == 0 and (i + 1) < self.cfg.n_layer:
                    completed_blocks.append(partial)
                    partial = torch.zeros_like(x)
            x = self._block_attnres_mix(completed_blocks, partial, self.attnres_q_mlp[-1])

        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if self.cfg.arch == "modern2026" and self.cfg.z_loss_weight > 0:
                lse = torch.logsumexp(logits.float(), dim=-1)
                loss = ce + self.cfg.z_loss_weight * (lse * lse).mean()
            else:
                loss = ce
        return logits, loss


@torch.compile
def _zeropower_ns(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if transposed else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.008, momentum: float = 0.95, wd: float = 0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, mu, wd = g["lr"], g["momentum"], g["wd"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.get("buf")
                if buf is None:
                    buf = st["buf"] = torch.zeros_like(p.grad)
                buf.mul_(mu).add_(p.grad)
                u = _zeropower_ns(p.grad.add(buf, alpha=mu))
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)


class RefLMAdapter(BaseLMAdapter):
    def __init__(self, model: RefLM, enc, device: torch.device):
        self.model = model
        self.enc = enc
        self.device = device
        self.name = model.cfg.arch
        self.max_position_embeddings = model.cfg.seq_len

    def encode(self, text: str) -> List[int]:
        return self.enc.encode(text, allowed_special="all")

    def decode(self, token_ids: List[int]) -> str:
        return self.enc.decode(token_ids)

    @torch.no_grad()
    def score_continuations_and_greedy(self, prompt_ids: List[int], candidate_token_lists: List[List[int]], greedy_len: int, chunk_size: int = 1024):
        self.model.eval()
        max_len = self.model.cfg.seq_len
        p_ids = prompt_ids[-(max_len - 16):]
        cand_lps = []
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            for cand in candidate_token_lists:
                seq = p_ids + cand
                x = torch.tensor([seq[:-1]], dtype=torch.long, device=self.device)
                logits, _ = self.model(x)
                lp = F.log_softmax(logits[0, len(p_ids) - 1:].float(), dim=-1)
                tot = sum(float(lp[i, tok].item()) for i, tok in enumerate(cand))
                cand_lps.append(tot)
            greedy = []
            cur = list(p_ids)
            for _ in range(greedy_len):
                x = torch.tensor([cur[-max_len:]], dtype=torch.long, device=self.device)
                logits, _ = self.model(x)
                nxt = int(logits[0, -1].argmax().item())
                greedy.append(nxt)
                cur.append(nxt)
        self.model.train()
        return cand_lps, greedy

    @torch.no_grad()
    def token_nlls(self, token_ids: List[int], chunk_size: int = 1024) -> List[float]:
        self.model.eval()
        x = torch.tensor([token_ids[:-1]], dtype=torch.long, device=self.device)
        y = torch.tensor([token_ids[1:]], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits, _ = self.model(x)
        nlls = F.cross_entropy(logits[0].float(), y[0], reduction="none").tolist()
        self.model.train()
        return nlls


def wsd_mult(step: int, total_steps: int) -> float:
    warm = max(1, int(0.05 * total_steps))
    decay_start = int(0.80 * total_steps)
    if step < warm:
        return (step + 1) / warm
    if step < decay_start:
        return 1.0
    prog = (step - decay_start) / max(1, total_steps - decay_start)
    return max(0.1, 1.0 - 0.9 * prog)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["vanilla2017", "modern2026"], required=True)
    p.add_argument("--scale", choices=["65m", "150m", "350m"], default="65m")
    p.add_argument("--tokens", type=int, default=1_300_000_000, help="Total training tokens (single-horizon mode)")
    p.add_argument("--wsd-branches", type=str, default=None, help="Comma-separated TPP horizons for single-trunk WSD branching, e.g. '20,30,40'")
    p.add_argument("--batch-tokens", type=int, default=32768)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr-muon", type=float, default=None, help="Defaults to 0.008 (65m), 0.006 (150m), 0.004 (350m)")
    p.add_argument("--lr-adam", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--corpus-dir", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--save-pt", type=str, default=None, help="Optional local path to save final checkpoint .pt")
    p.add_argument("--hf-repo", type=str, default=None, help="Optional HF repo to upload final checkpoint via BytesIO")
    args = p.parse_args()

    if args.lr_muon is None:
        args.lr_muon = {"65m": 0.008, "150m": 0.006, "350m": 0.004}[args.scale]

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    if ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_master = (rank == 0)

    torch.manual_seed(args.seed)

    if args.scale == "65m":
        # Match total params closely (~64M) between vanilla2017 and modern2026
        cfg = ModelCfg(arch=args.arch, n_layer=12, n_head=8, n_kv_head=2, d_model=512, seq_len=args.seq_len, n_attnres_blocks=4)
    elif args.scale == "150m":
        cfg = ModelCfg(arch=args.arch, n_layer=16, n_head=12, n_kv_head=3, d_model=768, seq_len=args.seq_len, n_attnres_blocks=4)
    else:
        cfg = ModelCfg(arch=args.arch, n_layer=24, n_head=16, n_kv_head=4, d_model=1024, seq_len=args.seq_len, n_attnres_blocks=4)

    model = RefLM(cfg).to(device)
    n_tot = sum(p.numel() for p in model.parameters())
    n_non_emb = n_tot - model.wte.weight.numel()
    if is_master:
        print(f"[REF] arch={args.arch} scale={args.scale} total={n_tot/1e6:.2f}M non_embed={n_non_emb/1e6:.2f}M device={device} world={world_size} flex={_HAS_FLEX}", flush=True)

    # Optimizer setup
    use_fused = (device.type == "cuda")
    if args.arch == "modern2026":
        muon_p = [p for n, p in model.named_parameters() if p.ndim == 2 and "wte" not in n and "lm_head" not in n]
        adam_p = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "wte" not in n and "lm_head" not in n)]
        opts = [
            Muon(muon_p, lr=args.lr_muon, momentum=0.95, wd=0.01),
            torch.optim.AdamW(adam_p, lr=args.lr_adam, betas=(0.9, 0.95), weight_decay=0.01, fused=use_fused),
        ]
        base_lrs = [args.lr_muon, args.lr_adam]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=args.lr_adam, betas=(0.9, 0.95), weight_decay=0.01, fused=use_fused)]
        base_lrs = [args.lr_adam]

    raw_model = model
    if device.type == "cuda":
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank])

    import itertools
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    # Stream FineWeb-Edu sample-10BT: first 1,048,576 tokens = deterministic val split, rest = disjoint train per rank
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it_ds = iter(ds)
    val_buf: List[int] = []
    while len(val_buf) < 1_048_576 + 1:
        doc = next(it_ds)["text"]
        val_buf.extend(enc.encode(doc, disallowed_special=()))
        val_buf.append(eot)
    val_tokens = val_buf[: 1_048_576 + 1]
    val_seqs = torch.tensor(val_tokens[:-1], dtype=torch.long).view(-1, args.seq_len)
    val_tgts = torch.tensor(val_tokens[1:], dtype=torch.long).view(-1, args.seq_len)

    # Shard remaining train stream across DDP ranks (zero overlap with val or across ranks)
    # Background prefetch thread overlaps 100% of HTTP streaming & BPE tokenization with GPU compute
    import queue as _queue
    import threading as _threading

    train_it = itertools.islice(it_ds, rank, None, world_size)
    _tok_per_chunk = args.micro_batch * args.seq_len + 1
    _prefetch_q: _queue.Queue = _queue.Queue(maxsize=128)

    def _producer() -> None:
        pbuf: List[int] = []
        try:
            for row in train_it:
                pbuf.extend(enc.encode(row["text"], disallowed_special=()))
                pbuf.append(eot)
                while len(pbuf) >= _tok_per_chunk:
                    _prefetch_q.put(pbuf[:_tok_per_chunk])
                    pbuf = pbuf[_tok_per_chunk:]
        except Exception as exc:
            _prefetch_q.put(exc)

    _threading.Thread(target=_producer, daemon=True).start()
    buf: List[int] = []

    def next_tokens(n: int) -> List[int]:
        nonlocal buf
        while len(buf) < n:
            item = _prefetch_q.get()
            if isinstance(item, Exception):
                raise item
            buf.extend(item)
        out = buf[:n]
        buf = buf[n:]
        return out

    @torch.no_grad()
    def eval_val_nll() -> float:
        raw_model.eval()
        tot_loss = 0.0
        n_b = 0
        eval_bs = min(args.micro_batch, 8)
        for i in range(0, val_seqs.size(0), eval_bs):
            vx = val_seqs[i : i + eval_bs].to(device)
            vy = val_tgts[i : i + eval_bs].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _ = raw_model(vx)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), vy.view(-1))
            tot_loss += float(loss.item()) * vx.size(0)
            n_b += vx.size(0)
        raw_model.train()
        return tot_loss / max(n_b, 1)

    online_tasks = ["split_elimination", "realistic_retrieval", "negation_retraction", "container_state", "reversal_curse", "physical_affordance"]
    all_tasks = sorted([f[:-6] for f in os.listdir(os.path.join(args.corpus_dir, "short")) if f.endswith(".jsonl")])
    adapter = RefLMAdapter(raw_model, enc, device)

    def eval_smol(task_list: List[str]) -> Dict[str, object]:
        pm_scores: Dict[str, float] = {}
        acc_scores: Dict[str, float] = {}
        bpb_scores: Dict[str, float] = {}
        for t in task_list:
            rows = [json.loads(l) for l in open(os.path.join(args.corpus_dir, "short", f"{t}.jsonl"))]
            items = [TaskItem(**r) for r in rows]
            res, _ = evaluate_task_items(adapter, items, chunk_size=args.seq_len)
            pm_scores[t] = round(res.prob_mass, 4)
            acc_scores[t] = round(res.acc_choice, 4)
            bpb_scores[t] = round(res.bpb_gold, 4) if not math.isnan(res.bpb_gold) else None
        valid_bpb = [v for v in bpb_scores.values() if v is not None]
        return {
            "_mean": round(sum(pm_scores.values()) / len(pm_scores), 4),
            "_mean_acc": round(sum(acc_scores.values()) / len(acc_scores), 4),
            "_mean_bpb": round(sum(valid_bpb) / max(1, len(valid_bpb)), 4),
            "prob_mass": pm_scores,
            "acc_choice": acc_scores,
            "bpb_gold": bpb_scores,
        }

    assert args.batch_tokens % (args.micro_batch * args.seq_len * world_size) == 0, (
        f"batch_tokens={args.batch_tokens} must be divisible by micro_batch*seq_len*world_size={args.micro_batch * args.seq_len * world_size}"
    )
    grad_accum = args.batch_tokens // (args.micro_batch * args.seq_len * world_size)
    def _train_step(lr_mult: float) -> None:
        for opt, blr in zip(opts, base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = blr * lr_mult
            opt.zero_grad(set_to_none=True)
        for acc_i in range(grad_accum):
            toks = next_tokens(args.micro_batch * args.seq_len + 1)
            bx = torch.tensor(toks[:-1], dtype=torch.long, device=device).view(args.micro_batch, args.seq_len)
            by = torch.tensor(toks[1:], dtype=torch.long, device=device).view(args.micro_batch, args.seq_len)
            if ddp and acc_i < grad_accum - 1:
                with model.no_sync():
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        _, loss = model(bx, by)
                    (loss / grad_accum).backward()
            else:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, loss = model(bx, by)
                (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        for opt in opts:
            opt.step()

    def _to_cpu_state(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _to_cpu_state(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu_state(v) for v in obj]
        return obj

    def _save_and_upload(tag_tpp: int, tok_count: int, traj: List[Dict], out_path: str) -> None:
        if not is_master:
            return
        vnll_f = eval_val_nll()
        full_scores = eval_smol(all_tasks)
        print(f"[FINAL {args.arch} @{tag_tpp}TPP] val_nll={vnll_f:.4f} All-18 PM={full_scores['_mean']*100:.2f}% Acc={full_scores['_mean_acc']*100:.2f}% BPB={full_scores['_mean_bpb']:.3f}", flush=True)
        out_payload = {
            "arch": args.arch,
            "run_meta": run_meta(seed=args.seed, lr=args.lr_muon, schedule="wsd", res_scale=1.0, eval_tokens=val_seqs.numel(),
                                 lr_adam=args.lr_adam, arch=args.arch, scale=args.scale),
            "scale": args.scale,
            "tpp": tag_tpp,
            "total_params": n_tot,
            "non_embed_params": n_non_emb,
            "tokens": tok_count,
            "final_val_nll": round(vnll_f, 4),
            "trajectory": traj,
            "final_all18": full_scores,
        }
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(out_payload, f, indent=2)
        if args.save_pt:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_pt)), exist_ok=True)
            torch.save({"model": raw_model.state_dict(), "cfg": cfg.__dict__, "summary": out_payload}, args.save_pt)
            print(f"[CKPT] Saved {args.save_pt}", flush=True)
        if args.hf_repo:
            from huggingface_hub import HfApi
            buf_io = io.BytesIO()
            torch.save({"model": raw_model.state_dict(), "cfg": cfg.__dict__, "summary": out_payload}, buf_io)
            buf_io.seek(0)
            api = HfApi()
            api.create_repo(args.hf_repo, exist_ok=True, repo_type="model")
            api.upload_file(path_or_fileobj=buf_io, path_in_repo=f"{args.scale}/{args.arch}_{tag_tpp}tpp.pt", repo_id=args.hf_repo, repo_type="model")
            print(f"[HF] Uploaded {args.scale}/{args.arch}_{tag_tpp}tpp.pt -> {args.hf_repo}", flush=True)

    t0 = time.perf_counter()

    if args.wsd_branches:
        scale_unit = {"65m": 65_000_000, "150m": 150_000_000, "350m": 350_000_000}[args.scale]
        branch_tpps = sorted(int(x.strip()) for x in args.wsd_branches.split(",") if x.strip())
        first_total = max(1, (branch_tpps[0] * scale_unit) // args.batch_tokens)
        warm_steps = max(1, int(0.05 * first_total))
        trunk_evals = set([0] + [int(first_total * f) for f in (0.15, 0.30, 0.50, 0.75)])
        trunk_step = 0
        trajectory: List[Dict] = []
        base_stem = args.out[:-5] if args.out.endswith(".json") else args.out

        for bi, b_tpp in enumerate(branch_tpps):
            b_total = max(1, (b_tpp * scale_unit) // args.batch_tokens)
            b_plateau = int(0.80 * b_total)
            b_decay = max(1, b_total - b_plateau)

            while trunk_step < b_plateau:
                if trunk_step in trunk_evals:
                    if is_master:
                        vnll = eval_val_nll()
                        on_scores = eval_smol(online_tasks)
                        tok_seen = trunk_step * args.batch_tokens
                        rec = {"step": trunk_step, "tokens": tok_seen, "val_nll": round(vnll, 4), "online_mean": on_scores["_mean"], "online": on_scores, "elapsed_s": round(time.perf_counter() - t0, 1)}
                        trajectory.append(rec)
                        print(f"[trunk step {trunk_step:5d} | {tok_seen/1e6:6.1f}M tok] val_nll={vnll:.4f}  online_pm={on_scores['_mean']*100:.2f}% ({rec['elapsed_s']}s)", flush=True)
                    if ddp:
                        dist.barrier()
                lr_m = (trunk_step + 1) / warm_steps if trunk_step < warm_steps else 1.0
                _train_step(lr_m)
                trunk_step += 1
                if is_master and trunk_step == 500:
                    tps = (500 * args.batch_tokens) / max(1e-6, time.perf_counter() - t0)
                    print(f"[SPEED] step 500: {tps/1e3:.1f}k tok/s", flush=True)

            # Snapshot plateau state to CPU RAM if more branches follow
            need_restore = (bi < len(branch_tpps) - 1)
            snap_model = _to_cpu_state(raw_model.state_dict()) if need_restore else None
            snap_opts = [_to_cpu_state(o.state_dict()) for o in opts] if need_restore else None

            if is_master:
                print(f"[WSD-BRANCH] Forking {b_tpp} TPP cooldown ({b_decay} steps from plateau step {trunk_step})", flush=True)
            for ds_i in range(b_decay):
                prog = ds_i / max(1, b_decay)
                _train_step(max(0.1, 1.0 - 0.9 * prog))

            if is_master:
                vnll_b = eval_val_nll()
                on_b = eval_smol(online_tasks)
                tok_b = b_total * args.batch_tokens
                b_traj = list(trajectory) + [{"step": b_total, "tokens": tok_b, "val_nll": round(vnll_b, 4), "online_mean": on_b["_mean"], "online": on_b, "elapsed_s": round(time.perf_counter() - t0, 1), "branch_tpp": b_tpp}]
                _save_and_upload(b_tpp, tok_b, b_traj, f"{base_stem}_{b_tpp}tpp.json")
            if ddp:
                dist.barrier()

            if need_restore:
                raw_model.load_state_dict({k: v.to(device) for k, v in snap_model.items()})
                for o, st in zip(opts, snap_opts):
                    o.load_state_dict(st)
                del snap_model, snap_opts
                if ddp:
                    dist.barrier()
    else:
        total_steps = max(1, args.tokens // args.batch_tokens)
        eval_steps = sorted(set([0] + [int(total_steps * f) for f in (0.15, 0.30, 0.50, 0.75, 1.0)]))
        trajectory = []

        for step in range(total_steps + 1):
            if step in eval_steps:
                if is_master:
                    vnll = eval_val_nll()
                    on_scores = eval_smol(online_tasks)
                    tok_seen = step * args.batch_tokens
                    rec = {"step": step, "tokens": tok_seen, "val_nll": round(vnll, 4), "online_mean": on_scores["_mean"], "online": on_scores, "elapsed_s": round(time.perf_counter() - t0, 1)}
                    trajectory.append(rec)
                    print(f"[step {step:5d}/{total_steps} | {tok_seen/1e6:6.1f}M tok] val_nll={vnll:.4f}  online_pm={on_scores['_mean']*100:.2f}% ({rec['elapsed_s']}s)", flush=True)
                if ddp:
                    dist.barrier()
            if step == total_steps:
                break

            _train_step(wsd_mult(step, total_steps))
            if is_master and step == 500:
                tps = (500 * args.batch_tokens) / max(1e-6, time.perf_counter() - t0)
                print(f"[SPEED] step 500: {tps/1e3:.1f}k tok/s (ETA ~{(total_steps - 500) * args.batch_tokens / tps / 60:.1f} min)", flush=True)

        _save_and_upload(20, args.tokens, trajectory, args.out)

    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
