"""
Unified Model Adapters (`adapters.py`) for SMOL-TASKS.

Supports:
  1. HuggingFace `AutoModelForCausalLM` (SmolLM2, Pythia, GPT-2, Qwen, OLMo, Gemma, etc.)
     with KV-cache chunked prefill for long/extreme contexts (16K -> 1M).
  2. Internal `ScaleLM` checkpoints (`sparse-attn-diag/`: ESA, Qwen Gated, SP-KV, SSMax).
  3. Internal `ModernGPT` checkpoints (`unified-stack/`, `fast-weight-precond/`, etc.).
"""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F


class BaseLMAdapter(ABC):
    """Minimal causal-LM interface required by SMOL-TASKS scoring."""

    name: str
    device: torch.device
    max_position_embeddings: int

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        ...

    def encode_prompt(self, text: str) -> List[int]:
        """Encode a prompt (may prepend model-native BOS if tokenizer requires it)."""
        return self.encode(text)

    @abstractmethod
    def decode(self, token_ids: List[int]) -> str:
        ...

    @abstractmethod
    def score_continuations_and_greedy(
        self,
        prompt_ids: List[int],
        candidate_token_lists: List[List[int]],
        greedy_len: int,
        chunk_size: int = 4096,
    ) -> Tuple[List[float], List[int]]:
        """
        Given `prompt_ids`, compute:
          1. Sum of log-probabilities `sum log P(cand | prompt)` for each candidate
             in `candidate_token_lists`.
          2. Strict autoregressive greedy decode of `greedy_len` tokens from `prompt_ids`.
        """
        ...

    @abstractmethod
    def token_nlls(self, token_ids: List[int], chunk_size: int = 4096) -> List[float]:
        """Return per-token NLL (length `len(token_ids) - 1`) for `delta_ppl`."""
        ...


class HFModelAdapter(BaseLMAdapter):
    """Adapter for any HuggingFace `AutoModelForCausalLM` with chunked KV-cache prefill."""

    def __init__(
        self,
        model_id: str,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = False,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)

        if dtype is None:
            low_id = model_id.lower()
            if "pythia" in low_id or "gpt2" in low_id or "neox" in low_id:
                # Pythia/GPTNeoX has large unscaled logits where bf16/fp16 quantizes badly
                dtype = torch.float32
            elif self.device.type in ("cuda", "mps"):
                dtype = torch.bfloat16
            else:
                dtype = torch.float32
        self.dtype = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        ).to(self.device)
        self.model.eval()

        cfg = self.model.config
        self.max_position_embeddings = int(
            getattr(cfg, "max_position_embeddings", None)
            or getattr(cfg, "n_positions", None)
            or getattr(cfg, "max_seq_len", None)
            or 2048
        )

    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode_prompt(self, text: str) -> List[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        # Never leave a trailing EOS token at the end of a continuation prompt
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if eos is not None and len(ids) > 1 and ids[-1] == eos:
            ids = ids[:-1]
        return ids

    def decode(self, token_ids: List[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    @torch.no_grad()
    def _prefill_chunked(
        self,
        prompt_ids: List[int],
        chunk_size: int = 4096,
    ) -> Tuple[torch.Tensor, Any]:
        """Prefill prompt in chunks using KV cache; return (last_token_logits, past_key_values)."""
        past = None
        last_logits = None
        n = len(prompt_ids)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            inp = torch.tensor([prompt_ids[start:end]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=inp, past_key_values=past, use_cache=True)
            past = out.past_key_values
            last_logits = out.logits[0, -1, :].float()
        assert last_logits is not None
        return last_logits, past

    @torch.no_grad()
    def score_continuations_and_greedy(
        self,
        prompt_ids: List[int],
        candidate_token_lists: List[List[int]],
        greedy_len: int,
        chunk_size: int = 4096,
    ) -> Tuple[List[float], List[int]]:
        n = len(prompt_ids)
        max_cand_len = max((len(c) for c in candidate_token_lists), default=1)
        # Fast path: single-token candidates and greedy_len == 1 -> ONLY ONE forward pass!
        if max_cand_len == 1 and greedy_len <= 1:
            if n <= chunk_size:
                inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
                out = self.model(input_ids=inp, use_cache=False)
                last_logits = out.logits[0, -1, :].float()
            else:
                last_logits, _ = self._prefill_chunked(prompt_ids, chunk_size=chunk_size)
            log_probs = F.log_softmax(last_logits, dim=-1)
            scores = [float(log_probs[c[0]].item()) if c else -1e9 for c in candidate_token_lists]
            greedy = [int(last_logits.argmax(dim=-1).item())] if greedy_len == 1 else []
            return scores, greedy

        # General path: prefill prompt ONCE, reuse KV cache via past.crop(-k) ONLY when every cache
        # layer is a pure attention DynamicLayer (SSM/Hybrid conv layers like Mamba & LFM2 cannot crop).
        last_logits, base_past = self._prefill_chunked(prompt_ids, chunk_size=chunk_size)
        first_log_probs = F.log_softmax(last_logits, dim=-1)
        layers = getattr(base_past, "layers", None)
        can_crop = (
            hasattr(base_past, "crop")
            and layers is not None
            and len(layers) > 0
            and all(l.__class__.__name__ == "DynamicLayer" for l in layers)
        )

        scores: List[float] = []
        for cand in candidate_token_lists:
            if not cand:
                scores.append(-1e9)
                continue
            if len(cand) == 1:
                scores.append(float(first_log_probs[cand[0]].item()))
            elif can_crop:
                # Feed cand[:-1] in ONE single tiny forward pass using the cached prompt KV, then crop back!
                k_suf = len(cand) - 1
                suffix_inp = torch.tensor([cand[:-1]], dtype=torch.long, device=self.device)
                out = self.model(input_ids=suffix_inp, past_key_values=base_past, use_cache=True)
                suf_lp = F.log_softmax(out.logits[0].float(), dim=-1)
                total = float(first_log_probs[cand[0]].item())
                for t in range(k_suf):
                    total += float(suf_lp[t, cand[t + 1]].item())
                scores.append(total)
                base_past.crop(-k_suf)
            else:
                if n <= chunk_size:
                    full = prompt_ids + cand
                    inp = torch.tensor([full[:-1]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=inp, use_cache=False)
                    logits = out.logits[0, n - 1 : n - 1 + len(cand), :].float()
                    lp = F.log_softmax(logits, dim=-1)
                    scores.append(sum(float(lp[t, cand[t]].item()) for t in range(len(cand))))
                else:
                    raise NotImplementedError(
                        f"Multi-token candidate scoring above chunk_size={chunk_size} requires a croppable KV cache "
                        f"(prompt length={n}, candidate length={len(cand)})."
                    )

        # Strict autoregressive greedy decoding (zero teacher forcing)
        greedy: List[int] = []
        if greedy_len > 0:
            nxt_tok = int(last_logits.argmax(dim=-1).item())
            greedy.append(nxt_tok)
            if greedy_len > 1:
                past_g = base_past
                for _ in range(greedy_len - 1):
                    inp = torch.tensor([[nxt_tok]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=inp, past_key_values=past_g, use_cache=True)
                    past_g = out.past_key_values
                    nxt_tok = int(out.logits[0, -1, :].argmax(dim=-1).item())
                    greedy.append(nxt_tok)

        return scores, greedy

    @torch.no_grad()
    def token_nlls(self, token_ids: List[int], chunk_size: int = 4096) -> List[float]:
        n = len(token_ids)
        if n - 1 <= chunk_size:
            x = torch.tensor([token_ids[:-1]], dtype=torch.long, device=self.device)
            y = torch.tensor([token_ids[1:]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=x, use_cache=False)
            logits = out.logits[0].float()
            return F.cross_entropy(logits, y[0], reduction="none").cpu().tolist()

        past = None
        nlls: List[float] = []
        for start in range(0, n - 1, chunk_size):
            end = min(n - 1, start + chunk_size)
            x = torch.tensor([token_ids[start:end]], dtype=torch.long, device=self.device)
            y = torch.tensor([token_ids[start + 1 : end + 1]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=x, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0].float()
            loss_vec = F.cross_entropy(logits, y[0], reduction="none")
            nlls.extend(loss_vec.cpu().tolist())
        return nlls


class ScaleLMAdapter(BaseLMAdapter):
    """Adapter for internal `sparse-attn-diag` ScaleLM checkpoints (Dense, ESA, SP-KV, Qwen Gated)."""

    def __init__(
        self,
        ckpt_path: str,
        mode: str = "ssmax",
        device: Optional[str] = None,
        beta_kv: float = 16.0,
        beta_win: float = 16.0,
        max_pos: int = 1048576,
    ):
        import tiktoken

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        sparse_dir = os.path.join(repo_root, "sparse-attn-diag")
        if sparse_dir not in sys.path:
            sys.path.insert(0, sparse_dir)
        from run_scale_160m import ScaleLM  # type: ignore

        self.name = os.path.basename(ckpt_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.beta_kv = beta_kv
        self.beta_win = beta_win
        self.max_position_embeddings = max_pos
        self.enc = tiktoken.get_encoding("gpt2")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        self.model = ScaleLM(
            vocab_size=cfg.get("vocab_size", 50257),
            d_model=cfg.get("d_model", 768),
            n_layers=cfg.get("n_layers", 16),
            n_heads=cfg.get("n_heads", 12),
            d_ff=cfg.get("d_ff", 2048),
            init_seq_len=cfg.get("init_seq_len", 1024),
            mode=cfg.get("mode", mode),
        ).to(self.device)
        sd = ckpt.get("model", ckpt)
        self.model.load_state_dict(sd, strict=False)
        self.model.eval()

    def encode(self, text: str) -> List[int]:
        return self.enc.encode_ordinary(text)

    def decode(self, token_ids: List[int]) -> str:
        return self.enc.decode(token_ids)

    @torch.no_grad()
    def _forward_logits(self, ids: List[int]) -> torch.Tensor:
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = self.model(
                x, beta_kv=self.beta_kv, beta_win=self.beta_win, hard_eval=True, return_diag=False
            )
        return logits[0].float()

    @torch.no_grad()
    def score_continuations_and_greedy(
        self,
        prompt_ids: List[int],
        candidate_token_lists: List[List[int]],
        greedy_len: int,
        chunk_size: int = 4096,
    ) -> Tuple[List[float], List[int]]:
        n = len(prompt_ids)
        last_logits = self._forward_logits(prompt_ids)[-1]
        first_lp = F.log_softmax(last_logits, dim=-1)

        scores: List[float] = []
        for cand in candidate_token_lists:
            if not cand:
                scores.append(-1e9)
            elif len(cand) == 1:
                scores.append(float(first_lp[cand[0]].item()))
            else:
                logits = self._forward_logits(prompt_ids + cand[:-1])[n - 1 : n - 1 + len(cand)]
                lp = F.log_softmax(logits, dim=-1)
                scores.append(sum(float(lp[t, cand[t]].item()) for t in range(len(cand))))

        greedy: List[int] = []
        cur = list(prompt_ids)
        for step in range(greedy_len):
            lg = last_logits if step == 0 else self._forward_logits(cur)[-1]
            tok = int(lg.argmax(dim=-1).item())
            greedy.append(tok)
            cur.append(tok)
        return scores, greedy

    @torch.no_grad()
    def token_nlls(self, token_ids: List[int], chunk_size: int = 4096) -> List[float]:
        logits = self._forward_logits(token_ids[:-1])
        y = torch.tensor(token_ids[1:], dtype=torch.long, device=self.device)
        return F.cross_entropy(logits, y, reduction="none").cpu().tolist()
