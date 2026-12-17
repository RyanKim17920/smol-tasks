"""Core data types and length-stratification tiers for SMOL-TASKS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# Canonical length tiers (in approximate tokens, ~4 chars/token).
# Includes short core reasoning plus full length stratification up to 1M tokens.
LENGTH_TIERS: Dict[str, int] = {
    "short": 0,          # Native short form (~50-220 tokens, zero filler)
    "1k": 1024,
    "2k": 2048,
    "4k": 4096,
    "8k": 8192,
    "16k": 16384,
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "256k": 262144,
    "512k": 524288,
    "1m": 1048576,
    "2m": 2097152,
    "4m": 4194304,
}

DEFAULT_SHORT_N = 256
DEFAULT_LONG_N = 128
DEFAULT_EXTREME_N = 128


@dataclass(frozen=True)
class TaskItem:
    """Single pure-continuation evaluation item (zero MC/box/LaTeX/Q&A format)."""

    task_name: str
    family: str
    item_id: int
    length_tier: str
    prompt: str
    gold: str                    # Expected continuation (including leading space if natural)
    distractors: List[str]       # In-context plausible alternatives (never shown as MC options!)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def chance_acc(self) -> float:
        return 1.0 / (1 + len(self.distractors))


@dataclass(frozen=True)
class TaskSpec:
    """Metadata and generator handle for a SMOL-TASKS benchmark task."""

    name: str
    family: str                  # logic | multihop | math | state | icl | context_ppl
    description: str
    literature_roots: List[str]
    supports_lengths: List[str]
    generator: Callable[[int, str, int], List[TaskItem]]  # (n_items, length_tier, seed) -> items
    is_ppl_task: bool = False
    core: bool = True            # Updated after empirical calibration/pruning


@dataclass
class TaskEvalResult:
    """Aggregated evaluation result for one (task, length_tier) pair."""

    task_name: str
    family: str
    length_tier: str
    n_items: int
    chance_acc: float
    acc_choice: float            # Contrastive accuracy over {gold} U distractors (no MC prompt!)
    acc_choice_se: float         # Bootstrap SE
    prob_mass: float             # Continuous P(gold) / (P(gold) + sum P(distractors))
    prob_mass_se: float          # Bootstrap SE
    margin_nats: float           # Mean log P(gold) - max log P(distractor)
    margin_nats_se: float
    bpb_gold: float              # Mean bits-per-byte on gold completion
    acc_greedy: float            # Strict autoregressive greedy exact match
    acc_greedy_se: float
    mean_prompt_tokens: float
    elapsed_sec: float
    status: str = "ok"           # ok | oom | exceeds_ctx | skipped
    extra: Dict[str, Any] = field(default_factory=dict)
