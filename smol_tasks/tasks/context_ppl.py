"""
Family F: Zero-Outlier Context Utilization (`delta_ppl` / SMOL-DELTA-PPL).

Uses real coherent long documents from `natural_corpus.jsonl` when available
(falling back to multi-register prose if offline) so `delta_ppl` measures true
long-range context utilization without synthetic template memorization.
"""

from __future__ import annotations

import random
from typing import List

from ..filler import generate_filler_paragraphs, get_real_long_documents
from ..types import LENGTH_TIERS, TaskItem


def gen_delta_ppl(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 1616 + LENGTH_TIERS[length_tier])
    target_tokens = max(1024, LENGTH_TIERS[length_tier])
    target_chars = int(target_tokens * 3.75)
    real_docs = get_real_long_documents()
    items: List[TaskItem] = []

    for i in range(n_items):
        if real_docs:
            # Concatenate consecutive real long documents if needed to reach target_chars
            chunks: List[str] = []
            tot = 0
            idx = (i * 7 + rng.randrange(len(real_docs))) % len(real_docs)
            while tot < target_chars:
                d = real_docs[idx]
                chunks.append(d)
                tot += len(d) + 2
                idx = (idx + 1) % len(real_docs)
            doc = "\n\n".join(chunks)[: target_chars + 500]
            source = "real_corpus"
        else:
            doc = generate_filler_paragraphs(target_tokens, rng)
            source = "multi_register_fallback"

        items.append(
            TaskItem(
                task_name="delta_ppl",
                family="context_ppl",
                item_id=i,
                length_tier=length_tier,
                prompt=doc,
                gold="",
                distractors=[],
                metadata={"target_tokens": target_tokens, "source": source},
            )
        )
    return items
