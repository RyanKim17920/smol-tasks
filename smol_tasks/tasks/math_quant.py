"""
Family C: Math & Quantitative Reasoning (Pure Prose Continuation, Zero LaTeX/Boxes).

Tasks:
  9.  narrative_ledger  (Running integer inventory/state arithmetic across narrative)
  10. number_pattern    (In-context arithmetic / alternating / geometric sequence induction)
  11. quant_compare     (Natural-prose multiplication/rate total & comparison)
"""

from __future__ import annotations

import random
from typing import List

from ..filler import weave_clues_into_narrative
from ..types import LENGTH_TIERS, TaskItem

_NAMES = [
    "Tomas", "Maya", "Elena", "Clara", "Owen", "Nadia", "Jonas", "Priya",
    "Lukas", "Hana", "Mateo", "Soren", "Amina", "Felix", "Tessa", "Darius",
]
_ITEMS = [
    ("crates of pears", "crates"),
    ("loaves of bread", "loaves"),
    ("baskets of apples", "baskets"),
    ("jars of honey", "jars"),
    ("bundles of wool", "bundles"),
    ("sacks of flour", "sacks"),
    ("bottles of cider", "bottles"),
    ("lanterns", "lanterns"),
]


def _nearby_int_distractors(ans: int, rng: random.Random, k: int = 3) -> List[str]:
    """Generate plausible nearby positive integer distractors (never equal to ans)."""
    cands = [ans + d for d in (-3, -2, -1, 1, 2, 3, 4, -4) if ans + d > 0]
    chosen = rng.sample(cands, min(k, len(cands)))
    return [f" {c}" for c in chosen]


def gen_narrative_ledger(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    Running quantitative state across 2-3 natural add/subtract events in prose.
    Small integers (2..40) so small base models can actually reason without
    multi-digit carry noise, yet zero format tricks.
    """
    rng = random.Random(seed + 909 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        name = rng.choice(_NAMES)
        full_item, short_item = rng.choice(_ITEMS)
        start = rng.randint(8, 22)
        sub1 = rng.randint(2, min(7, start - 3))
        add1 = rng.randint(2, 8)
        cur = start - sub1 + add1

        opening = f"{name} started the market day with {start} {full_item} stacked on the wooden cart."
        clues = [
            f"At the river stall, {name} sold {sub1} {short_item} to a passing merchant.",
            f"Before noon, a helper loaded {add1} more {short_item} onto the back of the cart.",
        ]
        # Add a 3rd step on half the items for varied difficulty
        if i % 2 == 1:
            sub2 = rng.randint(1, min(5, cur - 2))
            cur -= sub2
            clues.append(f"In the afternoon, {name} gave {sub2} {short_item} to the harbor baker.")

        closing = f"Counting everything still left on the cart at dusk, {name} had"
        dists = _nearby_int_distractors(cur, rng, k=3)
        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[name, short_item],
        )
        items.append(
            TaskItem(
                task_name="narrative_ledger",
                family="math",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {cur}",
                distractors=dists,
                metadata={"n_ops": len(clues), "answer": cur},
            )
        )
    return items


_LOG_STEMS = [
    "In the lab notebook, the hourly temperature readings followed a clear sequence: {seq}, and at the next hour it read",
    "On the transit dashboard, the daily commuter counts (in hundreds) progressed as {seq}, and on the next day it reached",
    "In the quarterly sales memo, weekly unit shipments moved steadily: {seq}, and in the following week they reached",
    "The telemetry monitor logged active server connections every ten minutes: {seq}, and at the next interval it showed",
    "During the botany trial, the plant heights in millimeters recorded each morning were {seq}, and on the next morning it measured",
    "In the tournament recap, the team's cumulative points after each round stood at {seq}, and after the next round they stood at",
    "Along the highway construction zone, the numbered survey markers appeared in order: {seq}, and the very next marker read",
    "In the factory throughput log, batches completed per shift followed the pattern {seq}, and on the next shift it reached",
]


def gen_number_pattern(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    In-context numerical sequence induction in natural prose (arithmetic +, arithmetic -,
    alternating +a/+b, or doubling/small quadratic).
    """
    rng = random.Random(seed + 1010 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    seen = set()
    for i in range(n_items):
        for _attempt in range(50):
            kind = i % 4
            if kind == 0:
                a0 = rng.randint(2, 35)
                d = rng.randint(2, 11)
                seq = [a0 + t * d for t in range(5)]
                ans = a0 + 5 * d
                pname = "arith_inc"
            elif kind == 1:
                d = rng.randint(2, 9)
                ans = rng.randint(3, 35)
                seq = [ans + (5 - t) * d for t in range(5)]
                pname = "arith_dec"
            elif kind == 2:
                a0 = rng.randint(2, 30)
                da = rng.randint(2, 7)
                db = rng.randint(1, 6)
                if da == db:
                    db += 1
                seq = [a0]
                for t in range(5):
                    seq.append(seq[-1] + (da if t % 2 == 0 else db))
                ans = seq.pop()
                pname = "alternating"
            else:
                a0 = rng.randint(2, 40)
                step_start = rng.randint(1, 3)
                seq = [a0]
                for t in range(step_start, step_start + 5):
                    seq.append(seq[-1] + t)
                ans = seq.pop()
                pname = "inc_diff"

            seq_str = ", ".join(str(x) for x in seq)
            stem = _LOG_STEMS[(i + _attempt) % len(_LOG_STEMS)].format(seq=seq_str)
            if stem not in seen:
                seen.add(stem)
                break
        opening = "The observer kept a tidy table of measurements across the week."
        if target_tokens <= 0:
            prompt = stem
        else:
            prompt = weave_clues_into_narrative(
                opening=opening,
                clues=[],
                closing=stem,
                target_tokens=target_tokens,
                rng=rng,
            )
        dists = _nearby_int_distractors(ans, rng, k=3)
        items.append(
            TaskItem(
                task_name="number_pattern",
                family="math",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {ans}",
                distractors=dists,
                metadata={"pattern": pname, "answer": ans},
            )
        )
    return items


_RATE_SCENARIOS = [
    ("ferry", "passengers", "trips", "north", "south"),
    ("wagon", "barrels", "deliveries", "east", "west"),
    ("boat", "crates", "runs", "upper", "lower"),
    ("cart", "sacks", "loads", "red", "blue"),
]


def gen_quant_compare(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    Natural-prose quantitative comparison of two multi-step totals (A*B vs C*D),
    avoiding direct arithmetic memorization by comparing which entity carried more/fewer.
    """
    rng = random.Random(seed + 1111 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        vehicle, unit, trip_word, label1, label2 = rng.choice(_RATE_SCENARIOS)
        # Ensure totals are clearly distinct without trivial dominance on both factors
        while True:
            r1, t1 = rng.randint(3, 9), rng.randint(2, 6)
            r2, t2 = rng.randint(3, 9), rng.randint(2, 6)
            tot1, tot2 = r1 * t1, r2 * t2
            # Force trade-off (one has higher rate, other has more trips) so heuristics fail!
            if tot1 != tot2 and ((r1 > r2 and t1 < t2) or (r1 < r2 and t1 > t2)):
                break

        opening = f"Two supply teams moved {unit} across the harbor before noon."
        clues = [
            f"The {label1} {vehicle} carried {r1} {unit} per trip and completed {t1} full {trip_word}.",
            f"The {label2} {vehicle} carried {r2} {unit} per trip and completed {t2} full {trip_word}.",
        ]
        rng.shuffle(clues)

        ask_more = (i % 2 == 0)
        if ask_more:
            gold_lbl = label1 if tot1 > tot2 else label2
            dist_lbl = label2 if tot1 > tot2 else label1
            closing = f"Adding up the morning totals, the team that moved more {unit} overall was the"
        else:
            gold_lbl = label1 if tot1 < tot2 else label2
            dist_lbl = label2 if tot1 < tot2 else label1
            closing = f"Adding up the morning totals, the team that moved fewer {unit} overall was the"

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[label1, label2, vehicle],
        )
        items.append(
            TaskItem(
                task_name="quant_compare",
                family="math",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {gold_lbl}",
                distractors=[f" {dist_lbl}"],
                metadata={"tot1": tot1, "tot2": tot2, "ask_more": ask_more},
            )
        )
    return items
