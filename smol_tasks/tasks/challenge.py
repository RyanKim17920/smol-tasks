"""
Challenge & Extreme Reasoning Tasks (`challenge.py`):
  1. negation_retraction  (challenge:negation)  - Explicit errata, retracted claims, false-fact suppression
  2. reversal_curse       (challenge:reversal)  - Bidirectional A->B vs B->A binding (Reversal Gap)
  3. multihop_scrambled   (challenge:multihop & extreme:hops / extreme:length_hops)
                          - Messy out-of-order 2..8 hop graph traversal (C->D, A->B, B->C)
  4. hard_elimination     (challenge:logic_state) - 5-6 option elimination & 6-entity occupancy
"""

from __future__ import annotations

import random
from typing import List

from ..filler import weave_clues_into_narrative
from ..types import LENGTH_TIERS, TaskItem

_NAMES = [
    "Maya", "Elena", "Tomas", "Clara", "Owen", "Nadia", "Jonas", "Priya",
    "Lukas", "Hana", "Mateo", "Soren", "Amina", "Felix", "Tessa", "Darius",
    "Miriam", "Caleb", "Keiko", "Rowan", "Freya", "Gideon", "Leila", "Victor",
    "Devon", "Sonia", "Marcus", "Lin", "Samir", "Claire", "Tariq", "Nora",
]


# ---------------------------------------------------------------------------
# 1. Negation & False-Fact Retraction (challenge:negation)
# ---------------------------------------------------------------------------
_NEGATION_DOMAINS = [
    (
        "civic",
        ["Boston", "Seattle", "Denver", "Austin", "Chicago", "Portland", "Atlanta", "Miami"],
        "The regional news desk published a short update on the upcoming energy summit.",
        "An earlier press release mistakenly stated that the summit would be held in {false1}, and a rumor on social media pointed to {false2}, though both reports were officially retracted as false.",
        "After the correction went out, organizers confirmed that the actual host city for the summit is {true}.",
        "When delegates booked their flights following the official correction, they flew to",
    ),
    (
        "tech",
        ["alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "theta"],
        "During the incident postmortem, engineers reviewed what triggered the midnight outage.",
        "The initial automated alert falsely blamed the {false1} cluster, and a hurried chat message wrongly suspected {false2}, before both hypotheses were explicitly ruled out by the trace logs.",
        "The verified root-cause report established that the failure actually originated in the {true} cluster.",
        "When the reliability team drafted the permanent patch, they targeted cluster",
    ),
    (
        "science",
        ["copper", "cobalt", "nickel", "zinc", "silver", "lithium", "titanium", "barium"],
        "In the materials journal, the lab issued an erratum regarding its alloy trial.",
        "A misprinted draft had incorrectly claimed the sample was coated in {false1} rather than {false2}, but the editors retracted that claim completely because neither metal was present.",
        "Spectroscopy later verified that the real trace coating on the alloy was {true}.",
        "Citing the corrected spectroscopy record, subsequent labs tested coatings made of",
    ),
    (
        "business",
        ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Monday"],
        "The operations director circulated a revision to the warehouse audit schedule.",
        "Please disregard the outdated calendar invite listing {false1} and the memo mentioning {false2}; neither of those dates is valid anymore.",
        "The confirmed audit date agreed upon by both teams is {true}.",
        "Updating their schedules to match the revised notice, the inspectors arrived on",
    ),
]


def gen_negation_retraction(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    Tests whether a model suppresses explicitly negated / retracted false facts
    rather than latching onto surface mentions. Randomizes whether the false
    retraction appears BEFORE or AFTER the true statement!
    """
    rng = random.Random(seed + 2121 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        dom, pool, opening, false_tpl, true_tpl, closing = _NEGATION_DOMAINS[i % len(_NEGATION_DOMAINS)]
        true_val, f1, f2, f3 = rng.sample(pool, 4)

        false_sent = false_tpl.format(false1=f1, false2=f2)
        true_sent = true_tpl.format(true=true_val)

        # Half the time put the retraction AFTER the true statement (tests resisting recency of false facts!)
        if i % 2 == 0:
            clues = [false_sent, true_sent]
            order = "false_then_true"
        else:
            clues = [true_sent, false_sent]
            order = "true_then_false"

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[true_val, f1, f2, f3],
            domain=dom,
        )
        items.append(
            TaskItem(
                task_name="negation_retraction",
                family="negation",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {true_val}",
                distractors=[f" {f1}", f" {f2}", f" {f3}"],
                metadata={"order": order, "domain": dom},
            )
        )
    return items


# ---------------------------------------------------------------------------
# 2. Bidirectional / Reversal Curse (challenge:reversal)
# ---------------------------------------------------------------------------
_REVERSAL_DOMAINS = [
    (
        "business",
        ["Helios", "Caldera", "Meridian", "Northstar", "Keystone", "Vanguard", "Solstice", "Dovetail"],
        "The annual directory listed the newly appointed directors for four research initiatives.",
        "{person} serves as the chief director of Project {proj}.",
        # Forward (person -> proj)
        "Looking up {person} in the directory, the initiative they direct is Project",
        # Reverse (proj -> person) — Reversal Curse test!
        "Looking up Project {proj} in the directory, the chief director listed is",
    ),
    (
        "science",
        ["Kestrel", "Bramwell", "Alder", "Corwin", "Linden", "Marlow", "Dunmore", "Falkirk"],
        "The botanical archive paired each newly cataloged fern with the researcher who discovered it.",
        "{person} was the field botanist who discovered the {proj} fern.",
        "Under {person}'s entry in the archive, the specimen credited to them is the",
        "Under the entry for the {proj} fern, the field botanist credited with its discovery is",
    ),
    (
        "tech",
        ["Atlas", "Boreal", "Cobalt", "Echo", "Flint", "Granite", "Stratos", "Polaris"],
        "The engineering wiki documented which maintainer owned each core library.",
        "{person} is the sole maintainer responsible for the {proj} library.",
        "Checking {person}'s profile on the wiki, the core library they maintain is",
        "Checking the ownership table for the {proj} library, the sole maintainer is",
    ),
]


def gen_reversal_curse(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    Bidirectional A->B (even items) vs B->A (odd items) binding over identical
    fact syntax. Comparing even vs odd accuracy directly measures the Reversal Gap!
    """
    rng = random.Random(seed + 2222 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        dom, proj_pool, opening, fact_tpl, fwd_close, rev_close = _REVERSAL_DOMAINS[(i // 2) % len(_REVERSAL_DOMAINS)]
        people = rng.sample(_NAMES, 4)
        projs = rng.sample(proj_pool, 4)
        pairs = list(zip(people, projs))
        rng.shuffle(pairs)

        clues = [fact_tpl.format(person=p, proj=pr) for p, pr in pairs]
        tgt_idx = (i // 2) % 4
        q_p, q_pr = pairs[tgt_idx]

        is_reverse = (i % 2 == 1)
        if not is_reverse:
            closing = fwd_close.format(person=q_p)
            gold = f" {q_pr}"
            dists = [f" {pr}" for idx, (_, pr) in enumerate(pairs) if idx != tgt_idx]
            direction = "forward_A_to_B"
        else:
            closing = rev_close.format(proj=q_pr)
            gold = f" {q_p}"
            dists = [f" {p}" for idx, (p, _) in enumerate(pairs) if idx != tgt_idx]
            direction = "reverse_B_to_A"

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[*people, *projs],
            domain=dom,
        )
        items.append(
            TaskItem(
                task_name="reversal_curse",
                family="reversal",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=gold,
                distractors=dists,
                metadata={"direction": direction, "domain": dom},
            )
        )
    return items


# ---------------------------------------------------------------------------
# 3. Messy Scrambled Multi-Hop Chains (hops = 3, 4, 6, 8)
# ---------------------------------------------------------------------------
_PLACES_EXT = [
    "attic", "cellar", "greenhouse", "pantry", "study", "workshop", "loft", "vault",
    "pharmacy", "laboratory", "archive", "gallery", "mailroom", "studio", "annex", "depot",
]


def make_scrambled_multihop_generator(n_hops: int, task_name: str):
    """
    Factory for messy, out-of-order K-hop graph traversal (K = 3, 4, 6, 8):
      Chain 1: P0 -> P1 -> P2 -> ... -> P_{K-1} -> Location_1
      Chain 2 (distractor): Q0 -> Q1 -> ... -> Q_{K-1} -> Location_2
    ALL edges from BOTH chains are completely scrambled together (e.g., P3->P4, Q1->Q2,
    P0->P1, P2->P3...) so sequential left-to-right scanning fails completely!
    """
    def _gen(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
        rng = random.Random(seed + 2300 + n_hops * 37 + LENGTH_TIERS[length_tier])
        target_tokens = LENGTH_TIERS[length_tier]
        items: List[TaskItem] = []

        # Need 2 * n_hops distinct people across the 2 parallel chains (use surnames/codes if n_hops > 6)
        name_pool = list(_NAMES)
        if 2 * n_hops > len(name_pool):
            name_pool += [f"Agent-{k}" for k in range(1, 20)]

        for i in range(n_items):
            nodes = rng.sample(name_pool, 2 * n_hops)
            chain_a = nodes[:n_hops]
            chain_b = nodes[n_hops:]
            loc_a, loc_b, loc_c = rng.sample(_PLACES_EXT, 3)

            opening = (
                f"During the courier relay, two sealed folders—one started by {chain_a[0]} and "
                f"the other by {chain_b[0]}—passed through several hands before being filed away."
            )

            edges: List[str] = []
            # Build K-1 handoff edges + 1 final storage edge for each chain
            for j in range(n_hops - 1):
                edges.append(f"At one checkpoint, {chain_a[j]} handed the folder they were carrying to {chain_a[j + 1]}.")
                edges.append(f"At another checkpoint, {chain_b[j]} passed the folder they were carrying to {chain_b[j + 1]}.")
            edges.append(f"At the end of the relay, {chain_a[-1]} locked their folder inside the {loc_a}.")
            edges.append(f"At the end of the relay, {chain_b[-1]} locked their folder inside the {loc_b}.")

            # Completely scramble ALL edges out of causal order!
            rng.shuffle(edges)

            ask_a = (i % 2 == 0)
            starter = chain_a[0] if ask_a else chain_b[0]
            gold_loc = loc_a if ask_a else loc_b
            other_loc = loc_b if ask_a else loc_a

            closing = f"Tracing the full chain of handoffs, the folder originally started by {starter} ended up in the"
            prompt = weave_clues_into_narrative(
                opening=opening,
                clues=edges,
                closing=closing,
                target_tokens=target_tokens,
                rng=rng,
                forbidden=[*nodes, loc_a, loc_b, loc_c],
                domain="business",
            )
            items.append(
                TaskItem(
                    task_name=task_name,
                    family="multihop",
                    item_id=i,
                    length_tier=length_tier,
                    prompt=prompt,
                    gold=f" {gold_loc}",
                    distractors=[f" {other_loc}", f" {loc_c}"],
                    metadata={"hops": n_hops, "scrambled": True},
                )
            )
        return items

    return _gen


gen_multihop_3hop = make_scrambled_multihop_generator(3, "multihop_3hop")
gen_multihop_4hop = make_scrambled_multihop_generator(4, "multihop_4hop")
gen_multihop_6hop = make_scrambled_multihop_generator(6, "multihop_6hop")
gen_multihop_8hop = make_scrambled_multihop_generator(8, "multihop_8hop")
