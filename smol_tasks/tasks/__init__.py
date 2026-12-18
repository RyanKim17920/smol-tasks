"""Task registry for SMOL-TASKS (16 tasks across 6 orthogonal reasoning families)."""

from __future__ import annotations

from typing import Dict, List

from ..types import LENGTH_TIERS, TaskSpec
from .challenge import (
    gen_multihop_3hop,
    gen_multihop_4hop,
    gen_multihop_6hop,
    gen_multihop_8hop,
    gen_negation_retraction,
    gen_reversal_curse,
)
from .context_ppl import gen_delta_ppl
from .logic import (
    gen_conditional_modus,
    gen_spatial_frame,
    gen_split_elimination,
    gen_transitive_order,
)
from .math_quant import (
    gen_narrative_ledger,
    gen_number_pattern,
    gen_quant_compare,
)
from .multihop import (
    gen_alias_coref,
    gen_causal_chain,
    gen_kinship_graph,
    gen_multihop_bridge,
)
from .state_icl import (
    gen_container_state,
    gen_frequency_agg,
    gen_realistic_retrieval,
    gen_rule_induction,
    gen_set_membership,
)
from .world_reason import (
    gen_analogical_transfer,
    gen_physical_affordance,
)

ALL_LENGTHS = list(LENGTH_TIERS.keys())
LONG_ONLY_LENGTHS = [k for k in ALL_LENGTHS if k != "short"]

TASK_REGISTRY: Dict[str, TaskSpec] = {
    # Family A: Deductive Logic & Elimination
    "split_elimination": TaskSpec(
        name="split_elimination",
        family="logic",
        description="SMOL-NoLiMa Flagship: Disjunctive elimination across narrative with zero lexical overlap.",
        literature_roots=["NoLiMa", "bAbI", "SimpleLogic"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_split_elimination,
    ),
    "transitive_order": TaskSpec(
        name="transitive_order",
        family="logic",
        description="3-entity relational transitivity (A > B, B > C in scrambled order -> max/min).",
        literature_roots=["EWoK", "bAbI-17/19", "SimpleLogic"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_transitive_order,
    ),
    "conditional_modus": TaskSpec(
        name="conditional_modus",
        family="logic",
        description="Pure-prose Modus Ponens & Modus Tollens (contrapositive) deduction.",
        literature_roots=["ProofWriter", "RuleTaker", "SimpleLogic"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_conditional_modus,
    ),
    "spatial_frame": TaskSpec(
        name="spatial_frame",
        family="logic",
        description="Relative cardinal spatial reasoning (forward & reverse direction inversion).",
        literature_roots=["bAbI-17/19", "EWoK-Spatial"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_spatial_frame,
    ),
    # Family B: Connection & Multi-Hop Relational Reasoning
    "multihop_bridge": TaskSpec(
        name="multihop_bridge",
        family="multihop",
        description="2-hop entity->recipient->location bridging with 3 parallel distractor chains.",
        literature_roots=["HotpotQA", "MuSiQue", "RULER-VT", "BABILong"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_multihop_bridge,
    ),
    "kinship_graph": TaskSpec(
        name="kinship_graph",
        family="multihop",
        description="Compositional family-tree relation traversal in natural prose (stretch >=1B).",
        literature_roots=["CLUTRR"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_kinship_graph,
        core=False,
    ),
    "causal_chain": TaskSpec(
        name="causal_chain",
        family="multihop",
        description="2-hop operational cause-and-effect propagation across 3 circuits (stretch >=1B).",
        literature_roots=["EWoK-Causality", "BABILong"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_causal_chain,
        core=False,
    ),
    "alias_coref": TaskSpec(
        name="alias_coref",
        family="multihop",
        description="Zero-name-overlap long-range role/hometown coreference binding.",
        literature_roots=["LAMBADA", "Winograd", "EWoK-Coref"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_alias_coref,
    ),
    # Family C: Math & Quantitative Reasoning
    "narrative_ledger": TaskSpec(
        name="narrative_ledger",
        family="math",
        description="Running integer inventory arithmetic across 2-3 prose transactions (stretch >=1B).",
        literature_roots=["GSM-Symbolic", "bAbI-Counting"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_narrative_ledger,
        core=False,
    ),
    "number_pattern": TaskSpec(
        name="number_pattern",
        family="math",
        description="In-context numerical sequence induction (arith +/-, alternating, increasing diff).",
        literature_roots=["ARC-Pattern", "Formal-Induction"],
        supports_lengths=["short", "1k", "2k", "4k", "8k", "16k"],
        generator=gen_number_pattern,
    ),
    "quant_compare": TaskSpec(
        name="quant_compare",
        family="math",
        description="Trade-off multiplication comparison (rate * trips) in pure prose (stretch >=1B).",
        literature_roots=["GSM-Symbolic", "SVAMP"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_quant_compare,
        core=False,
    ),
    # Family D: Algorithmic State Tracking
    "container_state": TaskSpec(
        name="container_state",
        family="state",
        description="Latest-update object location tracking with stale-state & recency distractors.",
        literature_roots=["bAbI-2", "Entity-Tracking", "BABILong"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_container_state,
    ),
    "set_membership": TaskSpec(
        name="set_membership",
        family="state",
        description="Dynamic room occupancy tracking (4 enter, 3 leave -> who remains).",
        literature_roots=["bAbI-State", "Parity/Set-Tracking"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_set_membership,
    ),
    "frequency_agg": TaskSpec(
        name="frequency_agg",
        family="state",
        description="Zero-outlier natural-prose heavy-hitter frequency aggregation (low SNR at <600M).",
        literature_roots=["RULER-FWE"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_frequency_agg,
        core=False,
    ),
    # Family E: In-Context Rule Induction & Realistic Retrieval
    "rule_induction": TaskSpec(
        name="rule_induction",
        family="icl",
        description="Natural-prose novel codebook mapping recall (4 key->value pairs).",
        literature_roots=["Zoology-MQAR", "Induction-Heads", "MAD"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_rule_induction,
    ),
    "realistic_retrieval": TaskSpec(
        name="realistic_retrieval",
        family="retrieval",
        description="Zero-outlier natural-prose 4-record retrieval control across short -> 4M.",
        literature_roots=["RULER-MK-NIAH", "NoLiMa-Control"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_realistic_retrieval,
    ),
    # Family F: Context Utilization Control
    "delta_ppl": TaskSpec(
        name="delta_ppl",
        family="context_ppl",
        description="Per-position NLL slope NLL(early) - NLL(late) on coherent long prose.",
        literature_roots=["LongPPL", "SMOL-DELTA-PPL"],
        supports_lengths=LONG_ONLY_LENGTHS,
        generator=gen_delta_ppl,
        is_ppl_task=True,
    ),
    # Family G: Physical & Analogical World Reasoning (replaces noisy MC PIQA/ARC/Winogrande)
    "physical_affordance": TaskSpec(
        name="physical_affordance",
        family="world",
        description="Paired minimal-contrastive physical & scientific causality in pure prose.",
        literature_roots=["PIQA", "EWoK-Physical", "ARC-Easy"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_physical_affordance,
    ),
    "analogical_transfer": TaskSpec(
        name="analogical_transfer",
        family="world",
        description="Pure-prose structural & functional relational analogy transfer.",
        literature_roots=["SAT-Analogy", "EWoK", "Structure-Mapping"],
        supports_lengths=["short", "1k", "2k", "4k", "8k", "16k"],
        generator=gen_analogical_transfer,
    ),
    # Challenge & Extreme Subgroups (negation, bidirectional reversal, scrambled 3-8 hops)
    "negation_retraction": TaskSpec(
        name="negation_retraction",
        family="negation",
        description="Challenge: Explicit retraction & false-fact suppression in realistic errata/postmortems.",
        literature_roots=["Negation-Bench", "False-Fact-Updating"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_negation_retraction,
        core=False,
    ),
    "reversal_curse": TaskSpec(
        name="reversal_curse",
        family="reversal",
        description="Challenge: Bidirectional A->B vs B->A binding (direct Reversal Curse gap).",
        literature_roots=["Reversal-Curse"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_reversal_curse,
        core=False,
    ),
    "multihop_3hop": TaskSpec(
        name="multihop_3hop",
        family="multihop",
        description="Challenge: Scrambled out-of-order 3-hop courier graph traversal.",
        literature_roots=["MuSiQue", "BABILong", "RULER-VT"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_multihop_3hop,
        core=False,
    ),
    "multihop_4hop": TaskSpec(
        name="multihop_4hop",
        family="multihop",
        description="Challenge: Scrambled out-of-order 4-hop courier graph traversal.",
        literature_roots=["MuSiQue", "BABILong", "RULER-VT"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_multihop_4hop,
        core=False,
    ),
    "multihop_6hop": TaskSpec(
        name="multihop_6hop",
        family="multihop",
        description="Extreme: Scrambled out-of-order 6-hop graph traversal (supports up to 4M tokens).",
        literature_roots=["BABILong", "RULER-VT"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_multihop_6hop,
        core=False,
    ),
    "multihop_8hop": TaskSpec(
        name="multihop_8hop",
        family="multihop",
        description="Extreme: Scrambled out-of-order 8-hop graph traversal (supports up to 4M tokens).",
        literature_roots=["BABILong", "RULER-VT"],
        supports_lengths=ALL_LENGTHS,
        generator=gen_multihop_8hop,
        core=False,
    ),
}


# Clean Tier & Subgroup Presets (zero bloat for online tracking + diagnostic Challenge/Extreme!)
TIER_PRESETS: Dict[str, Dict[str, List[str]]] = {
    # Fast 6-task online training tracker (<20s on 1 GPU, high SNR, corr(online, all-18) = 0.997). These are the 6
    # the paper defines and measures (tab_tiers, generate_paper_tables.py ONLINE_TASKS, make_paper_figures.py,
    # train_ref_baseline.py). Before 2026-12-17 this preset listed 5 different tasks (split_elimination,
    # set_membership, realistic_retrieval, number_pattern, physical_affordance); "online" scores logged through it
    # before then are that 5-task mean, not comparable with this one.
    "online": {
        "tasks": [
            "split_elimination",
            "realistic_retrieval",
            "negation_retraction",
            "container_state",
            "reversal_curse",
            "physical_affordance",
        ],
        "lengths": ["short"],
    },
    # 10-task Easy suite (matches paper Table tab:tiers)
    "easy": {
        "tasks": [
            "split_elimination",
            "conditional_modus",
            "container_state",
            "negation_retraction",
            "transitive_order",
            "reversal_curse",
            "realistic_retrieval",
            "physical_affordance",
            "analogical_transfer",
            "number_pattern",
        ],
        "lengths": ["short"],
    },
    # 8-task Challenge suite (matches paper Table tab:tiers)
    "challenge": {
        "tasks": [
            "rule_induction",
            "set_membership",
            "spatial_frame",
            "multihop_bridge",
            "multihop_3hop",
            "multihop_4hop",
            "multihop_6hop",
            "multihop_8hop",
        ],
        "lengths": ["short"],
    },
    # Challenge subgroups (ARC-C analog with clean per-subgroup reporting)
    "challenge:multihop": {
        "tasks": ["multihop_bridge", "multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"],
        "lengths": ["short"],
    },
    "challenge:logic_state": {
        "tasks": ["rule_induction", "set_membership", "spatial_frame"],
        "lengths": ["short"],
    },
    "challenge:context": {
        "tasks": ["split_elimination", "realistic_retrieval", "set_membership", "multihop_bridge", "delta_ppl"],
        "lengths": ["1k", "4k", "16k"],
    },
    # Extreme stress subgroups
    "extreme:length": {
        "tasks": ["realistic_retrieval", "split_elimination", "set_membership", "delta_ppl"],
        "lengths": ["64k", "256k", "1m", "2m", "4m"],
    },
    "extreme:hops": {
        "tasks": ["multihop_6hop", "multihop_8hop"],
        "lengths": ["short", "1k", "4k"],
    },
    "extreme:length_hops": {
        "tasks": ["multihop_4hop", "multihop_6hop", "multihop_8hop"],
        "lengths": ["64k", "256k", "1m", "4m"],
    },
}


def list_tasks(family: str | None = None, core_only: bool = False) -> List[str]:
    out = []
    for name, spec in TASK_REGISTRY.items():
        if family and spec.family != family:
            continue
        if core_only and not spec.core:
            continue
        out.append(name)
    return out
