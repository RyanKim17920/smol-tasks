"""
Family B: Connection & Multi-Hop Relational Reasoning (Multi-Register Pure Continuation).

Diversified across workplace, museum/archive, medical lab, campus, journalism,
and travel settings so multi-hop binding is not tied to one story style.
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

# Diverse settings for 2-hop multihop_bridge: (opening, objects, locations, hop1_tpl, hop2_tpl, closing_tpl)
_BRIDGE_SETTINGS = [
    (
        "Before leaving for a weeklong trip, {a}, {c}, and {e} each handed an important item to a colleague.",
        ["brass compass", "silver locket", "leather satchel", "pocket watch", "glass prism", "ivory flute"],
        ["attic", "cellar", "greenhouse", "pantry", "study", "workshop", "loft", "vault"],
        "At the station, {src} handed the {obj} to {mid} for safekeeping.",
        "Once back at the house, {mid} tucked the newly entrusted parcel safely inside the {loc}.",
        "When {src} returned the following week to pick up the {obj}, it was waiting inside the",
    ),
    (
        "During the hospital lab handoff, {a}, {c}, and {e} each transferred a labeled specimen to a technician.",
        ["blood sample", "tissue slide", "water vial", "soil core", "swab kit", "culture plate"],
        ["freezer", "incubator", "centrifuge", "cabinet", "cooler", "locker", "vault", "rack"],
        "At the intake desk, {src} passed the {obj} to {mid} for processing.",
        "Later that shift, {mid} logged and stored the incoming specimen inside the {loc}.",
        "When {src} needed to inspect the {obj} the next morning, it was sitting inside the",
    ),
    (
        "Ahead of the museum renovation, {a}, {c}, and {e} each entrusted an artifact to a curator.",
        ["bronze coin", "ceramic bowl", "painted scroll", "carved seal", "woven tapestry", "marble bust"],
        ["basement", "gallery", "annex", "archive", "rotunda", "storeroom", "mezzanine", "wing"],
        "In the loading bay, {src} signed the {obj} over to {mid}.",
        "Before closing time, {mid} secured the newly received artifact inside the {loc}.",
        "When {src} arrived on Monday to photograph the {obj}, it was stored in the",
    ),
    (
        "During the office relocation, {a}, {c}, and {e} each gave a piece of equipment to an assistant.",
        ["backup drive", "laser printer", "audio mixer", "camera lens", "circuit tester", "label maker"],
        ["closet", "lobby", "studio", "mailroom", "lounge", "pantry", "server room", "bullpen"],
        "Near the elevator, {src} handed the {obj} to {mid} to carry upstairs.",
        "After lunch, {mid} placed the borrowed gear down inside the {loc}.",
        "When {src} went looking for the {obj} before the demo, it was waiting in the",
    ),
]


def gen_multihop_bridge(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 505 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        open_tpl, obj_pool, loc_pool, h1_tpl, h2_tpl, close_tpl = _BRIDGE_SETTINGS[i % len(_BRIDGE_SETTINGS)]
        p_a, p_b, p_c, p_d, p_e, p_f = rng.sample(_NAMES, 6)
        obj1, obj2, obj3 = rng.sample(obj_pool, 3)
        loc1, loc2, loc3 = rng.sample(loc_pool, 3)

        opening = open_tpl.format(a=p_a, c=p_c, e=p_e)
        hop1 = [
            h1_tpl.format(src=p_a, obj=obj1, mid=p_b),
            h1_tpl.format(src=p_c, obj=obj2, mid=p_d),
            h1_tpl.format(src=p_e, obj=obj3, mid=p_f),
        ]
        hop2 = [
            h2_tpl.format(mid=p_b, loc=loc1),
            h2_tpl.format(mid=p_d, loc=loc2),
            h2_tpl.format(mid=p_f, loc=loc3),
        ]
        rng.shuffle(hop1)
        rng.shuffle(hop2)

        idx = i % 3
        q_owner, q_obj, gold_loc = [(p_a, obj1, loc1), (p_c, obj2, loc2), (p_e, obj3, loc3)][idx]
        dists = [l for l in (loc1, loc2, loc3) if l != gold_loc]

        closing = close_tpl.format(src=q_owner, obj=q_obj)
        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=hop1 + hop2,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[p_a, p_b, p_c, p_d, p_e, p_f, loc1, loc2, loc3],
        )
        items.append(
            TaskItem(
                task_name="multihop_bridge",
                family="multihop",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {gold_loc}",
                distractors=[f" {d}" for d in dists],
                metadata={"hops": 2, "n_chains": 3},
            )
        )
    return items


# Keep stretch tasks (`kinship_graph`, `causal_chain`) available for --tasks all
_FEMALE_NAMES = ["Hannah", "Clara", "Nadia", "Elena", "Maya", "Priya", "Tessa", "Miriam", "Keiko", "Freya", "Leila", "Amina"]
_MALE_NAMES = ["Lucas", "Owen", "Tomas", "Jonas", "Mateo", "Soren", "Felix", "Darius", "Caleb", "Rowan", "Gideon", "Victor"]

_KINSHIP_PATTERNS = [
    ("grandmother", ["aunt", "sister", "cousin"], lambda f1, m1, c1: (f"{f1} is the mother of {m1}.", f"Years later, {m1} became the father of {c1}.", f"At the family gathering, {c1} ran across the lawn to hug {f1}, who was {c1}'s")),
    ("grandfather", ["uncle", "brother", "cousin"], lambda m1, f1, c1: (f"{m1} is the father of {f1}.", f"Later on, {f1} became the mother of {c1}.", f"At the holiday dinner, {c1} sat beside {m1}, who was {c1}'s")),
    ("uncle", ["grandfather", "brother", "cousin"], lambda m1, f1, c1: (f"{m1} is the older brother of {f1}.", f"Eventually, {f1} became the mother of {c1}.", f"Every summer, {c1} went fishing with {m1}, who was {c1}'s")),
    ("aunt", ["grandmother", "sister", "cousin"], lambda f1, m1, c1: (f"{f1} is the younger sister of {m1}.", f"Years afterward, {m1} became the father of {c1}.", f"During the autumn visit, {c1} baked bread with {f1}, who was {c1}'s")),
    ("nephew", ["son", "brother", "cousin"], lambda f1, f2, m1: (f"{f1} is the sister of {f2}.", f"Not long ago, {f1} had a son named {m1}.", f"On his birthday, {f2} gave a carved toy boat to {m1}, who was {f2}'s")),
    ("niece", ["daughter", "sister", "cousin"], lambda m1, m2, f1: (f"{m1} is the brother of {m2}.", f"Some years ago, {m1} had a daughter named {f1}.", f"At the graduation ceremony, {m2} proudly applauded {f1}, who was {m2}'s")),
]


def gen_kinship_graph(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 606 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []
    for i in range(n_items):
        pat_idx = i % len(_KINSHIP_PATTERNS)
        gold_rel, dists, builder = _KINSHIP_PATTERNS[pat_idx]
        f_names = rng.sample(_FEMALE_NAMES, 3)
        m_names = rng.sample(_MALE_NAMES, 3)
        if pat_idx in (0, 3):
            a, b, c = f_names[0], m_names[0], rng.choice([f_names[1], m_names[1]])
        elif pat_idx in (1, 2):
            a, b, c = m_names[0], f_names[0], rng.choice([f_names[1], m_names[1]])
        elif pat_idx == 4:
            a, b, c = f_names[0], f_names[1], m_names[0]
        else:
            a, b, c = m_names[0], m_names[1], f_names[0]
        c1, c2, closing = builder(a, b, c)
        clues = [c1, c2]
        rng.shuffle(clues)
        prompt = weave_clues_into_narrative(
            opening="The family archive recorded how several relatives were connected.",
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[a, b, c, gold_rel, *dists],
        )
        items.append(TaskItem("kinship_graph", "multihop", i, length_tier, prompt, f" {gold_rel}", [f" {d}" for d in dists], {"relation": gold_rel}))
    return items


_SUBSYSTEMS = [
    ("valve", ["alpha", "beta", "gamma", "delta"], "pump", ["one", "two", "three", "four"], "cooling tank", ["north", "south", "east", "west"]),
    ("breaker", ["red", "blue", "green", "yellow"], "relay", ["first", "second", "third", "fourth"], "signal lamp", ["upper", "lower", "outer", "inner"]),
    ("canal", ["cedar", "birch", "pine", "oak"], "wheel", ["east", "west", "north", "south"], "grain mill", ["old", "new", "high", "low"]),
]


def gen_causal_chain(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 707 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []
    for i in range(n_items):
        a_type, a_names, b_type, b_names, c_type, c_names = _SUBSYSTEMS[i % len(_SUBSYSTEMS)]
        a_sel, b_sel, c_sel = rng.sample(a_names, 3), rng.sample(b_names, 3), rng.sample(c_names, 3)
        hop1 = [f"The {a_sel[j]} {a_type} feeds directly into {b_type} {b_sel[j]}." for j in range(3)]
        hop2 = [f"In turn, {b_type} {b_sel[j]} supplies power to the {c_sel[j]} {c_type}." for j in range(3)]
        rng.shuffle(hop1)
        rng.shuffle(hop2)
        tgt = i % 3
        event = f"During the midnight squall, the {a_sel[tgt]} {a_type} jammed completely, while the other lines stayed intact."
        gold_c = c_sel[tgt]
        dists = [c for c in c_sel if c != gold_c]
        prompt = weave_clues_into_narrative(
            opening=f"The station manual described three independent lines linking each {a_type} to a {c_type}.",
            clues=hop1 + hop2 + [event],
            closing=f"As a direct result of that jam, the only {c_type} that stopped running was the",
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[*a_sel, *b_sel, *c_sel],
        )
        items.append(TaskItem("causal_chain", "multihop", i, length_tier, prompt, f" {gold_c}", [f" {d}" for d in dists], {"hops": 2}))
    return items


_COREF_SETTINGS = [
    # Conference speakers
    (
        "Three keynote speakers checked into the symposium hotel on Tuesday evening.",
        ["biologist", "architect", "economist", "physicist", "historian", "linguist", "chemist", "geologist"],
        ["Osaka", "Zurich", "Boston", "Lisbon", "Dublin", "Toronto", "Vienna", "Seattle"],
        "{p}, a visiting {role}, had flown in that morning from {loc}.",
        "Over coffee, the moderator asked the {role} about recent work back in",
        "When a courier arrived with a package from {loc}, the receptionist handed it straight to",
    ),
    # Editorial newsroom
    (
        "Three correspondents dialed into the morning editorial meeting.",
        ["photographer", "columnist", "fact-checker", "producer", "cartoonist", "correspondent", "archivist", "analyst"],
        ["Chicago", "Denver", "Austin", "Portland", "Atlanta", "Detroit", "Phoenix", "Newark"],
        "{p}, the senior {role}, filed a dispatch from the bureau in {loc}.",
        "After the briefing, the managing editor asked the {role} for an update from",
        "When an urgent wire arrived from {loc}, the desk clerk forwarded it directly to",
    ),
    # Trade / craft guild
    (
        "Three artisans signed the exhibition register before the doors opened.",
        ["clockmaker", "botanist", "cartographer", "violist", "carpenter", "glassblower", "sculptor", "weaver"],
        ["Bristol", "Ghent", "Bergen", "Halifax", "Bilbao", "Galway", "Nantes", "Odense"],
        "{p}, a trained {role}, had traveled all day from {loc}.",
        "At the reception, a visitor asked the {role} about the workshops in",
        "When a shipping crate arrived bearing the stamp of {loc}, the steward directed it to",
    ),
    # Hospital rounds
    (
        "Three specialists joined the morning consultation at the regional medical center.",
        ["cardiologist", "radiologist", "surgeon", "pediatrician", "neurologist", "pharmacist", "therapist", "pathologist"],
        ["Oslo", "Prague", "Milan", "Lyon", "Madrid", "Athens", "Munich", "Warsaw"],
        "{p}, the lead {role}, had previously practiced for a decade in {loc}.",
        "During lunch, a resident asked the {role} about clinical protocols used in",
        "When a former colleague called from {loc}, the switchboard connected the call to",
    ),
]


# Semantic role -> zero-lexical-overlap paraphrase (prevents literal keyword lookup!)
_ROLE_PARAPHRASES = {
    "biologist": "life-sciences researcher",
    "architect": "building designer",
    "economist": "financial markets scholar",
    "physicist": "quantum-mechanics researcher",
    "historian": "past-century scholar",
    "linguist": "human-language researcher",
    "chemist": "molecular-reactions scientist",
    "geologist": "rock-strata specialist",
    "photographer": "camera operator",
    "columnist": "opinion writer",
    "fact-checker": "verification editor",
    "producer": "broadcast director",
    "cartoonist": "satirical illustrator",
    "correspondent": "field reporter",
    "archivist": "records keeper",
    "analyst": "data researcher",
    "clockmaker": "timepiece artisan",
    "botanist": "plant specialist",
    "cartographer": "map drawer",
    "violist": "string musician",
    "carpenter": "woodworking craftsman",
    "glassblower": "molten-glass artisan",
    "sculptor": "stone-carving artist",
    "weaver": "textile-loom artisan",
    "cardiologist": "heart specialist",
    "radiologist": "medical-imaging doctor",
    "surgeon": "operating-room physician",
    "pediatrician": "children's doctor",
    "neurologist": "brain-and-nerve specialist",
    "pharmacist": "prescription specialist",
    "therapist": "rehabilitation clinician",
    "pathologist": "tissue-diagnostics doctor",
}


def gen_alias_coref(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 808 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        opening, role_pool, loc_pool, intro_tpl, q1_tpl, q2_tpl = _COREF_SETTINGS[i % len(_COREF_SETTINGS)]
        people = rng.sample(_NAMES, 3)
        roles = rng.sample(role_pool, 3)
        locs = rng.sample(loc_pool, 3)

        intro_variants = [
            intro_tpl,
            intro_tpl.replace("had flown in that morning from", "arrived on the early flight from")
                     .replace("filed a dispatch from the bureau in", "sent in a report from")
                     .replace("had traveled all day from", "came in by train from")
                     .replace("had previously practiced for a decade in", "spent years working in"),
            intro_tpl.replace("had flown in that morning from", "traveled overnight from")
                     .replace("filed a dispatch from the bureau in", "called in from the office in")
                     .replace("had traveled all day from", "journeyed over from")
                     .replace("had previously practiced for a decade in", "previously directed a unit in"),
        ]
        clues = [intro_variants[j].format(p=people[j], role=roles[j], loc=locs[j]) for j in range(3)]
        rng.shuffle(clues)

        tgt = i % 3
        if i % 2 == 0:
            # Zero-keyword-overlap: paraphrase the profession instead of repeating it!
            paraphrase = _ROLE_PARAPHRASES[roles[tgt]]
            closing = q1_tpl.format(role=paraphrase)
            gold = f" {locs[tgt]}"
            dists = [f" {l}" for idx, l in enumerate(locs) if idx != tgt]
            qtype = "role_paraphrase_to_loc"
        else:
            closing = q2_tpl.format(loc=locs[tgt])
            gold = f" {people[tgt]}"
            dists = [f" {p}" for idx, p in enumerate(people) if idx != tgt]
            qtype = "loc_to_name"

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[*people, *roles, *locs],
        )
        items.append(
            TaskItem(
                task_name="alias_coref",
                family="multihop",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=gold,
                distractors=dists,
                metadata={"qtype": qtype},
            )
        )
    return items
