"""
Family D & E: Algorithmic State Tracking & In-Context Rule Induction (Multi-Register).

Diversified across home, office, hospital, warehouse, transit, software ops,
and music/stage domains with varied syntactic patterns.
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

_CONTAINER_SETTINGS = [
    (
        "Throughout the afternoon, {p1} and {p2} reorganized items around the house.",
        ["silver locket", "brass compass", "leather journal", "pocket watch", "copper kettle", "wooden flute"],
        ["attic", "cellar", "pantry", "study", "kitchen", "greenhouse", "parlor", "workshop"],
        "When {p1} went to fetch the {obj} that evening, it was waiting in the",
    ),
    (
        "During the clinic inventory check, {p1} and {p2} moved equipment between departments.",
        ["ultrasound probe", "oxygen gauge", "vaccine tray", "digital scale", "scanner wand", "sample box"],
        ["pharmacy", "laboratory", "ward", "clinic", "dispensary", "office", "locker", "vault"],
        "When {p1} needed the {obj} before the night shift, it was waiting in the",
    ),
    (
        "Before the film shoot began, {p1} and {p2} shifted props across the studio lot.",
        ["boom mic", "tripod head", "light meter", "script binder", "filter case", "cable reel"],
        ["wardrobe", "control room", "greenroom", "editing bay", "lobby", "soundstage", "garage", "office"],
        "When {p1} went back for the {obj} right before rolling, it was sitting in the",
    ),
    (
        "Ahead of the warehouse audit, {p1} and {p2} relocated pallets between zones.",
        ["steel manifold", "rubber gasket", "copper coil", "battery pack", "hydraulic pump", "filter drum"],
        ["annex", "mezzanine", "bay", "shed", "dock", "vault", "depot", "alcove"],
        "When the driver arrived to pick up the {obj}, it was staged in the",
    ),
]


# Zero-keyword-overlap object paraphrases for container_state closing sentences
_OBJECT_PARAPHRASES = {
    "silver locket": "keepsake pendant",
    "brass compass": "navigation dial",
    "leather journal": "bound notebook",
    "pocket watch": "small timepiece",
    "copper kettle": "tea vessel",
    "wooden flute": "wind instrument",
    "ultrasound probe": "imaging wand",
    "oxygen gauge": "pressure dial",
    "vaccine tray": "chilled vial carrier",
    "digital scale": "weighing unit",
    "scanner wand": "barcode reader",
    "sample box": "specimen case",
    "boom mic": "overhead microphone",
    "tripod head": "camera mount",
    "light meter": "exposure gauge",
    "script binder": "dialogue folder",
    "filter case": "lens kit",
    "cable reel": "cord spool",
    "steel manifold": "pipe assembly",
    "rubber gasket": "sealing ring",
    "copper coil": "wound wire spool",
    "battery pack": "power cell",
    "hydraulic pump": "fluid compressor",
    "filter drum": "intake canister",
}


def gen_container_state(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 1212 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        open_tpl, obj_pool, room_pool, close_tpl = _CONTAINER_SETTINGS[i % len(_CONTAINER_SETTINGS)]
        p1, p2 = rng.sample(_NAMES, 2)
        obj_tgt, obj_dist = rng.sample(obj_pool, 2)
        r1, r2, r3, r4 = rng.sample(room_pool, 4)

        opening = open_tpl.format(p1=p1, p2=p2)
        clues = [
            f"First, {p1} placed the {obj_tgt} inside the {r1}.",
            f"Shortly afterward, {p2} carried the {obj_dist} over to the {r2}.",
            f"A bit later, {p1} moved the {obj_tgt} out of the {r1} and into the {r3}.",
        ]
        if i % 2 == 0:
            clues.append(f"Finally, {p2} relocated the {obj_dist} into the {r4}.")
            gold_room = r3
            dists = [r1, r2, r4]
        else:
            clues.append(f"Finally, {p1} moved the {obj_tgt} one last time into the {r4}.")
            gold_room = r4
            dists = [r1, r2, r3]

        # Paraphrase target object in closing so literal string matching fails!
        obj_para = _OBJECT_PARAPHRASES[obj_tgt]
        closing = close_tpl.format(p1=p1, obj=obj_para)
        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[p1, p2, r1, r2, r3, r4],
        )
        items.append(
            TaskItem(
                task_name="container_state",
                family="state",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {gold_room}",
                distractors=[f" {d}" for d in dists],
                metadata={"last_was_distractor": i % 2 == 0},
            )
        )
    return items


_MEMBERSHIP_SETTINGS = [
    (
        "cabin",
        "When the storm began, {names} all gathered inside the warm cabin.",
        [
            "After twenty minutes, {p} put on a coat and walked back home.",
            "Before long, {p} waved goodbye and stepped outside for the night.",
            "A bit later, {p} picked up a bag and headed down the road.",
        ],
        "By the time the fire burned low, the only person still sitting in the cabin was",
    ),
    (
        "boardroom",
        "At nine sharp, {names} sat down together in the glass boardroom.",
        [
            "Midway through the agenda, {p} excused themselves to catch a flight.",
            "Ten minutes later, {p} closed a laptop and returned to the fourth floor.",
            "Before the coffee cooled, {p} stepped out to take an urgent client call.",
        ],
        "When the secretary brought in the printed contracts, the only attendee left in the boardroom was",
    ),
    (
        "laboratory",
        "Before the overnight run, {names} were all working inside the optics laboratory.",
        [
            "Around midnight, {p} logged off the terminal and headed to the dormitory.",
            "An hour later, {p} hung up a lab coat and left for the night.",
            "Shortly after two, {p} packed up a notebook and walked out to the parking lot.",
        ],
        "When the morning supervisor unlocked the door at dawn, the only researcher still inside the laboratory was",
    ),
    (
        "dining car",
        "As the express train pulled out of Zurich, {names} shared a table in the dining car.",
        [
            "At the first station stop, {p} gathered a suitcase and disembarked.",
            "Half an hour later, {p} paid the bill and walked back to the sleeper compartment.",
            "Just before the tunnel, {p} thanked the waiter and strolled toward the lounge.",
        ],
        "When the conductor came through to punch tickets, the only passenger still seated in the dining car was",
    ),
    (
        "studio",
        "During the late rehearsal, {names} crowded into the recording studio.",
        [
            "After the third chorus, {p} set down a guitar and drove home.",
            "Twenty minutes later, {p} grabbed a jacket and slipped out the back exit.",
            "Before the final mixdown, {p} thanked the producer and left for dinner.",
        ],
        "When the engineer finally switched off the console, the only musician still in the studio was",
    ),
]


def gen_set_membership(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 1313 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        space, open_tpl, leave_tpls, closing = _MEMBERSHIP_SETTINGS[i % len(_MEMBERSHIP_SETTINGS)]
        people = rng.sample(_NAMES, 4)
        stayer = rng.choice(people)
        leavers = [p for p in people if p != stayer]
        rng.shuffle(leavers)

        names_str = f"{people[0]}, {people[1]}, {people[2]}, and {people[3]}"
        opening = open_tpl.format(names=names_str)
        clues = [tpl.format(p=leaver) for leaver, tpl in zip(leavers, leave_tpls)]

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=people,
        )
        items.append(
            TaskItem(
                task_name="set_membership",
                family="state",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {stayer}",
                distractors=[f" {l}" for l in leavers],
                metadata={"n_people": 4, "space": space},
            )
        )
    return items


_FREQ_DOMAINS = [
    ("birds", "bird", ["heron", "sparrow", "falcon", "swallow", "pelican", "kingfisher", "wren", "osprey"], "The naturalist recorded every sighting along the marsh trail during the week.", "Near the reeds, the observer spotted a {x} gliding low above the water.", "Reviewing the full week of field notes, the bird spotted more often than any other was the"),
    ("vessels", "vessel", ["schooner", "barge", "sloop", "cutter", "trawler", "ferry", "skiff", "tugboat"], "The harbormaster logged each passing craft from the watchtower.", "At the turn of the tide, a {x} passed slowly beneath the outer beacon.", "Looking back over the entire watch log, the craft seen more often than any other was the"),
]


def gen_frequency_agg(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 1414 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []
    for i in range(n_items):
        plural, singular, pool, opening, obs_tpl, closing = _FREQ_DOMAINS[i % len(_FREQ_DOMAINS)]
        cands = rng.sample(pool, 4)
        winner, distractors = cands[0], cands[1:]
        mentions = [winner] * 4 + [distractors[0]] * 2 + [distractors[1], distractors[2]]
        rng.shuffle(mentions)
        if i % 2 == 0 and mentions[-1] == winner:
            for idx in range(len(mentions) - 1):
                if mentions[idx] != winner:
                    mentions[idx], mentions[-1] = mentions[-1], mentions[idx]
                    break
        prompt = weave_clues_into_narrative(opening, [obs_tpl.format(x=m) for m in mentions], closing, target_tokens, rng, forbidden=cands)
        items.append(TaskItem("frequency_agg", "state", i, length_tier, prompt, f" {winner}", [f" {d}" for d in distractors], {"domain": plural}))
    return items


_INDUCTION_DOMAINS = [
    # Maritime flags
    (
        ["red", "blue", "green", "white", "yellow", "black", "orange", "purple"],
        ["storm", "fog", "tide", "calm", "frost", "wind", "rain", "squall"],
        "The harbor signal manual listed four flag warnings for passing crews.",
        "A {k} flag raised on the mast always meant {v}.",
        "When the lookout spotted the {k} flag snapping in the wind, the crew prepared for",
    ),
    # Hospital alert codes
    (
        ["amber", "silver", "cobalt", "crimson", "emerald", "violet", "ivory", "scarlet"],
        ["triage", "oxygen", "trauma", "backup", "quarantine", "pharmacy", "radiology", "pediatrics"],
        "The hospital operations binder assigned each color code to a specific wing.",
        "Paging code {k} over the intercom always alerted the {v} desk.",
        "When code {k} echoed across the corridor speakers, the duty nurse immediately called",
    ),
    # Software / DevOps status badges
    (
        ["alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "theta"],
        ["cache", "billing", "search", "login", "storage", "analytics", "routing", "queue"],
        "In the incident runbook, each Greek tag corresponded to one production microservice.",
        "An alert tagged {k} always originated from the {v} service.",
        "When an alert tagged {k} fired at midnight, the on-call engineer opened the dashboard for",
    ),
    # Warehouse barcode / wood stamps
    (
        ["oak", "pine", "birch", "cedar", "maple", "ash", "elm", "willow"],
        ["grain", "salt", "timber", "wool", "honey", "oil", "linen", "tea"],
        "The warehouse clerk stamped each crate with a wood emblem to mark its contents.",
        "The {k} emblem was used exclusively on crates packed with {v}.",
        "When a sealed crate bearing the {k} emblem arrived at the dock, the clerk logged it under",
    ),
    # Stage / theater lighting cues
    (
        ["brass", "iron", "copper", "steel", "bronze", "nickel", "pewter", "chrome"],
        ["chorus", "curtain", "spotlight", "orchestra", "balcony", "encore", "trapdoor", "backdrop"],
        "The stage manager's prompt book linked four metal cues to backstage actions.",
        "Calling the {k} cue over the headset always triggered the {v}.",
        "As soon as the director whispered the {k} cue into the headset, the technician activated the",
    ),
]


def gen_rule_induction(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 1515 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        k_pool, v_pool, opening, rule_tpl, close_tpl = _INDUCTION_DOMAINS[i % len(_INDUCTION_DOMAINS)]
        keys = rng.sample(k_pool, 4)
        vals = rng.sample(v_pool, 4)
        pairs = list(zip(keys, vals))
        rng.shuffle(pairs)

        # In short form, express the 4 rules as natural flowing prose rather than 4 identical sentences;
        # in long form, weave varied rule notes across the document.
        if target_tokens <= 0:
            dom_idx = i % len(_INDUCTION_DOMAINS)
            if dom_idx == 0:
                rule_para = (
                    f"According to the guide, a {pairs[0][0]} flag warns of {pairs[0][1]}, "
                    f"a {pairs[1][0]} flag indicates {pairs[1][1]}, "
                    f"a {pairs[2][0]} flag signals {pairs[2][1]}, "
                    f"and a {pairs[3][0]} flag means {pairs[3][1]}."
                )
            elif dom_idx == 1:
                rule_para = (
                    f"Under the current directory, code {pairs[0][0]} routes to {pairs[0][1]}, "
                    f"code {pairs[1][0]} notifies {pairs[1][1]}, "
                    f"code {pairs[2][0]} alerts {pairs[2][1]}, "
                    f"and code {pairs[3][0]} connects to {pairs[3][1]}."
                )
            elif dom_idx == 2:
                rule_para = (
                    f"Specifically, {pairs[0][0]} maps to the {pairs[0][1]} service, "
                    f"{pairs[1][0]} belongs to {pairs[1][1]}, "
                    f"{pairs[2][0]} tracks {pairs[2][1]}, "
                    f"and {pairs[3][0]} corresponds to {pairs[3][1]}."
                )
            elif dom_idx == 3:
                rule_para = (
                    f"In the ledger, {pairs[0][0]} marks crates of {pairs[0][1]}, "
                    f"{pairs[1][0]} denotes {pairs[1][1]}, "
                    f"{pairs[2][0]} identifies {pairs[2][1]}, "
                    f"and {pairs[3][0]} is reserved for {pairs[3][1]}."
                )
            else:
                rule_para = (
                    f"Backstage, calling {pairs[0][0]} cues the {pairs[0][1]}, "
                    f"{pairs[1][0]} triggers the {pairs[1][1]}, "
                    f"{pairs[2][0]} activates the {pairs[2][1]}, "
                    f"and {pairs[3][0]} brings in the {pairs[3][1]}."
                )
            clues = [rule_para]
        else:
            clues = [rule_tpl.format(k=k, v=v) for k, v in pairs]

        tgt_idx = i % 4
        q_k, q_v = pairs[tgt_idx]
        dists = [v for idx, (_, v) in enumerate(pairs) if idx != tgt_idx]
        closing = close_tpl.format(k=q_k)

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[*keys, *vals],
        )
        items.append(
            TaskItem(
                task_name="rule_induction",
                family="icl",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {q_v}",
                distractors=[f" {d}" for d in dists],
                metadata={"n_mappings": 4},
            )
        )
    return items


# Realistic multi-record retrieval (zero-outlier natural-prose MK-NIAH across short -> 4M)
# 5 real-world registers: tech, science, civic, business, journalism
_RETRIEVAL_DOMAINS = [
    (
        "tech",
        ["Helios", "Boreal", "Kestrel", "Cobalt", "Vanguard", "Meridian", "Stratos", "Polaris"],
        ["Frankfurt", "Dublin", "Tokyo", "Oregon", "Singapore", "Montreal", "Zurich", "Virginia"],
        "The infrastructure changelog summarized regional deployments for four internal services.",
        "According to the release note, the {k} service was deployed to the primary cluster in {v}.",
        "When the latency audit team checked where the {k} service was hosted, the manifest listed",
    ),
    (
        "science",
        ["Alder", "Bramwell", "Corwin", "Dunmore", "Elmsworth", "Falkirk", "Glenwood", "Linden"],
        ["basalt", "granite", "limestone", "sandstone", "shale", "quartz", "marble", "slate"],
        "The geological survey cataloged core samples collected from four field sites.",
        "Field logs from the {k} ridge confirmed that the dominant bedrock layer consisted of {v}.",
        "Reviewing the final stratigraphic chart, the primary bedrock recorded at the {k} ridge was",
    ),
    (
        "civic",
        ["Northgate", "Bellview", "Stonecrest", "Highwatch", "Saltcliff", "Redwood", "Millbrook", "Fairview"],
        ["timber", "steel", "concrete", "masonry", "brick", "granite", "iron", "limestone"],
        "The municipal transit authority published structural summaries for four regional bridges.",
        "Inspection records for the {k} bridge noted that its main arch was constructed of {v}.",
        "Checking the repair specification sheet, the main arch of the {k} bridge is built from",
    ),
    (
        "business",
        ["Aurelia", "Caldera", "Dovetail", "Evergreen", "Halcyon", "Keystone", "Northstar", "Solstice"],
        ["Boston", "Austin", "Chicago", "Seattle", "Denver", "Atlanta", "Toronto", "London"],
        "The annual logistics report listed regional distribution hubs for four partner firms.",
        "Under the current agreement, {k} operates its primary fulfillment hub out of {v}.",
        "Before routing the Q4 freight invoice, the coordinator verified that {k} ships primarily from",
    ),
    (
        "general",
        ["Maya", "Elena", "Tomas", "Clara", "Owen", "Nadia", "Jonas", "Priya", "Lukas", "Hana"],
        ["violin", "cello", "flute", "oboe", "clarinet", "trumpet", "harp", "piano"],
        "The conservatory program introduced four soloists scheduled for the autumn concert.",
        "In the biography notes, {k} was listed as the principal soloist performing on the {v}.",
        "When the stage crew prepared the chairs before the encore, they set out a stand for {k}, who played the",
    ),
]


def gen_realistic_retrieval(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    Zero-outlier natural-prose multi-key retrieval (SMOL-MK-NIAH):
    4 realistic facts buried at randomized depths inside domain-matched real prose
    across short -> 4M. Serves as the clean 1-hop retrieval control against multi-fact
    reasoning tasks (split_elimination, multihop_bridge, set_membership).
    """
    rng = random.Random(seed + 1919 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        dom, k_pool, v_pool, opening, fact_tpl, close_tpl = _RETRIEVAL_DOMAINS[i % len(_RETRIEVAL_DOMAINS)]
        keys = rng.sample(k_pool, 4)
        vals = rng.sample(v_pool, 4)
        pairs = list(zip(keys, vals))
        rng.shuffle(pairs)

        clues = [fact_tpl.format(k=k, v=v) for k, v in pairs]
        tgt_idx = i % 4
        q_k, q_v = pairs[tgt_idx]
        dists = [v for idx, (_, v) in enumerate(pairs) if idx != tgt_idx]
        closing = close_tpl.format(k=q_k)

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[*keys, *vals],
            domain=dom,
        )
        items.append(
            TaskItem(
                task_name="realistic_retrieval",
                family="retrieval",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {q_v}",
                distractors=[f" {d}" for d in dists],
                metadata={"n_records": 4, "domain": dom},
            )
        )
    return items
