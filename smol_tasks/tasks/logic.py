"""
Family A: Deductive Logic & Elimination Tasks (Multi-Register Pure Continuation).

Diversified across 8+ real-world genres (software ops, hospital/clinic, transit,
sports, home/everyday, science lab, journalism, logistics) with varied syntactic
constructions so models cannot overfit a single narrative register or phrasing.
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

# Multi-register scenarios for split_elimination:
# (plural, singular, pool, opening_templates, fail_reasons, closing_templates)
_ELIM_SCENARIOS = [
    # 1. Everyday / building
    (
        "doors", "door",
        ["red", "green", "yellow", "blue", "white", "black", "brown", "gray"],
        [
            "At the start of the evening, {name} had {k} {plural} to choose from: the {opt_list} {plural}.",
            "Facing the far wall, {name} noted {k} possible exits: the {opt_list} {plural}.",
        ],
        [
            "checked the {opt} door first, but it was bolted shut from the inside.",
            "pushed against the {opt} door and found the hinges rusted completely solid.",
            "tried the {opt} door, only to discover the handle had snapped off.",
            "tested the {opt} door, yet a heavy beam blocked it from budging.",
        ],
        [
            "Knowing that only one door was still usable, {name} walked straight to the",
            "With every other exit ruled out, {name} headed directly toward the",
        ],
    ),
    # 2. Software / cloud operations
    (
        "servers", "server",
        ["alpha", "beta", "gamma", "delta", "omega", "sigma"],
        [
            "During the outage drill, {name} monitored {k} backup {plural}: {opt_list}.",
            "On the status dashboard, {name} listed {k} candidate {plural} to take traffic: {opt_list}.",
        ],
        [
            "pinged server {opt} first, but its network interface timed out immediately.",
            "inspected server {opt} and saw that its disk array had mounted read-only.",
            "checked server {opt}, only to find its memory allocator crashing on startup.",
            "audited server {opt} and confirmed that its power supply had tripped offline.",
        ],
        [
            "Because only one healthy node remained online, {name} routed traffic to server",
            "With all other machines offline, {name} promoted server",
        ],
    ),
    # 3. Transit / commuting
    (
        "routes", "route",
        ["north", "south", "east", "west", "upper", "lower"],
        [
            "Before the storm hit, {name} mapped out {k} highway {plural} out of town: the {opt_list} {plural}.",
            "Checking the dispatch board, {name} saw {k} possible delivery {plural}: the {opt_list} {plural}.",
        ],
        [
            "checked the {opt} route and learned that a rockslide had closed both lanes.",
            "called about the {opt} route, where floodwater had submerged the bridge.",
            "reviewed the {opt} route, only to see overturned freight blocking the exit.",
            "scouted the {opt} route and turned back because black ice coated the ramp.",
        ],
        [
            "Knowing that only one road remained open, {name} steered onto the",
            "With the other highways impassable, {name} dispatched the van along the",
        ],
    ),
    # 4. Lab / instrumentation
    (
        "sensors", "sensor",
        ["optical", "thermal", "acoustic", "magnetic", "pressure", "chemical"],
        [
            "At the start of the lab run, {name} prepared {k} calibrated {plural}: the {opt_list} {plural}.",
            "In the test chamber, {name} wired up {k} distinct {plural}: the {opt_list} {plural}.",
        ],
        [
            "tested the {opt} sensor first, but its readout drifted wildly out of bounds.",
            "checked the {opt} sensor and found a hairline crack across its housing.",
            "inspected the {opt} sensor, only to discover its cable connector was shorted.",
            "ran diagnostics on the {opt} sensor, which failed to respond to any pulse.",
        ],
        [
            "Since only one instrument passed calibration, {name} logged the final reading from the",
            "Relying on the sole functioning probe, {name} collected data from the",
        ],
    ),
    # 5. Office / conference logistics
    (
        "rooms", "room",
        ["maple", "cedar", "birch", "oak", "pine", "willow"],
        [
            "To host the client briefing, {name} shortlisted {k} conference {plural}: the {opt_list} {plural}.",
            "Before the morning meeting, {name} checked {k} available {plural}: the {opt_list} {plural}.",
        ],
        [
            "walked past the {opt} room and saw electricians rewiring the ceiling lights.",
            "checked the {opt} room, only to find another team already presenting inside.",
            "looked into the {opt} room and realized the projector had been removed for repair.",
            "tried booking the {opt} room, but the air conditioning unit was leaking water.",
        ],
        [
            "With only one space free and ready, {name} invited everyone into the",
            "Knowing that just one venue remained available, {name} moved the briefing to the",
        ],
    ),
    # 6. Everyday / equipment
    (
        "keys", "key",
        ["brass", "iron", "copper", "silver", "steel", "bronze"],
        [
            "Spread across the workbench, {name} had {k} {plural} to test: the {opt_list} {plural}.",
            "Pulling out the keyring, {name} counted {k} candidate {plural}: the {opt_list} {plural}.",
        ],
        [
            "slid the {opt} key into the cylinder, but the teeth refused to turn.",
            "tried the {opt} key next, only to notice the shaft was bent sideways.",
            "tested the {opt} key in the padlock, where it jammed halfway in.",
            "examined the {opt} key and saw that its tip had sheared clean off.",
        ],
        [
            "Realizing that only one key could open the cabinet, {name} reached for the",
            "With every other key ruled out, {name} unlocked the latch using the",
        ],
    ),
]


def gen_split_elimination(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 101 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        name = rng.choice(_NAMES)
        plural, singular, pool, open_tpls, reasons, close_tpls = _ELIM_SCENARIOS[i % len(_ELIM_SCENARIOS)]
        k = 3 if i % 2 == 0 else 4
        opts = rng.sample(pool, k)
        gold_opt = rng.choice(opts)
        distractors = [o for o in opts if o != gold_opt]

        opt_list = ", ".join(opts[:-1]) + f", and {opts[-1]}"
        opening = rng.choice(open_tpls).format(name=name, k=k, plural=plural, opt_list=opt_list)

        elim_order = list(distractors)
        rng.shuffle(elim_order)
        chosen_reasons = rng.sample(reasons, len(elim_order))
        # Always strictly chronological markers so "First," never follows "Later on,"!
        ordered_markers = ["First,", "Next,", "Later on,", "Finally,"]
        clues = [
            f"{ordered_markers[idx]} {name} {reason.format(opt=opt)}"
            for idx, (opt, reason) in enumerate(zip(elim_order, chosen_reasons))
        ]
        closing = rng.choice(close_tpls).format(name=name)

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[*opts, name],
        )
        items.append(
            TaskItem(
                task_name="split_elimination",
                family="logic",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {gold_opt}",
                distractors=[f" {d}" for d in distractors],
                metadata={"k": k, "scenario": plural},
            )
        )
    return items


_TRANSITIVE_DOMAINS = [
    # Sports / racing
    (
        "boats", "boat", "the_only",
        ["Heron", "Osprey", "Albatross", "Petrel", "Cormorant", "Kestrel", "Tern", "Gannet"],
        ["finished ahead of", "crossed the finish line before"],
        "fastest", "slowest",
        "During the annual regatta, race officials logged the relative finish order of the vessels.",
        [
            "Looking at the final standings, the {extreme} boat of the group was the",
            "Based on the official timing sheet, the {extreme} boat overall was the",
        ],
    ),
    # Architecture / urban
    (
        "towers", "tower", False,
        ["Northgate", "Bellview", "Ironspire", "Highwatch", "Stonecrest", "Windmill", "Saltcliff", "Redwood"],
        ["stands taller than", "rises higher than"],
        "tallest", "shortest",
        "An urban surveyor compared the elevations of several landmarks across the skyline.",
        [
            "According to the elevation report, the {extreme} tower of the group was",
            "From the completed survey, the {extreme} tower in the district was",
        ],
    ),
    # Workplace / arrival times
    (
        "runners", "runner", False,
        ["Maya", "Tomas", "Clara", "Owen", "Nadia", "Jonas", "Priya", "Lukas", "Devon", "Sonia"],
        ["arrived earlier than", "checked in before"],
        "earliest", "latest",
        "The front desk recorded when each conference speaker checked into the lobby.",
        [
            "Comparing the check-in timestamps, the speaker who arrived {extreme} was",
            "Looking over the registration log, the person who arrived {extreme} was",
        ],
    ),
    # Logistics / shipping weights
    (
        "crates", "crate", True,
        ["cedar", "maple", "walnut", "birch", "spruce", "chestnut", "alder", "willow"],
        ["weighed more than", "tipped the scale heavier than"],
        "heaviest", "lightest",
        "At the freight depot, the clerk compared the weights of three outbound shipments.",
        [
            "Based on the balance readings, the {extreme} crate of the group was the",
            "According to the cargo manifest, the {extreme} crate on the dock was the",
        ],
    ),
    # Computing / benchmark latency
    (
        "models", "model", False,
        ["Atlas", "Boreal", "Cobalt", "Dune", "Echo", "Flint", "Granite", "Helios"],
        ["scored higher than", "outperformed"],
        "highest-scoring", "lowest-scoring",
        "The evaluation team compared three candidate systems on the same internal test suite.",
        [
            "Summarizing the benchmark leaderboard, the {extreme} system of the three was",
            "From the pairwise comparisons, the {extreme} system overall was",
        ],
    ),
    # Science / mountain peaks
    (
        "peaks", "peak", False,
        ["Kestrel", "Bramwell", "Alder", "Corwin", "Linden", "Marlow", "Dunmore", "Falkirk"],
        ["is older than", "was founded earlier than"],
        "oldest", "newest",
        "A regional historian compared the founding dates of three neighboring towns.",
        [
            "According to the charter archives, the {extreme} town of the three is",
            "Putting the parish records in order, the {extreme} settlement was",
        ],
    ),
]


def gen_transitive_order(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 202 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        plural, singular, use_the, pool, rels, hi_word, lo_word, opening, close_tpls = _TRANSITIVE_DOMAINS[
            i % len(_TRANSITIVE_DOMAINS)
        ]
        chain = rng.sample(pool, 3)

        def _fmt(entity: str) -> str:
            if use_the == "the_only":
                return f"the {entity}"
            return f"the {entity} {singular}" if use_the else entity

        rel1, rel2 = rng.choice(rels), rng.choice(rels)
        pairs = [
            f"One entry noted that {_fmt(chain[0])} {rel1} {_fmt(chain[1])}.",
            f"Another entry confirmed that {_fmt(chain[1])} {rel2} {_fmt(chain[2])}.",
        ]
        rng.shuffle(pairs)

        ask_high = (i % 2 == 0)
        extreme = hi_word if ask_high else lo_word
        gold_ent = chain[0] if ask_high else chain[-1]
        distractors = [e for e in chain if e != gold_ent]

        closing = rng.choice(close_tpls).format(extreme=extreme)
        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=pairs,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=chain,
        )
        items.append(
            TaskItem(
                task_name="transitive_order",
                family="logic",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=f" {gold_ent}",
                distractors=[f" {d}" for d in distractors],
                metadata={"direction": "max" if ask_high else "min", "domain": plural},
            )
        )
    return items


# 12 diverse multi-register Modus Ponens / Modus Tollens scenarios (everyday, tech, medicine, transit, science, kitchen)
_CONDITIONAL_SCENARIOS = [
    (
        "In the botanical greenhouse, whenever the south vent stays open overnight, the ferns turn yellow by morning.",
        "When {name} walked in at dawn, the south vent had been left wide open all night, so the ferns had turned",
        " yellow", [" green", " white", " brown"],
        "When {name} walked in at dawn, the ferns were still completely bright green, so {name} knew the south vent had been",
        " closed", [" open", " broken", " widened"],
    ),
    (
        "In the data center, whenever the cooling loop fails, the rack alarms flash red within seconds.",
        "When the cooling loop failed during the afternoon surge, every rack alarm immediately began to flash",
        " red", [" green", " blue", " white"],
        "When {name} checked the server aisle and saw zero flashing alarms anywhere, it proved the cooling loop was still",
        " working", [" broken", " offline", " empty"],
    ),
    (
        "Along the mountain pass, whenever the upper gate is locked, freight trucks detour onto the valley road.",
        "Because the upper gate was locked before sunrise, every freight truck detoured onto the",
        " valley", [" mountain", " coastal", " northern"],
        "When {name} watched freight trucks rolling straight across the mountain pass instead of detouring, it meant the upper gate was",
        " open", [" locked", " closed", " blocked"],
    ),
    (
        "In the bakery kitchen, whenever the deck oven runs too hot, the sourdough crusts come out burnt.",
        "Today the deck oven ran far too hot during the early bake, so the sourdough crusts came out",
        " burnt", [" raw", " pale", " soggy"],
        "Today every loaf came out golden with not a single charred edge, showing the deck oven had not been",
        " hot", [" cold", " empty", " clean"],
    ),
    (
        "At the hilltop observatory, whenever the roof dome is sealed, the main telescope stays parked indoors.",
        "Because the roof dome was sealed during the windstorm, the main telescope stayed",
        " parked", [" aimed", " lifted", " spinning"],
        "When {name} saw the main telescope raised and tracking stars through the night sky, it was clear the roof dome was",
        " open", [" sealed", " locked", " covered"],
    ),
    (
        "In the chemistry lab, whenever the reagent solution turns acidic, the litmus strip changes to pink.",
        "After the reagent solution turned strongly acidic, the dipped litmus strip immediately turned",
        " pink", [" blue", " black", " silver"],
        "When the litmus strip stayed completely blue instead of turning pink, {name} concluded the solution was not",
        " acidic", [" liquid", " clear", " warm"],
    ),
    (
        "At the commuter rail yard, whenever a track switch loses power, outbound trains remain halted at the platform.",
        "Because the east track switch lost power at noon, all outbound trains remained",
        " halted", [" speeding", " boarding", " climbing"],
        "When {name} watched outbound trains gliding smoothly past the east junction on schedule, it showed the switch still had",
        " power", [" rust", " snow", " traffic"],
    ),
    (
        "In the recording studio, whenever the isolation booth door stays ajar, street noise leaks into the microphone.",
        "Because the isolation booth door had been left ajar during the take, faint street noise leaked into the",
        " microphone", [" hallway", " ceiling", " carpet"],
        "When the audio engineer played back a spotless recording with zero street noise, {name} knew the booth door had been",
        " shut", [" ajar", " open", " removed"],
    ),
    (
        "At the coastal ferry terminal, whenever the harbor foghorn is active, passenger boats stay tied to the pier.",
        "That evening the harbor foghorn was active before dusk, so all passenger boats stayed",
        " tied", [" sailing", " adrift", " departed"],
        "That evening {name} watched passenger boats crossing the bay normally, which proved the foghorn was",
        " off", [" on", " loud", " broken"],
    ),
    (
        "In the hospital clinic, whenever the backup generator kicks in, the hallway lights flicker briefly.",
        "When the backup generator kicked in during the test, every hallway light began to",
        " flicker", [" shatter", " darken", " buzz"],
        "Because the hallway lights stayed completely steady all afternoon without a single flicker, the backup generator had remained",
        " off", [" active", " loud", " hot"],
    ),
    (
        "In the textile studio, whenever the dye bath cools down, the linen bolts come out pale gray.",
        "After the dye bath cooled down overnight, the linen bolts lifted from the tub turned",
        " gray", [" crimson", " gold", " blue"],
        "When the linen bolts came out bright and saturated rather than pale gray, {name} knew the dye bath had stayed",
        " warm", [" cool", " cold", " empty"],
    ),
    (
        "On the automated assembly line, whenever the optical scanner detects a dent, the arm diverts the can into the reject bin.",
        "As soon as the optical scanner detected a dent on the side, the arm diverted the can into the",
        " reject", [" shipping", " cooling", " painting"],
        "When {name} saw the can continue straight down the packing belt without being diverted, it meant the scanner found no",
        " dent", [" label", " weight", " metal"],
    ),
]


def gen_conditional_modus(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 303 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    openings = [
        "{name} reviewed the standard operating notes for the site.",
        "Before starting the shift, {name} checked the facility handbook.",
        "During the inspection, {name} recalled an important rule about the equipment.",
        "{name} kept a detailed log of how the system behaved under different conditions.",
        "Walking through the checklist, {name} remembered how the system responded.",
        "From earlier training sessions, {name} knew the exact operating behavior.",
    ]

    for i in range(n_items):
        name = _NAMES[(i * 7 + rng.randrange(3)) % len(_NAMES)]
        sc = _CONDITIONAL_SCENARIOS[(i // 2) % len(_CONDITIONAL_SCENARIOS)]
        rule, mp_close, mp_gold, mp_dist, mt_close, mt_gold, mt_dist = sc
        is_mt = (i % 2 == 1)

        if is_mt:
            closing = mt_close.format(name=name)
            gold, dists = mt_gold, mt_dist
        else:
            closing = mp_close.format(name=name)
            gold, dists = mp_gold, mp_dist

        opening = openings[(i // (2 * len(_CONDITIONAL_SCENARIOS))) % len(openings)].format(name=name)
        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=[rule],
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[name, gold.strip(), *(d.strip() for d in dists)],
        )
        items.append(
            TaskItem(
                task_name="conditional_modus",
                family="logic",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=gold,
                distractors=list(dists),
                metadata={"mode": "modus_tollens" if is_mt else "modus_ponens"},
            )
        )
    return items


_LANDMARKS = [
    "bakery", "library", "station", "hospital", "museum", "theater",
    "pharmacy", "stadium", "courthouse", "bookstore", "post office", "aquarium",
    "gallery", "clinic", "market", "observatory",
]
_AXES = [
    ("east", "west", ["north", "south"]),
    ("west", "east", ["north", "south"]),
    ("north", "south", ["east", "west"]),
    ("south", "north", ["east", "west"]),
]


def gen_spatial_frame(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    rng = random.Random(seed + 404 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    openings = [
        "While sketching a city transit map, {name} checked how three landmarks lined up.",
        "Planning a walking tour downtown, {name} noted the positions of three buildings along the avenue.",
        "Reviewing the zoning blueprint, {name} verified how three civic sites sat relative to one another.",
    ]

    for i in range(n_items):
        a, b, c = rng.sample(_LANDMARKS, 3)
        fwd, rev, orth = rng.choice(_AXES)
        name = rng.choice(_NAMES)

        opening = rng.choice(openings).format(name=name)
        style = i % 3
        if style == 0:
            clues = [
                f"Starting from the {a}, you head straight {fwd} for two blocks to reach the {b}.",
                f"Continuing {fwd} along the same avenue past the {b} brings you directly to the {c}.",
            ]
        elif style == 1:
            clues = [
                f"The {b} lies just {fwd} of the {a} along the main street.",
                f"A short walk further {fwd} from the {b} sits the {c}.",
            ]
        else:
            clues = [
                f"From the {a}, the {b} is located directly to the {fwd}.",
                f"Standing outside the {b}, you can see the {c} further {fwd} down the avenue.",
            ]
        rng.shuffle(clues)

        if i % 2 == 0:
            closing = f"On the walk back from the {c} toward the {a}, you head"
            gold = f" {rev}"
            dists = [f" {fwd}", f" {orth[0]}", f" {orth[1]}"]
            mode = "reverse"
        else:
            closing = f"Heading directly from the {a} toward the {c} means walking"
            gold = f" {fwd}"
            dists = [f" {rev}", f" {orth[0]}", f" {orth[1]}"]
            mode = "forward"

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=clues,
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[a, b, c, name, fwd, rev, *orth],
        )
        items.append(
            TaskItem(
                task_name="spatial_frame",
                family="logic",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=gold,
                distractors=dists,
                metadata={"mode": mode},
            )
        )
    return items
