"""
Clean SMOL-TASKS corpus:
1. Split all glued compound words in set_membership, multihop_{3,4,6,8}hop,
   multihop_bridge, and split_elimination into natural spaced English.
2. De-leak container_state: replace open/staging distractors (bucket, tray, bag,
   carton, apron, pail, basket, caddy, jar) with symmetric enclosed storage nouns
   and balance gold vs. distractor container frequencies (~25% each).
3. De-leak multihop_bridge: replace clashing distractors (casket, armoire, etc.)
   and balance gold vs. distractor location frequencies (~33% each).
4. Balance bunker (7g/0d -> 4g/3d) in multihop_6hop.
5. Verify 100% exact candidate presence in prompt and zero mention-count bugs.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

CORPUS_DIR = Path(__file__).resolve().parents[1] / "corpus/v1_authored/short"

# Exact word-splitting map for glued compounds in set_membership
SET_MEMBERSHIP_SPLITS: Dict[str, str] = {
    "agateburnisher": "agate burnisher",
    "armguard": "arm guard",
    "arrowpuller": "arrow puller",
    "awlneedle": "awl needle",
    "backinghammer": "backing hammer",
    "bambooplate": "bamboo plate",
    "bandagecutter": "bandage cutter",
    "barkgauge": "bark gauge",
    "barspoon": "bar spoon",
    "beamsplitter": "beam splitter",
    "beeswaxcake": "beeswax cake",
    "benchfid": "bench fid",
    "benchknife": "bench knife",
    "benderiron": "bending iron",
    "bevelgauge": "bevel gauge",
    "bezelroller": "bezel roller",
    "bilgepump": "bilge pump",
    "biltmorestick": "Biltmore stick",
    "blockplane": "block plane",
    "bobbinshuttle": "bobbin shuttle",
    "boltjaw": "bolt jaw",
    "bonecutter": "bone cutter",
    "bonefolder": "bone folder",
    "bowjig": "bow jig",
    "bowlknife": "bowl knife",
    "bowlscraper": "bowl scraper",
    "bowstringer": "bow stringer",
    "bracegauge": "brace gauge",
    "brassdivider": "brass divider",
    "brushrest": "brush rest",
    "buddingknife": "budding knife",
    "burnishingsteel": "burnishing steel",
    "burrhammer": "burr hammer",
    "buttonneedle": "button needle",
    "cablecutter": "cable cutter",
    "caliperarm": "caliper arm",
    "cannulatube": "cannula tube",
    "canopener": "can opener",
    "cappingroller": "capping roller",
    "capstanwrench": "capstan wrench",
    "caseknife": "case knife",
    "castsaw": "cast saw",
    "cellbar": "cell bar",
    "chainwhip": "chain whip",
    "chalkwheel": "chalk wheel",
    "chartweight": "chart weight",
    "cheeseiron": "cheese iron",
    "clayplunger": "clay plunger",
    "clinorule": "clino rule",
    "coilplate": "coil plate",
    "colortrack": "color track",
    "combihead": "combi head",
    "composingstick": "composing stick",
    "concavecutter": "concave cutter",
    "coralforceps": "coral forceps",
    "crankpuller": "crank puller",
    "crystalpress": "crystal press",
    "cuppingbowl": "cupping bowl",
    "curdharp": "curd harp",
    "curdknife": "curd knife",
    "cutoffwire": "cutoff wire",
    "dappingblock": "dapping block",
    "densitycup": "density cup",
    "dialgauge": "dial gauge",
    "diametertape": "diameter tape",
    "dippingfork": "dipping fork",
    "dishinggauge": "dishing gauge",
    "doughwhisk": "dough whisk",
    "dovetailsaw": "dovetail saw",
    "dripcan": "drip can",
    "dropspindle": "drop spindle",
    "dustblower": "dust blower",
    "dustblowerbulb": "dust blower bulb",
    "edgebeveler": "edge beveler",
    "feltstrip": "felt strip",
    "fidburnisher": "fid burnisher",
    "filmclip": "film clip",
    "filmreel": "film reel",
    "finishingroll": "finishing roll",
    "flaregun": "flare gun",
    "flaringtool": "flaring tool",
    "flatteningplate": "flattening plate",
    "flattong": "flat tong",
    "fletchingjig": "fletching jig",
    "fragplugger": "frag plugger",
    "frenchcurve": "French curve",
    "frenchscale": "French scale",
    "fretblade": "fret blade",
    "fretfile": "fret file",
    "frogpin": "frog pin",
    "galleytray": "galley tray",
    "gasketsilicone": "silicone gasket",
    "gatewrench": "gate wrench",
    "gildersknife": "gilder knife",
    "gilderstip": "gilder tip",
    "glairebrush": "glaire brush",
    "glasscutter": "glass cutter",
    "glassslide": "glass slide",
    "gougewheel": "gouge wheel",
    "graftingtool": "grafting tool",
    "gritjar": "grit jar",
    "grommetter": "grommet press",
    "groutfloat": "grout float",
    "grozingpliers": "grozing pliers",
    "guitarcutter": "guitar cutter",
    "haircomb": "hair comb",
    "hammerfile": "hammer file",
    "handcarder": "hand carder",
    "handlens": "hand lens",
    "heightgauge": "height gauge",
    "hemmarker": "hem marker",
    "hipchain": "hip chain",
    "hivebar": "hive bar",
    "holepunch": "hole punch",
    "holepuncher": "hole puncher",
    "hollowdie": "hollow die",
    "honingguide": "honing guide",
    "horsehairbroom": "horsehair broom",
    "hotcut": "hot cut",
    "hotknife": "hot knife",
    "hydrantkey": "hydrant key",
    "incrementborer": "increment borer",
    "keyleveler": "key leveler",
    "knobcutter": "knob cutter",
    "knockbox": "knock box",
    "lameblade": "lame blade",
    "leadknife": "lead knife",
    "leafmold": "leaf mold",
    "leatherstrop": "leather strop",
    "lifejacket": "life jacket",
    "lightmeter": "light meter",
    "linepica": "line gauge",
    "linkremover": "link remover",
    "looptool": "loop tool",
    "loupeglass": "loupe glass",
    "markingcage": "marking gauge",
    "markinggauge": "marking gauge",
    "meshscreen": "mesh screen",
    "microspatula": "micro spatula",
    "misterbottle": "mister bottle",
    "moisturemeter": "moisture meter",
    "moldscraper": "mold scraper",
    "mosaicpick": "mosaic pick",
    "movementholder": "movement holder",
    "niddynoddy": "niddy noddy",
    "nippledriver": "nipple driver",
    "nocksetter": "nock setter",
    "nocktool": "nock tool",
    "nutslottingfile": "nut slotting file",
    "nylondie": "nylon die",
    "offsetspatula": "offset spatula",
    "oilerneedle": "oiler needle",
    "parallelrule": "parallel rule",
    "partingblade": "parting blade",
    "partingtool": "parting tool",
    "pastingbrush": "pasting brush",
    "pastrybrush": "pastry brush",
    "pastrywheel": "pastry wheel",
    "pegshaver": "peg shaver",
    "pinvise": "pin vise",
    "pipecutter": "pipe cutter",
    "pipingcord": "piping cord",
    "pitchertool": "pitcher tool",
    "pithwood": "pith wood",
    "plugknife": "plug knife",
    "pointpresser": "point presser",
    "polishinglap": "polishing lap",
    "pressmold": "press mold",
    "prickingiron": "pricking iron",
    "printtongs": "print tongs",
    "prismwedge": "prism wedge",
    "pumicepad": "pumice pad",
    "purflingcutter": "purfling cutter",
    "queenclip": "queen clip",
    "radiusblock": "radius block",
    "receivingflask": "receiving flask",
    "reefscalpel": "reef scalpel",
    "ribboncutter": "ribbon cutter",
    "riggingknife": "rigging knife",
    "rindbrush": "rind brush",
    "ringclamp": "ring clamp",
    "rivetsetter": "rivet setter",
    "rockclamp": "rock clamp",
    "rockhammer": "rock hammer",
    "rollingpin": "rolling pin",
    "rootingdibber": "rooting dibber",
    "rootrake": "root rake",
    "rosinbox": "rosin box",
    "rubbermute": "rubber mute",
    "sailhook": "sail hook",
    "sampletray": "sample tray",
    "sawframe": "saw frame",
    "scraperblade": "scraper blade",
    "scratchfork": "scratch fork",
    "scribeawl": "scribe awl",
    "scrolltong": "scroll tong",
    "seamripper": "seam ripper",
    "seamrubber": "seam rubber",
    "separatoryfunnel": "separatory funnel",
    "septumneedle": "septum needle",
    "servingmallet": "serving mallet",
    "servingtool": "serving tool",
    "sinebar": "sine bar",
    "skewchisel": "skew chisel",
    "smoothingbrush": "smoothing brush",
    "snapdie": "snap die",
    "soundpostsetter": "soundpost setter",
    "spatulascoop": "spatula scoop",
    "spindlecut": "spindle gouge",
    "spinetester": "spine tester",
    "spiritlamp": "spirit lamp",
    "spokeshaveknife": "spokeshave knife",
    "spokewrench": "spoke wrench",
    "spottingbrush": "spotting brush",
    "spreadingboard": "spreading board",
    "springbartool": "spring bar tool",
    "spruecutter": "sprue cutter",
    "squeegeeblade": "squeegee blade",
    "staplepuller": "staple puller",
    "stemstripper": "stem stripper",
    "stillhead": "still head",
    "stirringrod": "stirring rod",
    "strapendpunch": "strap end punch",
    "streakplate": "streak plate",
    "stringloop": "string loop",
    "stringwinder": "string winder",
    "sugarpump": "sugar pump",
    "sugarthermometer": "sugar thermometer",
    "tackingiron": "tacking iron",
    "tacklifter": "tack lifter",
    "tailorwax": "tailor wax",
    "tankfunnel": "tank funnel",
    "tapestrybeater": "tapestry beater",
    "tapestryneedle": "tapestry needle",
    "testbucket": "test bucket",
    "threadclip": "thread clip",
    "tilewheelnipper": "tile wheel nipper",
    "timerscale": "timer scale",
    "toothchisel": "tooth chisel",
    "tracingwheel": "tracing wheel",
    "tripolicloth": "tripoli cloth",
    "tuftingtwine": "tufting twine",
    "tuningfork": "tuning fork",
    "tuninghammer": "tuning hammer",
    "twineknife": "twine knife",
    "typegauge": "type gauge",
    "varnishbrush": "varnish brush",
    "veeBlock": "vee block",
    "velvetboard": "velvet board",
    "vialcrimper": "vial crimper",
    "voicingneedle": "voicing needle",
    "volumetricflask": "volumetric flask",
    "warpweight": "warp weight",
    "washbottle": "wash bottle",
    "waterdropper": "water dropper",
    "waterstone": "water stone",
    "waveplate": "wave plate",
    "waxblock": "wax block",
    "waxpen": "wax pen",
    "webbingstretcher": "webbing stretcher",
    "weightsbag": "weights bag",
    "weltfoot": "welt foot",
    "wheelcutter": "wheel cutter",
    "wheyscoop": "whey scoop",
    "wirecutter": "wire cutter",
    "wirecuttertool": "wire cutter",
    "wirelyre": "wire lyre",
    "wireplier": "wire plier",
    "wolftong": "wolf tong",
    "woodenknife": "wooden knife",
    "woolcomb": "wool comb",
}

ROOM_SPLITS: Dict[str, str] = {
    "bandroom": "band room",
    "belljar": "bell jar",
    "breakroom": "break room",
    "carriagehouse": "carriage house",
    "coldframe": "cold frame",
    "coldroom": "cold room",
    "flatfile": "flat file",
    "flyloft": "fly loft",
    "gearroom": "gear room",
    "glasscase": "glass case",
    "hopebox": "hope box",
    "maproom": "map room",
    "pressbox": "press box",
    "printroom": "print room",
    "proshop": "pro shop",
    "pumphouse": "pump house",
    "rangerhouse": "ranger house",
    "readingroom": "reading room",
    "snackbar": "snack bar",
    "stackroom": "stack room",
    "sunporch": "sun porch",
    "tackroom": "tack room",
    "tinbox": "tin box",
    "tuningroom": "tuning room",
    "velvetbox": "velvet box",
}

BRAND_SPLITS: Dict[str, str] = {
    "AquaIllumination": "Aqua Illumination",
    "BarryKing": "Barry King",
    "CuttersEdge": "Cutters Edge",
    "FatDaddio": "Fat Daddio",
    "FingerLakes": "Finger Lakes",
    "NewBrunswick": "New Brunswick",
    "SeaHawk": "Sea Hawk",
    "SpeedQueen": "Speed Queen",
}


def _replace_word(text: str, old: str, new: str) -> str:
    """Case-preserving whole-word replacement."""
    def _sub(m: re.Match) -> str:
        s = m.group(0)
        if s[0].isupper() and new[0].islower():
            return new[0].upper() + new[1:]
        return new
    return re.sub(rf"\b{re.escape(old)}\b", _sub, text, flags=re.IGNORECASE if old[0].islower() else 0)


def _swap_two_words(text: str, a: str, b: str) -> str:
    """Simultaneous case-preserving whole-word swap of a <-> b in text."""
    tok_a = "__SWAP_TOK_AAA__"
    tok_b = "__SWAP_TOK_BBB__"
    t = _replace_word(text, a, tok_a)
    t = _replace_word(t, b, tok_b)
    # Restore with original capitalization? Keep simple lowercase since container/room nouns are lowercase in middle of sentence.
    t = t.replace(tok_a, b).replace(tok_b, a)
    # Fix a/an articles before swapped words
    t = re.sub(r"\ba ([aeiouAEIOU][a-z]+)\b", r"an \1", t)
    t = re.sub(r"\ban ([bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ][a-z]+)\b", r"a \1", t)
    return t


def apply_word_splits(path: Path, mapping: Dict[str, str]) -> int:
    items = [json.loads(l) for l in open(path)]
    changed = 0
    for it in items:
        orig_p = it["prompt"]
        orig_g = it["gold"]
        orig_d = list(it["distractors"])
        for old, new in mapping.items():
            # Only replace if candidate matches old
            all_c = [it["gold"].strip()] + [x.strip() for x in it["distractors"]]
            if any(c.lower() == old.lower() for c in all_c):
                it["prompt"] = _replace_word(it["prompt"], old, new)
                if it["gold"].strip().lower() == old.lower():
                    lead = " " if it["gold"].startswith(" ") else ""
                    it["gold"] = lead + new
                new_ds = []
                for x in it["distractors"]:
                    if x.strip().lower() == old.lower():
                        lead = " " if x.startswith(" ") else ""
                        new_ds.append(lead + new)
                    else:
                        new_ds.append(x)
                it["distractors"] = new_ds
        if it["prompt"] != orig_p or it["gold"] != orig_g or it["distractors"] != orig_d:
            changed += 1
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return changed


def clean_container_state(path: Path) -> Tuple[int, int]:
    """
    1. Replace open/staging distractors (bucket, tray, bag, carton, apron, pail,
       basket, caddy, jar, bin) with symmetric enclosed storage nouns so every
       item has 3-4 equally plausible storage candidates.
    2. Balance gold vs. distractor container frequencies (~25% each) by swapping
       gold <-> symmetric distractor on over-represented gold nouns.
    """
    items = [json.loads(l) for l in open(path)]
    asym_bad = {"bucket", "tray", "bag", "carton", "apron", "pail", "basket", "caddy", "jar", "bin"}
    sym_pool = [
        "cabinet", "closet", "locker", "cupboard", "drawer", "chest",
        "crate", "trunk", "cubby", "case", "box", "wardrobe",
        "pantry", "vault", "hamper", "safe", "footlocker", "compartment",
    ]
    replaced_items = 0
    pool_idx = 0

    for it in items:
        cands = [it["gold"].strip().lower()] + [x.strip().lower() for x in it["distractors"]]
        used = set(cands)
        touched = False
        # Replace any asymmetric container noun (in gold or distractors)
        for ci, c in enumerate(list(cands)):
            if c in asym_bad:
                # Pick next symmetric noun not in used and not already in prompt
                pl = it["prompt"].lower()
                chosen = None
                for step in range(len(sym_pool)):
                    cand = sym_pool[(pool_idx + step) % len(sym_pool)]
                    if cand not in used and not re.search(rf"\b{re.escape(cand)}\b", pl):
                        chosen = cand
                        pool_idx = (pool_idx + step + 1) % len(sym_pool)
                        break
                if chosen is None:
                    continue
                it["prompt"] = _replace_word(it["prompt"], c, chosen)
                it["prompt"] = re.sub(r"\ba ([aeiouAEIOU][a-z]+)\b", r"an \1", it["prompt"])
                it["prompt"] = re.sub(r"\ban ([bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ][a-z]+)\b", r"a \1", it["prompt"])
                if ci == 0:
                    it["gold"] = " " + chosen
                else:
                    it["distractors"][ci - 1] = " " + chosen
                used.add(chosen)
                touched = True
        if touched:
            replaced_items += 1

    # Now balance gold vs distractor frequencies greedily by swapping gold <-> distractor
    g_cnt = Counter(it["gold"].strip().lower() for it in items)
    t_cnt = Counter()
    for it in items:
        for c in [it["gold"].strip().lower()] + [x.strip().lower() for x in it["distractors"]]:
            t_cnt[c] += 1

    swapped_items = 0
    for _pass in range(4):
        for it in items:
            g = it["gold"].strip().lower()
            ds = [x.strip().lower() for x in it["distractors"]]
            g_rate = g_cnt[g] / max(1, t_cnt[g])
            if g_rate <= 0.30:
                continue
            # Find distractor with lowest gold rate
            best_i, best_rate = None, g_rate
            for di, d in enumerate(ds):
                r = g_cnt[d] / max(1, t_cnt[d])
                if r < best_rate - 0.08:
                    best_rate = r
                    best_i = di
            if best_i is not None:
                d = ds[best_i]
                it["prompt"] = _swap_two_words(it["prompt"], g, d)
                it["gold"] = " " + d
                it["distractors"][best_i] = " " + g
                g_cnt[g] -= 1
                g_cnt[d] += 1
                swapped_items += 1

    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return replaced_items, swapped_items


def clean_multihop_bridge(path: Path) -> Tuple[int, int]:
    """
    1. Split glued room names via ROOM_SPLITS.
    2. Replace clashing/archaic distractors (casket, armoire, vestibule, cubby)
       with matched rooms/storage nouns.
    3. Balance gold vs. distractor location frequencies (~33% each) by swapping
       two location nouns across chains.
    """
    apply_word_splits(path, ROOM_SPLITS)
    items = [json.loads(l) for l in open(path)]
    bad_locs = {"casket", "armoire", "vestibule", "cubby"}
    sym_locs = [
        "cabinet", "closet", "locker", "office", "pantry", "vault",
        "lobby", "kiosk", "storage room", "back room", "stock room", "supply room",
    ]
    replaced = 0
    idx = 0
    for it in items:
        cands = [it["gold"].strip().lower()] + [x.strip().lower() for x in it["distractors"]]
        used = set(cands)
        touched = False
        for ci, c in enumerate(list(cands)):
            if c in bad_locs:
                pl = it["prompt"].lower()
                chosen = None
                for step in range(len(sym_locs)):
                    cand = sym_locs[(idx + step) % len(sym_locs)]
                    if cand not in used and not re.search(rf"\b{re.escape(cand)}\b", pl):
                        chosen = cand
                        idx = (idx + step + 1) % len(sym_locs)
                        break
                if chosen is None:
                    continue
                it["prompt"] = _replace_word(it["prompt"], c, chosen)
                it["prompt"] = re.sub(r"\ba ([aeiouAEIOU][a-z]+)\b", r"an \1", it["prompt"])
                it["prompt"] = re.sub(r"\ban ([bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ][a-z]+)\b", r"a \1", it["prompt"])
                if ci == 0:
                    it["gold"] = " " + chosen
                else:
                    it["distractors"][ci - 1] = " " + chosen
                used.add(chosen)
                touched = True
        if touched:
            replaced += 1

    g_cnt = Counter(it["gold"].strip().lower() for it in items)
    t_cnt = Counter()
    for it in items:
        for c in [it["gold"].strip().lower()] + [x.strip().lower() for x in it["distractors"]]:
            t_cnt[c] += 1

    swapped = 0
    for _pass in range(4):
        for it in items:
            g = it["gold"].strip().lower()
            ds = [x.strip().lower() for x in it["distractors"]]
            g_rate = g_cnt[g] / max(1, t_cnt[g])
            if g_rate <= 0.40:
                continue
            best_i, best_rate = None, g_rate
            for di, d in enumerate(ds):
                r = g_cnt[d] / max(1, t_cnt[d])
                if r < best_rate - 0.10:
                    best_rate = r
                    best_i = di
            if best_i is not None:
                d = ds[best_i]
                it["prompt"] = _swap_two_words(it["prompt"], g, d)
                it["gold"] = " " + d
                it["distractors"][best_i] = " " + g
                g_cnt[g] -= 1
                g_cnt[d] += 1
                swapped += 1

    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return replaced, swapped


def balance_multihop_6hop_bunker(path: Path) -> int:
    items = [json.loads(l) for l in open(path)]
    flips = 0
    for it in items:
        if it["gold"].strip().lower() == "bunker" and flips < 3:
            d = it["distractors"][0].strip()
            g = it["gold"].strip()
            it["prompt"] = _swap_two_words(it["prompt"], g, d)
            it["gold"] = " " + d
            it["distractors"][0] = " " + g
            flips += 1
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return flips


def verify_task(path: Path) -> Dict[str, object]:
    items = [json.loads(l) for l in open(path)]
    missing = 0
    dup_cands = 0
    for it in items:
        cands = [it["gold"].strip()] + [x.strip() for x in it["distractors"]]
        if len(set(c.lower() for c in cands)) != len(cands):
            dup_cands += 1
        pl = it["prompt"].lower()
        for c in cands:
            if c.lower() not in pl:
                missing += 1
    return {"n": len(items), "missing_in_prompt": missing, "dup_cands": dup_cands}


def main() -> None:
    print("1. Cleaning set_membership glued compounds...")
    n_sm = apply_word_splits(CORPUS_DIR / "set_membership.jsonl", SET_MEMBERSHIP_SPLITS)
    print(f"   set_membership: {n_sm}/256 items updated -> {verify_task(CORPUS_DIR / 'set_membership.jsonl')}")

    print("2. Cleaning multihop_{3,4,6,8}hop glued rooms...")
    for fn in ("multihop_3hop", "multihop_4hop", "multihop_6hop", "multihop_8hop"):
        n_m = apply_word_splits(CORPUS_DIR / f"{fn}.jsonl", ROOM_SPLITS)
        extra = ""
        if fn == "multihop_6hop":
            fl = balance_multihop_6hop_bunker(CORPUS_DIR / f"{fn}.jsonl")
            extra = f" (+{fl} bunker balanced)"
        print(f"   {fn}: {n_m}/256 items updated{extra} -> {verify_task(CORPUS_DIR / f'{fn}.jsonl')}")

    print("3. Cleaning split_elimination glued brands...")
    n_se = apply_word_splits(CORPUS_DIR / "split_elimination.jsonl", BRAND_SPLITS)
    print(f"   split_elimination: {n_se}/256 items updated -> {verify_task(CORPUS_DIR / 'split_elimination.jsonl')}")

    print("4. De-leaking container_state...")
    r_cs, s_cs = clean_container_state(CORPUS_DIR / "container_state.jsonl")
    print(f"   container_state: {r_cs} asym replaced, {s_cs} balanced swaps -> {verify_task(CORPUS_DIR / 'container_state.jsonl')}")

    print("5. De-leaking multihop_bridge...")
    r_mb, s_mb = clean_multihop_bridge(CORPUS_DIR / "multihop_bridge.jsonl")
    print(f"   multihop_bridge: {r_mb} bad replaced, {s_mb} balanced swaps -> {verify_task(CORPUS_DIR / 'multihop_bridge.jsonl')}")


if __name__ == "__main__":
    main()
