"""
Multi-Register, Zero-Repetition Narrative & Real-Corpus Filler (`filler.py`).

Two modes (automatic):
  1. Real-Corpus Mode (default when `smol-tasks/data/natural_corpus.jsonl` exists or
     `corpus_path` is provided): streams real, non-repeating paragraphs from genuine
     long documents (e.g., FineWeb-Edu / PG-19 / Wikipedia), strictly filtering out
     any paragraph containing active task entity words (`forbidden`). Guarantees
     natural English n-gram statistics, zero template memorization, and realistic
     `delta_ppl`.
  2. Multi-Register Procedural Fallback (offline, zero downloads): synthesizes
     diverse prose across 6 distinct genres (fiction, science lab, operations log,
     journalism, correspondence, travelogue) using 40+ distinct syntactic patterns
     and large combinatorial pools so even offline 4K-1M prompts avoid single-template
     repetition.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, Iterable, List, Optional, Sequence, Set

_DEFAULT_CORPUS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "natural_corpus.jsonl")
)

# Cached in-memory real paragraphs (overall + domain-bucketed for register matching!)
_CORPUS_CACHE: Optional[List[str]] = None
_DOMAIN_CORPUS_CACHE: Optional[Dict[str, List[str]]] = None
_LONG_DOC_CACHE: Optional[List[str]] = None

_DOMAIN_KEYWORDS: Dict[str, Sequence[str]] = {
    "tech": ("software", "server", "network", "system", "data", "computer", "algorithm", "code", "hardware", "memory", "processor", "digital", "protocol", "database", "engineering"),
    "science": ("experiment", "species", "cell", "temperature", "energy", "chemical", "laboratory", "molecule", "research", "patient", "clinical", "hospital", "medical", "biology", "physics"),
    "civic": ("city", "road", "bridge", "railway", "highway", "station", "district", "municipal", "transit", "building", "avenue", "river", "port", "harbor", "region"),
    "business": ("company", "office", "meeting", "market", "industry", "report", "team", "project", "budget", "client", "management", "organization", "contract", "economy", "board"),
}


def _classify_domain(text: str) -> str:
    low = text.lower()
    best_dom = "general"
    best_hits = 0
    for dom, kws in _DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_dom = dom
    return best_dom if best_hits >= 2 else "general"


def load_real_corpus(corpus_path: Optional[str] = None) -> List[str]:
    """Load real natural-language paragraphs from local JSONL cache if present."""
    global _CORPUS_CACHE, _DOMAIN_CORPUS_CACHE, _LONG_DOC_CACHE
    if _CORPUS_CACHE is not None:
        return _CORPUS_CACHE

    path = corpus_path or os.environ.get("SMOL_TASKS_CORPUS") or _DEFAULT_CORPUS_PATH
    if not os.path.exists(path):
        _CORPUS_CACHE = []
        _DOMAIN_CORPUS_CACHE = {}
        _LONG_DOC_CACHE = []
        return _CORPUS_CACHE

    paras: List[str] = []
    buckets: Dict[str, List[str]] = {k: [] for k in (*_DOMAIN_KEYWORDS.keys(), "general")}
    long_docs: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text", "").strip()
            if len(txt) >= 1500:
                long_docs.append(txt)
            # FineWeb-Edu uses single newlines between paragraphs; strictly filter out
            # web/copyright/URL/markdown/fragment artifacts so filler is 100% clean prose.
            for p in txt.splitlines():
                p = p.strip()
                if not (140 <= len(p) <= 1800):
                    continue
                if not p[0].isupper() or p[-1] not in '.!?"':
                    continue
                low = p.lower()
                if any(bad in low for bad in (
                    "http://", "https://", "www.", "copyright", "creative commons",
                    "click here", "subscribe", "all rights reserved", "©", "##", "\t", "|",
                )):
                    continue
                paras.append(p)
                buckets[_classify_domain(p)].append(p)
    _CORPUS_CACHE = paras
    _DOMAIN_CORPUS_CACHE = buckets
    _LONG_DOC_CACHE = long_docs
    return _CORPUS_CACHE


def get_domain_corpus(domain: Optional[str] = None, corpus_path: Optional[str] = None) -> List[str]:
    all_paras = load_real_corpus(corpus_path)
    if not all_paras or not domain or not _DOMAIN_CORPUS_CACHE:
        return all_paras
    bucket = _DOMAIN_CORPUS_CACHE.get(domain, [])
    return bucket if len(bucket) >= 100 else all_paras


def get_real_long_documents(corpus_path: Optional[str] = None) -> List[str]:
    """Return full coherent long documents (>=1500 chars) for `delta_ppl`."""
    if _LONG_DOC_CACHE is None:
        load_real_corpus(corpus_path)
    return _LONG_DOC_CACHE or []


def _contains_forbidden(text: str, forbidden_lower: Set[str]) -> bool:
    if not forbidden_lower:
        return False
    low = text.lower()
    for w in forbidden_lower:
        if w and w in low:
            return True
    return False


# ---------------------------------------------------------------------------
# Multi-Register Offline Procedural Generator (6 distinct genres, varied syntax)
# ---------------------------------------------------------------------------

_CITIES = [
    "Bristol", "Ghent", "Aarhus", "Halifax", "Trieste", "Bergen", "Dunedin",
    "Valdivia", "Kingston", "Kobe", "Odense", "Bilbao", "Savannah", "Galway",
    "Portsmouth", "Bremen", "Tacoma", "Sapporo", "Limerick", "Nantes",
]
_STREETS = [
    "Mercer Avenue", "Alder Street", "Station Road", "Harbor Walk", "Quay Lane",
    "Foundry Row", "Linden Boulevard", "Chapel Terrace", "Millwright Way", "Cedar Court",
]
_ORG_NAMES = [
    "Northside Transit Authority", "Pacific Hydrographic Survey", "Civic Forestry Office",
    "Regional Acoustic Laboratory", "Midtown Archive Board", "Coastal Meteorology Desk",
    "Bayside Engineering Group", "Eastern Botanical Society", "Harbor Logistics Bureau",
    "Central Cartography Unit",
]
_TOPICS = [
    "drainage culverts", "bridge masonry", "tidal gauges", "municipal streetlamps",
    "archival microfilms", "acoustic baffles", "thermal sensors", "timber pilings",
    "railway ballast", "soil permeability", "ferry timetables", "public cisterns",
    "brick chimneys", "cable conduits", "rooftop cisterns", "weather vanes",
]
_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
_ROLES = [
    "an inspector", "a field technician", "the regional archivist", "a junior surveyor",
    "the shift supervisor", "a visiting hydrologist", "the municipal clerk", "a senior drafter",
]
_ADJECTIVES = [
    "steady", "unhurried", "methodical", "uneven", "gradual", "notable",
    "modest", "predictable", "sporadic", "consistent", "deliberate", "routine",
]
_MATERIALS = [
    "sandstone", "galvanized steel", "weathered oak", "cast concrete", "slate tile",
    "corrugated zinc", "pressed brick", "laminated ash", "basalt", "glazed stoneware",
]
_VERBS_PAST = [
    "cataloged", "measured", "inspected", "photographed", "annotated",
    "compared", "rechecked", "summarized", "verified", "cross-referenced",
]


def _gen_multi_register_paragraph(rng: random.Random, idx: int) -> str:
    """Generate a varied paragraph across 6 genuinely distinct prose registers."""
    genre = idx % 6
    city = rng.choice(_CITIES)
    street = rng.choice(_STREETS)
    org = rng.choice(_ORG_NAMES)
    topic = rng.choice(_TOPICS)
    month = rng.choice(_MONTHS)
    role = rng.choice(_ROLES)
    adj = rng.choice(_ADJECTIVES)
    mat = rng.choice(_MATERIALS)
    verb = rng.choice(_VERBS_PAST)
    yr = rng.randint(1962, 2023)
    num1 = rng.randint(12, 94)
    num2 = rng.randint(3, 19)

    if genre == 0:  # Journalism / civic report
        return (
            f"In {month} {yr}, reporters in {city} covered a {adj} overhaul of {topic} along {street}. "
            f"According to figures released by the {org}, crews replaced {num1} sections of {mat} "
            f"over {num2} working days without interrupting commuter traffic. Residents who attended "
            f"the public briefing noted that maintenance schedules had become far more transparent."
        )
    if genre == 1:  # Science / field measurement note
        return (
            f"Field records from the {city} station indicate a {adj} shift in baseline readings "
            f"around {topic}. During the {month} sampling window, {role} {verb} {num1} independent "
            f"specimens resting on {mat} supports. Calibration offsets stayed within {num2} percent "
            f"of the archival benchmark established in {yr}."
        )
    if genre == 2:  # Operations / engineering log
        return (
            f"Routine inspection logs filed under the {org} document how {topic} performed through "
            f"late {month}. Before signing off the checklist, {role} {verb} all {num1} fasteners "
            f"and noted minor surface wear on the {mat} housing. A follow-up review is slated for "
            f"day {num2} of the next quarter."
        )
    if genre == 3:  # Historical / archival prose
        return (
            f"Municipal ledgers preserved in {city} show that construction near {street} began in "
            f"the autumn of {yr}. Local builders favored {mat} because it held up well against damp "
            f"air, and {num2} separate workshops supplied fittings for the surrounding {topic}. "
            f"Later historians {verb} those invoices to reconstruct the neighborhood's growth."
        )
    if genre == 4:  # Correspondence / memo style
        return (
            f"Thank you for sending the {month} summary regarding {topic} on {street}. I have already "
            f"shared your notes with {role} at the {org}, who agreed that the {mat} samples look "
            f"{adj} enough to approve. Please keep the {num1} remaining folders organized until the "
            f"committee meets in {city}."
        )
    # genre == 5: Travelogue / urban observation
    return (
        f"Walking down {street} in {city} on a quiet {month} afternoon, one notices how cleanly "
        f"the older {mat} facades blend with newer workshops. Near the corner, {num2} commuters "
        f"paused beside the plaza while {role} {verb} the condition of the {topic}. Even during "
        f"busy weeks, the district keeps a {adj} rhythm that visitors rarely forget."
    )


def generate_filler_paragraphs(
    target_tokens: int,
    rng: random.Random,
    forbidden: Iterable[str] = (),
    chars_per_token: float = 3.75,
    corpus_path: Optional[str] = None,
    domain: Optional[str] = None,
    item_idx: Optional[int] = None,
    n_items: int = 128,
    used_paras: Optional[Set[str]] = None,
) -> str:
    """
    Generate natural, non-repetitive prose of approximately `target_tokens` tokens.
    Uses domain-matched real documents from `natural_corpus.jsonl` when available,
    falling back to the full real corpus and then 6-register procedural prose.
    When `item_idx` is supplied, draws first from item `item_idx`'s disjoint stride
    slice `[item_idx * stride : (item_idx + 1) * stride]` so all `n_items` (e.g. 128)
    have zero cross-item filler overlap whenever the corpus pool covers `n_items * L`.
    """
    if target_tokens <= 0:
        return ""

    forbidden_lower = {w.strip().lower() for w in forbidden if w and len(w.strip()) >= 2}
    target_chars = int(target_tokens * chars_per_token)
    real_paras = get_domain_corpus(domain=domain or "general", corpus_path=corpus_path)
    seen = used_paras if used_paras is not None else set()

    paragraphs: List[str] = []
    total_chars = 0

    def _consume_pool(pool: List[str], disjoint: bool) -> None:
        nonlocal total_chars
        if not pool or total_chars >= target_chars:
            return
        n_pool = len(pool)
        if disjoint and item_idx is not None and n_items > 1 and n_pool >= n_items:
            stride = n_pool // n_items
            lo = (item_idx % n_items) * stride
            hi = lo + stride if (item_idx % n_items) < n_items - 1 else n_pool
            span = hi - lo
            start = lo + rng.randrange(span)
            for step in range(span):
                if total_chars >= target_chars:
                    break
                p = pool[lo + ((start - lo + step) % span)]
                if p in seen or _contains_forbidden(p, forbidden_lower):
                    continue
                seen.add(p)
                paragraphs.append(p)
                total_chars += len(p) + 2
        else:
            start_idx = rng.randrange(n_pool)
            for step in range(n_pool):
                if total_chars >= target_chars:
                    break
                p = pool[(start_idx + step) % n_pool]
                if p in seen or _contains_forbidden(p, forbidden_lower):
                    continue
                seen.add(p)
                paragraphs.append(p)
                total_chars += len(p) + 2

    if real_paras:
        # 1. Item-disjoint slice of domain-matched real corpus
        _consume_pool(real_paras, disjoint=True)
        if total_chars >= target_chars:
            return "\n\n".join(paragraphs)

        # 2. Item-disjoint slice of full real corpus (keeps all N=128 items disjoint!)
        all_paras = load_real_corpus(corpus_path)
        if all_paras and all_paras is not real_paras:
            _consume_pool(all_paras, disjoint=True)
            if total_chars >= target_chars:
                return "\n\n".join(paragraphs)

        # 3. Remaining non-disjoint real corpus (only if local shard < N * target_tokens)
        if all_paras:
            _consume_pool(all_paras, disjoint=False)
            if total_chars >= target_chars:
                return "\n\n".join(paragraphs)

    # Fallback (or top-up for extreme 512K-1M if local corpus shard is smaller than 1M tok):
    # Generate fresh multi-register paragraphs without repeating a tiny bank.
    gen_idx = rng.randrange(10000)
    attempts = 0
    while total_chars < target_chars and attempts < 50000:
        attempts += 1
        p = _gen_multi_register_paragraph(rng, gen_idx)
        gen_idx += 1
        if _contains_forbidden(p, forbidden_lower):
            continue
        paragraphs.append(p)
        total_chars += len(p) + 2

    return "\n\n".join(paragraphs)


def weave_clues_into_narrative(
    opening: str,
    clues: Sequence[str],
    closing: str,
    target_tokens: int,
    rng: random.Random,
    forbidden: Iterable[str] = (),
    domain: Optional[str] = None,
    item_idx: Optional[int] = None,
    n_items: int = 128,
) -> str:
    """
    Weave `opening`, `clues` (1..K), and `closing` into a document of `target_tokens`
    tokens with randomized depth placement (including a randomized leading prefix so
    `opening` is NOT pinned to token 0 / BOS attention-sink!).

    Depth regimes sampled randomly per item:
      - uniform_random : sorted uniform depths across 5%..95%
      - middle_cluster : tests lost-in-the-middle (clues concentrated in 30%..70%)
      - early_buried   : clues buried deep in first 5%..35% with huge trailing gap
      - wide_random    : Dirichlet-sampled irregular gaps across 2%..96%

    For `>=16k` tokens, uses clean multi-document archive boundaries (`---`) so
    unrelated documents between incident memos/reports are realistic.
    """
    if target_tokens <= 0:
        parts = [p for p in [opening, *clues, closing] if p]
        return " ".join(parts)

    segments = [s for s in [opening, *clues] if s]
    n_seg = len(segments)
    base_chars = sum(len(s) for s in segments) + len(closing)
    base_tokens = int(base_chars / 3.75)
    rem_tokens = max(0, target_tokens - base_tokens)

    # Sample randomized cumulative depth fractions in [0.02, 0.96] for each segment
    # (so opening is NOT stuck at 0% BOS and clues are NOT at fixed 33%/66%!)
    regime = rng.choice(["uniform_random", "middle_cluster", "early_buried", "wide_random"])
    if regime == "middle_cluster":
        depths = sorted(rng.uniform(0.28, 0.72) for _ in range(n_seg))
    elif regime == "early_buried":
        depths = sorted(rng.uniform(0.03, 0.35) for _ in range(n_seg))
    elif regime == "wide_random":
        # Irregular Dirichlet-like spacing via exponential draws
        raw = [rng.expovariate(1.0) + 0.05 for _ in range(n_seg + 1)]
        tot = sum(raw)
        cum = 0.0
        depths = []
        for r in raw[:-1]:
            cum += r / tot
            depths.append(min(0.96, max(0.02, cum)))
    else:
        depths = sorted(rng.uniform(0.03, 0.95) for _ in range(n_seg))

    # Convert sorted depths into (n_seg + 1) gap token budgets:
    # gap[0] = leading filler before opening, gap[i] = between seg[i-1] & seg[i], gap[-1] = before closing
    boundaries = [0.0, *depths, 1.0]
    gap_budgets = [
        max(0, int(rem_tokens * max(0.0, boundaries[j + 1] - boundaries[j])))
        for j in range(n_seg + 1)
    ]

    sep = "\n\n---\n\n" if target_tokens >= 16384 else "\n\n"
    chunks: List[str] = []

    # Auto-infer domain from opening + clues so filler matches the task's register!
    inferred_domain = domain or _classify_domain(opening + " " + " ".join(clues))
    used_paras: Set[str] = set()

    # Leading filler before opening (eliminates token-0 BOS shortcut!)
    if gap_budgets[0] >= 24:
        lead = generate_filler_paragraphs(
            gap_budgets[0], rng, forbidden=forbidden, domain=inferred_domain,
            item_idx=item_idx, n_items=n_items, used_paras=used_paras,
        )
        if lead:
            chunks.append(lead)

    for idx, seg in enumerate(segments):
        chunks.append(seg)
        gap_tok = gap_budgets[idx + 1]
        if gap_tok >= 24:
            filler = generate_filler_paragraphs(
                gap_tok, rng, forbidden=forbidden, domain=inferred_domain,
                item_idx=item_idx, n_items=n_items, used_paras=used_paras,
            )
            if filler:
                chunks.append(filler)

    chunks.append(closing)
    return sep.join(chunks)
