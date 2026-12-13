# SMOL-TASKS Authoring, Rewrite & Audit Prompts

This document records the exact, versioned rubrics and prompts used in Stage 2 (Rubric-Guided Prose Authoring & Leak-Removal Rewriting) of the SMOL-TASKS construction pipeline:

```
Stage 1: Deterministic Parametric Scaffold (smol_tasks/tasks/*.py, fixed seed)
   -> Stage 2: Rubric-Guided Natural-Prose Authoring / Rewriting (this file)
   -> Stage 3: Automated 9-Point Audit Gate (pipeline/audit.py)
```

---

## Global Invariants (Enforced on Every Item)

1. **Zero Format Learning:** Pure natural-prose continuation. No multiple-choice letters (`A/B/C/D`), no `Question:/Answer:` headers, no LaTeX boxes, no numbered lists.
2. **Exact Continuation Formatting:** `gold` and every entry in `distractors` start with a single leading space (`" word"`). `prompt` has no trailing whitespace.
3. **Plain-English Clarity:** Use everyday, natural English for all reasoning verbs, connectives, and target answers. Avoid archaic phrasing, niche slang, or grammatical mismatches (`a`/`an`, singular/plural) after the closing clause.
4. **High Lexical Diversity:** Cross-item 4-gram diversity `> 0.985` across every authored prose task. Distinct setting, voice, and sentence structure per item — no repeated template skeletons.
5. **100% In-Prompt Candidate Symmetry:** For every in-context task, `gold` and 100% of `distractors` appear in `prompt`.
6. **Zero Mention-Count or Positional Shortcuts:** Candidate mention counts and relative character positions must be balanced (`cnt_acc == 0%` on non-hop tasks, `pos_g ≈ pos_d`).
7. **Zero Premise-Ablated (Closing-Sentence-Only) Leaks:** Reading *only* the final sentence (with all prior premises removed) must yield near-chance probability for `gold` across every multi-sentence task. Strip all semantic, cultural, surname, gender, physical-affordance, and idiom hints from the closing sentence.

---

## Task-Family Rubrics

### 1. Disjunctive Elimination (`split_elimination`)
- **Structure:** Introduce `k ∈ {3, 4}` same-category, frequency-matched candidates in randomized order. Give each distractor a **hard factual or operational disqualification** (blocked, recalled, out of stock, failed inspection, closed, offline — never soft social or taste preferences).
- **Equal Mention-Count Rule (`2×`):** Every candidate (`gold` and every distractor) MUST appear in `prompt` **exactly twice** — once in the opening list and once in a body status sentence. Give `gold` a neutral or passing operational status sentence placed in a randomized position (first, middle, or last).
- **Closing Sentence:** Strictly neutral across all `k` candidates (no object/location/material cues such as `"fresh sheets"`, `"outside"`, or `"briefcase"`).

### 2. Set Difference / Membership (`set_membership`)
- **Structure:** Introduce an initial set of 4 same-category items or people in randomized order. Explicitly remove, ship, return, or depart each of the 3 distractors.
- **Equal Mention-Count Rule (`2×`):** Every candidate (`gold` and all 3 distractors) MUST appear in `prompt` **exactly twice** — give `gold` a neutral staying-put or inspection action in a uniformly randomized position among the body sentences.
- **Closing Sentence:** Strictly neutral across all 4 candidates with identical grammatical compatibility.

### 3. Conditional Logic (`conditional_modus`)
- **Structure:** Half Modus Ponens, half Modus Tollens. Rules must be **arbitrary, site-specific operational protocols** (codes, hubs, wings, bins, routing states) so common sense or idioms cannot solve the item without reading the rule.
- **Symmetry:** Mention all 4 candidate states (`gold` + 3 distractors) exactly once each in the rule body, uniformly rotating `gold`'s slot (`0..3`), and zero times in the closing sentence.

### 4. Spatial Reference Frames (`spatial_frame`)
- **Structure:** 2D cardinal/landmark navigation paths, hubs, and survey chains (`north`, `south`, `east`, `west`).
- **Symmetry & Exactness:** Mention all 4 cardinal directions exactly once each in the prompt (zero times in the closing sentence) and verify every 2D coordinate/turn calculation programmatically via an independent coordinate simulator.

### 5. Container / Object State Tracking (`container_state`)
- **Structure:** Multi-step physical transfers across 3–4 same-category, frequency-matched containers/locations (`1×` mention each, balanced positions).
- **Zero Closing Leak:** Strip all container-specific verbs/nouns (`"riding"`, `"on the drive back"`, `"locked"`, `"chilling"`) from the closing sentence so all candidates are equally plausible continuations.

### 6. Indirect Realistic Retrieval (`realistic_retrieval` — SMOL-NoLiMa)
- **Structure:** Multi-entity narrative where the closing query refers to the target entity **indirectly** (zero literal keyword match between query and clue).
- **Zero Cultural/Prior Leak:** Neutralize all person names, surnames, and settings so no cultural, geographic, or occupational prior links a name or venue to `gold` over distractors.

### 7. Explicit Negation & Retraction (`negation_retraction`)
- **Structure:** Initial false claims/rumors followed by explicit factual retraction and correction. All 4 candidates (`gold` + all 3 distractors) must appear in the prompt (`d_in = 100%`).
- **Separate Closing Query:** Place the closing query in its own standalone, neutral final sentence (never fused onto the retraction clause with `, so ...`).

### 8. Bidirectional Reversal (`reversal_curse`)
- **Structure:** Store `A -> B` in natural prose and query `B -> A` (or vice versa) across 3–4 same-gender, culture-neutral entities (`100%` in-prompt).
- **Zero Cultural/Gender/Celebrity Leak:** Avoid real celebrity names, gender mismatches, or culturally linked dishes/places/surnames that narrow candidates without reading the premises.

### 9. In-Context Rule Induction (`rule_induction`)
- **Structure:** Demonstrate an arbitrary workplace/facility code mapping through 2–3 natural examples, then present a new code in the closing sentence.
- **Zero Context Leak:** Remove any action/department/tool hint in the closing sentence (e.g., `"sweeping"` → `cleaning`, `"magnifying glass"` → `gears`) that leaks the mapped output without applying the induced rule.

### 10. Scrambled Multi-Hop Relay (`multihop_bridge`, `multihop_3hop/4hop/6hop/8hop`)
- **Structure:** Disjoint handoff chains (`3` chains for 2-hop `bridge`, `2` chains for `3/4/6/8-hop`) with sentences presented in scrambled order.
- **Symmetry & Verification:** All candidates must be true chain terminals appearing in the prompt (`100%` in-prompt; 3-way `33%` chance for 2-hop, 2-way `50%` chance for 3–8 hop). Both chains must carry comparable objects into comparable terminal locations (no verb/noun mismatch between the query and gold's chain). Programmatically trace every chain end-to-end to verify exact hop count `H` and unique reachability.
