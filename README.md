# SMOL-TASKS & SMOL-NoLiMa

**A Reasoning-Heavy, Zero-Format-Learning, Non-Templated, Length-Stratified (`short → 4M`) Benchmark Suite for Small Base Language Models (`25M–600M+`).**

Designed to replace noisy 4-way multiple-choice suites (`PIQA`, `HellaSwag`, `ARC-E`, `Winogrande`) and synthetic passkey retrieval (`NIAH`/`RULER`) with a single, clean, zero-format-learning evaluation standard.

---

## Seven Design Standards (All Validated)

1. **Realistic / Zero-Outlier ("nothing sticks out"):** Pure natural-prose continuation across 12+ writing voices (fiction, journalism, Slack/email, diaries, postmortems, podcasts). Quantitative surprisal audit on `SmolLM2-135M @ 1K`: SMOL-TASKS clue NLL (`3.024` nats) sits within **`+0.138` nats** of FineWeb-Edu filler (`2.887` nats) — **`11.6×` smaller** than a synthetic NIAH passkey spike (`4.492` nats, `+1.606` nats).
2. **Diverse:** `0.983–1.000` cross-item 4-gram diversity across all 15 non-templated authored tasks ([corpus/v1_authored/manifest.json](corpus/v1_authored/manifest.json)), domain-matched real filler (`99.2%` 4-gram diversity at `4K`), and redundant pairs pruned (`alias_coref` dropped after `r = 0.9999` with `realistic_retrieval`).
3. **Varying in Difficulty:** Smooth difficulty ladder across tasks (`29.6% → 95.9%` on `Qwen3-0.6B-Base`), clean length decay (`short → 1K → 4K → ... → 4M`), and structured `online` / `easy` / `challenge` / `extreme` tiers.
4. **Scales with Better Models & Better Data:** Strict monotonic improvement across both parameter scale and pretraining data quality (`Pythia-160M` [The Pile] < `SmolLM2-135M` [FineWeb-Edu] < `SmolLM2-360M` [FineWeb-Edu] < `Qwen3-0.6B-Base`).
5. **Reasoning-Primarily:** Zero MC/box/LaTeX/Q&A formatting, zero keyword-matching shortcuts (true 2–8 hop chains with zero owner leaks, semantic paraphrases in closing sentences), paired minimal-contrastive physical reasoning, explicit negation/retraction, and bidirectional reversal (`A→B` vs `B→A`).
6. **Zero Pattern:** No alternating even/odd labels, randomized clue depths (`uniform_random`, `middle_cluster`, `early_buried`, `wide_random` — no token-0 BOS shortcut), and SHA256-checksummed frozen JSONL corpus for bit-for-bit reproducibility.
7. **Plain-English Clarity:** No obscure slang, archaic phrasing, or niche jargon in reasoning verbs, connectives, or answer words — ensuring small (`25M–600M`) base models are tested on pure reasoning rather than rare-vocabulary memorization.

---

## Tier & Subgroup Architecture

| Tier / Subgroup (`--tier`) | Tasks | Lengths | Purpose |
| :--- | :--- | :--- | :--- |
| **`online`** | `split_elimination`, `set_membership`, `realistic_retrieval`, `number_pattern`, `physical_affordance` | `short` | Fast `<20s` live pretraining tracker (`corr(online, easy) = 0.9990`, `+35.2%` spread) |
| **`easy`** | `online` (5) + `container_state`, `conditional_modus`, `analogical_transfer` | `short` | Tight 8-task suite replacing PIQA / HellaSwag / ARC-E / Winogrande |
| **`challenge:multihop`** | `multihop_bridge` (2-hop), `multihop_3hop`, `multihop_4hop` | `short` | Messy out-of-order scrambled multi-hop graph traversal |
| **`challenge:reversal`** | `reversal_curse` | `short` | Bidirectional `A→B` vs `B→A` binding (Reversal Gap) |
| **`challenge:negation`** | `negation_retraction` | `short` | Explicit errata, retracted drafts, false-fact suppression |
| **`challenge:logic_state`** | `transitive_order`, `spatial_frame`, `rule_induction` | `short` | Transitivity, cardinal inversion, novel codebook induction |
| **`challenge:context`** | `split_elimination`, `realistic_retrieval`, `set_membership`, `multihop_bridge`, `delta_ppl` | `1k, 4k, 16k` | Randomized-depth medium/long context |
| **`extreme:length`** | `realistic_retrieval`, `split_elimination`, `set_membership`, `delta_ppl` | `64k, 256k, 1m, 2m, 4m` | Extreme long-context stress test (`3.75` chars/tok safety margin) |
| **`extreme:hops`** | `multihop_6hop`, `multihop_8hop` | `short, 1k, 4k` | Extreme 6–8 scrambled hop depth |
| **`extreme:length_hops`** | `multihop_4hop`, `multihop_6hop`, `multihop_8hop` | `64k, 256k, 1m, 4m` | Joint extreme length × scrambled multi-hop stress test |

---

## Results on Frozen Non-Templated Corpus (`corpus/v1_authored/short/`, 6 Pilot Tasks)

| Model | Era / Data | **6-Task Mean `prob_mass`** | `set_membership` | `split_elimination` | `reversal_curse` | `negation_retraction` | `realistic_retrieval` | `container_state` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pythia-160M` | 2020 The Pile | `28.7%` | `6.9%` | `19.8%` | `41.1%` | `28.8%` | `33.5%` | `42.2%` |
| **`SmolLM2-135M`** | **FineWeb-Edu** | **`36.3%`** *(+7.6%)* | `35.9%` | `25.2%` | `37.4%` | `35.6%` | `33.2%` | `50.3%` |
| **`SmolLM2-360M`** | **FineWeb-Edu** | **`46.8%`** *(+18.1%)* | `45.5%` | `41.9%` | `52.9%` | `54.5%` | `43.3%` | `42.8%` |
| **`Qwen3-0.6B-Base`** | **2025/26 Frontier** | **`59.8%`** *(+31.1%)* | `72.3%` | `52.7%` | `69.2%` | `57.9%` | `61.4%` | `45.2%` |

---

## Reproducibility & Quickstart

```bash
# 1. Evaluate directly against the frozen, SHA256-verified non-templated corpus
python3 -m smol_tasks.eval \
    --model HuggingFaceTB/SmolLM2-360M \
    --corpus-dir corpus/v1_authored \
    --tier online \
    --out results/smollm2_360m_online.json

# 2. Run Challenge or Extreme tiers (auto-drops extreme lengths on OOM/floor)
python3 -m smol_tasks.eval \
    --model Qwen/Qwen3-0.6B-Base \
    --tier challenge \
    --out results/qwen3_challenge.json

# 3. Fetch real FineWeb-Edu filler shard for 1K-4M evaluation (optional, ~8-22 MB)
python3 scripts/fetch_natural_corpus.py --target-mb 22

# 4. Run full mechanical, diversity, zero-keyword, and 1M-speed unit tests
python3 tests/test_generators.py
```
