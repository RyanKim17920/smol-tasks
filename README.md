# SMOL-TASKS: A New Reasoning Benchmark for Small Language Models

**A 4,352-item, 17-task, zero-format natural-prose continuation benchmark for base language models (70M–7B), with deterministic archive weaving into post-cutoff 2026 prose.**

- **Paper PDF:** [paper/main.pdf](paper/main.pdf)
- **Frozen Dataset (HuggingFace):** [`ryankim17920/smol-tasks`](https://huggingface.co/datasets/ryankim17920/smol-tasks)
- **Controlled WSD Reference Checkpoints (65M & 150M):** [`ryankim17920/modern2026-ref-baselines`](https://huggingface.co/ryankim17920/modern2026-ref-baselines)

---

## Why SMOL-TASKS?

Standard small-model benchmarks rely on multiple-choice templates, world-knowledge trivia, or synthetic passkey needles that leak answers through formatting, mention-count asymmetries, or token-level surprisal spikes. SMOL-TASKS replaces them with:

1. **Zero-format natural-prose continuation:** Every item reads like an ordinary English passage stopping mid-sentence before a target word or short phrase, scored by exact normalized continuation probability mass (`p_gold`), discrete choice accuracy, greedy exact match, and gold bits per byte (BPB).
2. **Simulator-verified 9-point quality gate:** All 15 multi-sentence reasoning tasks pass exact ground-truth verification, 100% candidate presence, mention-count parity, position balance, `> 0.985` 4-gram diversity, and premise-ablated audits right at chance (**`-0.7%`** on `Qwen3-0.6B`, **`-0.3%`** on held-out `SmolLM2-360M`, versus `+13.3%` on BoolQ and `+16.8%` on PIQA even after byte-length normalization).
3. **Surprisal-matched 2026 archive weaving:** Multi-sentence clues weave into post-cutoff September-2026 Wikipedia, arXiv, and entropy-matched news prose (`42.6M` unique tokens across `36,196` documents), eliminating the `8.3×` multi-digit BPE passkey surprisal spike of synthetic needle suites.
4. **Low-variance pretraining resolution:** Continuous probability mass cuts single-task SE by `1.7×` relative to discrete choice accuracy and separates controlled Modern 2026 Dense vs. Classic Pre-LN WSD runs across all 4 horizons (`65M–150M`, `20–40 TPP`) and 3 independent 65M seeds (`Online-6`, `p = 0.036`), where OLMES cloze suites stay inside seed noise (`p >= 0.34`).

---

## Suite Structure (17 Tasks, Uniform `N = 256`, 4,352 Items)

| Partition / Tier | Tasks (`N = 256` each) | Purpose |
| :--- | :--- | :--- |
| **Base-12** (`12 tasks`, chance `27.1%`) | `split_elimination`, `conditional_modus`, `rule_induction`, `container_state`, `set_membership`, `negation_retraction`, `transitive_order`, `reversal_curse`, `multihop_bridge`, `realistic_retrieval`, `physical_affordance`, `number_pattern` | Base-active dynamic range (`28.5%` Pythia-70M → `61.0%` Qwen3-4B) |
| **CoT-5** (`5 tasks`, chance `45.0%`) | `spatial_frame`, `multihop_3hop`, `multihop_4hop`, `multihop_6hop`, `multihop_8hop` | Scratchpad-gated headroom (`71.9%–100.0%` solved by compact reasoning models with CoT) |
| **Online-6** (`6 tasks`, chance `26.3%`) | `split_elimination`, `realistic_retrieval`, `negation_retraction`, `container_state`, `reversal_curse`, `physical_affordance` | Fast live pretraining tracker (`r = 0.993` with All-17, `2.1×` trajectory SNR vs. OLMES PM) |
| **Online-5 Authored** (`5 tasks`) | `Online-6` minus `physical_affordance` | Purely in-context authored pretraining tracker (zero world-knowledge anchors) |
| **Extreme** (`1K–32K` audited; `≤ 4M` supported) | Multi-sentence tasks woven into post-cutoff September-2026 archive prose | Long-context retention & clue-depth profiling |

---

## Headline Scaling Results (19 Open-Weight Base Models, 70M–7B)

All scores are `%` except Gold BPB (aggregate All-17 PM SE `±0.42%`).

| Model | Family / Era | All-17 ↑ | Base-12 ↑ | CoT-5 | Online-6 ↑ | Choice ↑ | Greedy ↑ | BPB ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Chance Floor* | *Exact 1/k mean* | *32.3* | *27.1* | *45.0* | *26.3* | *32.3* | — | — |
| Pythia-70M | Dense / Pile | 33.6 | 28.5 | 45.8 | 31.7 | 33.8 | 6.1 | 1.566 |
| Pythia-160M | Dense / Pile | 34.4 | 30.1 | 44.5 | 33.7 | 34.9 | 7.5 | 1.397 |
| GPT-2-124M | Dense / WebText | 34.9 | 30.6 | 45.3 | 33.8 | 35.4 | 8.7 | 1.355 |
| OPT-125M | Dense / Pile+Web | 35.0 | 30.5 | 45.9 | 34.3 | 34.7 | 10.0 | 1.325 |
| Mamba-130M | SSM / Pile | 35.5 | 31.2 | 45.7 | 35.2 | 36.2 | 8.4 | 1.257 |
| SmolLM2-135M | Dense / FineWeb | 36.7 | 33.1 | 45.5 | 38.2 | 36.5 | 11.0 | 1.227 |
| Mamba-370M | SSM / Pile | 37.0 | 33.1 | 46.3 | 38.4 | 38.4 | 11.0 | 1.166 |
| SmolLM2-360M | Dense / FineWeb | 39.1 | 36.8 | 44.6 | 44.0 | 40.6 | 13.6 | 1.083 |
| LFM2-350M | Hybrid / 2025 | 39.2 | 36.7 | 45.3 | 41.7 | 39.7 | 11.7 | 1.266 |
| LFM2-1.2B | Hybrid / 2025 | 42.3 | 41.4 | 44.5 | 47.5 | 44.3 | 16.4 | 1.108 |
| OLMo-2-1B | Dense / Dolma | 42.9 | 41.8 | 45.5 | 50.8 | 45.1 | 16.2 | 0.981 |
| Qwen3-0.6B | Dense / 2025 | 43.7 | 42.7 | 46.0 | 49.4 | 47.2 | 16.8 | 0.995 |
| SmolLM2-1.7B | Dense / FineWeb | 44.9 | 44.6 | 45.7 | 53.8 | 48.9 | 19.8 | 0.904 |
| Qwen3-1.7B | Dense / 2025 | 50.4 | 51.8 | 46.9 | 59.0 | 55.3 | 22.9 | 0.849 |
| Gemma-3-4B | Dense / 2025 | 50.6 | 52.4 | 46.5 | 62.1 | 55.6 | 23.5 | 0.800 |
| SmolLM3-3B | Dense / 2025 | 51.3 | 53.4 | 46.3 | 62.0 | 56.3 | 23.6 | 0.818 |
| OLMo-3-7B | Dense / 2025 | 51.7 | 54.4 | 45.4 | 63.2 | 56.6 | 25.4 | 0.778 |
| Nanbeige4-3B | Dense / 2025 | 51.8 | 54.4 | 45.6 | 62.2 | 56.7 | 24.7 | 1.796 |
| **Qwen3-4B** | **Dense / 2025** | **56.8** | **61.0** | 46.8 | **67.9** | **62.8** | **29.6** | **0.715** |

---

## Reproducibility & Quickstart

```bash
# 1. Evaluate a HuggingFace model on the frozen 17-task corpus (Online-6 or full suite)
python3 -m smol_tasks.eval \
    --model HuggingFaceTB/SmolLM2-360M \
    --corpus-dir corpus/v1_authored \
    --tier online \
    --out results/smollm2_360m_online.json

# 2. Regenerate all paper tables, macros, SHA-256 manifest, and figures from permanent logs
python3 scripts/generate_paper_tables.py
python3 scripts/make_paper_figures.py
python3 scripts/make_fig6_trajectory.py
```

Every table, macro, and figure in [paper/main.pdf](paper/main.pdf) is deterministically generated from permanent JSON logs tracked in [paper/generated/manifest.json](paper/generated/manifest.json).
