# Experiment Knowledge Graph: SMOL-TASKS & SMOL-NoLiMa: Zero-Format, Length-Stratified Reasoning Benchmark for Small Base LMs

- **Track:** `smol-tasks` | **Last updated:** `2026-12-17` | **Schema:** [`kg/SCHEMA.md`](file:///Users/ryankim/Desktop/CODING/papers/kg/SCHEMA.md) (`v1.0.0`)
- **Machine-readable source:** [`KNOWLEDGE_GRAPH.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/KNOWLEDGE_GRAPH.json)
- **Core research question:** Can pure-prose, zero-format, length-stratified reasoning tasks (short -> 1M) achieve >30% dynamic range, SNR > 5, and clean old-vs-modern data monotonicity on 25M-600M base LMs?
- **Primary metric:** `core12_pmass` (lower is better)

> **Graph Inventory:** **21 nodes** (**Flaw**: 1, **LiteraturePrior**: 2, **Hypothesis**: 1, **Mechanism**: 2, **Experiment**: 12, **Finding**: 1, **OpenBranch**: 2) · **11 edges** (`FALSIFIES`: 1, `LITERATURE_PRIOR`: 2, `MOTIVATES`: 2, `SUPPORTS`: 2, `TARGETS`: 2, `TESTED_BY`: 2)

## 1. Chosen KG Schema & Scientific Design Principles

This knowledge graph uses our repo-wide minimal **SEPIO-Lite + IBIS + Nanopublications + ML-Schema** design (defined in [`kg/SCHEMA.md`](file:///Users/ryankim/Desktop/CODING/papers/kg/SCHEMA.md)):
- **IBIS** provides the deliberative spine (`Flaw` $\to$ `Hypothesis` $\to$ `Mechanism`).
- **SEPIO** separates testable propositions (`Hypothesis`), empirical evidence (`Experiment`), and synthesized verdicts (`Finding`), encoding refutations (`FALSIFIES`) and confounders (`CONFOUNDED_BY`) as first-class edges so dead ends are never forgotten or repeated.
- **Nanopublications** enforce atomic provenance (`log_path`, `stage`, `scale`, `seed`, `matched_baseline_id`).
- **ML-Schema** decouples domain-specific measurements into a flexible `metrics: {}` dictionary so every research track plugs into the exact same validator and renderer.

## 2. Hypothesis → Experiment → Verdict → Open Branch Graph

*(Shows all Flaws, Hypotheses, Mechanisms, Verdicts/Findings, Open Branches, and key representative Experiments; all individual runs are tabulated in Section 6.)*

```mermaid
flowchart TD
  classDef flaw fill:#fde8e8,stroke:#c53030,stroke-width:2px,color:#742a2a
  classDef prior fill:#edf2f7,stroke:#4a5568,stroke-width:1px,color:#2d3748
  classDef hyp_ok fill:#e6fffa,stroke:#2c7a7b,stroke-width:2px,color:#234e52
  classDef hyp_fail fill:#fff5f5,stroke:#c53030,stroke-dasharray: 5 3,color:#742a2a
  classDef hyp_open fill:#ebf8ff,stroke:#2b6cb0,stroke-width:2px,color:#2a4365
  classDef mech_win fill:#c6f6d5,stroke:#22543d,stroke-width:2.5px,color:#1c4532
  classDef mech_fail fill:#fed7d7,stroke:#9b2c2c,stroke-width:1.5px,color:#742a2a
  classDef mech_neutral fill:#fefcbf,stroke:#975a16,stroke-width:1.5px,color:#744210
  classDef exp fill:#f7fafc,stroke:#718096,stroke-width:1px,color:#1a202c
  classDef finding_win fill:#d4f8e8,stroke:#276749,stroke-width:2px,color:#1c4532
  classDef finding_fail fill:#ffe5e5,stroke:#9b2c2c,stroke-width:2px,color:#742a2a
  classDef finding_conf fill:#feebc8,stroke:#c05621,stroke-width:2px,color:#7b341e
  classDef branch fill:#e9d8fd,stroke:#553c9a,stroke-width:2px,color:#322659
  subgraph Flaws["Flaws / Pathologies"]
    flaw_small_eval["Small Base-Model Evaluation Is Confounded & Noisy"]
  end
  subgraph LiteraturePriors["Literature Priors"]
    lit_datadecide["DataDecide & FineTasks Continuous Likelihood Evaluation"]
    lit_ewok_nolima_babilong["EWoK, NoLiMa, BABILong, CLUTRR & Zoology"]
  end
  subgraph Hypothesiss["Hypotheses"]
    hyp_pure_prose_calibration["Pure-Prose Continuation Yields >30% Spread & Old-vs-Modern Data Monotonicity"]
  end
  subgraph Mechanisms["Mechanisms"]
    mech_smol_tasks_v1["(WIN) SMOL-TASKS Core-13 Suite (short -> 1M procedural narrative)"]
    mech_pruned_floor_tasks["(FAIL) 5 Stretch Tasks Pruned from Core (<600M Floor / Low SNR)"]
  end
  subgraph Experiments["Key Representative Experiments"]
    exp_cal_7models["7-Model Scale & Data-Quality Calibration Ladder (short, 1k, 4k) | 31.7% -> 65.8% (+34.1%)"]
    exp_ref150m_modern2026_20tpp["ref150m_modern2026_20tpp"]
    exp_ref150m_modern2026_30tpp["ref150m_modern2026_30tpp"]
    exp_ref150m_modern2026_40tpp["ref150m_modern2026_40tpp"]
    exp_ref150m_vanilla2017_20tpp["ref150m_vanilla2017_20tpp"]
    exp_ref150m_vanilla2017_lr6e4_20tpp["ref150m_vanilla2017_lr6e4_20tpp"]
    exp_ref150m_vanilla2017_lr6e4_30tpp["ref150m_vanilla2017_lr6e4_30tpp"]
    exp_ref150m_vanilla2017_lr6e4_40tpp["ref150m_vanilla2017_lr6e4_40tpp"]
    exp_ref65m_modern2026_wsd_20tpp["ref65m_modern2026_wsd_20tpp"]
    exp_ref65m_vanilla2017_lr6e4_20tpp["ref65m_vanilla2017_lr6e4_20tpp"]
    exp_ref65m_vanilla2017_lr6e4_30tpp["ref65m_vanilla2017_lr6e4_30tpp"]
    exp_ref65m_vanilla2017_lr6e4_40tpp["ref65m_vanilla2017_lr6e4_40tpp"]
  end
  subgraph Findings["Verdicts & Findings"]
    find_data_monotonicity["(CONFIRMED) Strong Data-Quality & Scale Separation Confirmed on Core-12"]
  end
  subgraph OpenBranchs["Open Unexplored Branches"]
    ob_extreme_esa_drope["(P0) Evaluate Converged 152M/355M ESA + DroPE Checkpoints across 1K -> 1M"]
    ob_seed_snr_vs_piqa["(P1) Quantify Seed-to-Seed SNR vs PIQA / ARC-E / HellaSwag"]
  end
  lit_datadecide -->|prior| hyp_pure_prose_calibration
  lit_ewok_nolima_babilong -->|prior| mech_smol_tasks_v1
  hyp_pure_prose_calibration -->|targets| flaw_small_eval
  mech_smol_tasks_v1 -->|targets| flaw_small_eval
  hyp_pure_prose_calibration -->|tested by| exp_cal_7models
  mech_smol_tasks_v1 -->|tested by| exp_cal_7models
  exp_cal_7models -->|supports| find_data_monotonicity
  find_data_monotonicity -->|supports| hyp_pure_prose_calibration
  exp_cal_7models -. FALSIFIES .-> mech_pruned_floor_tasks
  find_data_monotonicity -->|motivates| ob_extreme_esa_drope
  find_data_monotonicity -->|motivates| ob_seed_snr_vs_piqa
  class flaw_small_eval flaw
  class lit_datadecide prior
  class lit_ewok_nolima_babilong prior
  class hyp_pure_prose_calibration hyp_ok
  class mech_smol_tasks_v1 mech_win
  class mech_pruned_floor_tasks mech_fail
  class exp_cal_7models exp
  class find_data_monotonicity finding_win
  class ob_extreme_esa_drope branch
  class ob_seed_snr_vs_piqa branch
  class exp_ref150m_modern2026_20tpp exp
  class exp_ref150m_modern2026_30tpp exp
  class exp_ref150m_modern2026_40tpp exp
  class exp_ref150m_vanilla2017_20tpp exp
  class exp_ref150m_vanilla2017_lr6e4_20tpp exp
  class exp_ref150m_vanilla2017_lr6e4_30tpp exp
  class exp_ref150m_vanilla2017_lr6e4_40tpp exp
  class exp_ref65m_modern2026_wsd_20tpp exp
  class exp_ref65m_vanilla2017_lr6e4_20tpp exp
  class exp_ref65m_vanilla2017_lr6e4_30tpp exp
  class exp_ref65m_vanilla2017_lr6e4_40tpp exp
```

## 3. Do-Not-Repeat / Falsified Mechanisms Registry

| ID | Mechanism / Hypothesis | Falsifying Evidence | Exact Root Cause | Do-Not-Repeat Rule |
| :--- | :--- | :--- | :--- | :--- |
| `mech_pruned_floor_tasks` | **5 Stretch Tasks Pruned from Core (<600M Floor / Low SNR)** | `exp_cal_7models` | Multi-step zero-shot mental arithmetic (narrative_ledger, quant_compare), 3-circuit 2-hop propagation (causal_chain), and unanchored 2-hop kinship (kinship_graph) exceed single-forward-pass capacity of 70M-600M base models; frequency_agg rewards unigram repetition on 70M models. | Keep these 5 tasks as core=False stretch tasks for >=1.5B models; do not include multi-op mental arithmetic without intermediate scratchpad in <600M core suites. |

## 4. Confirmed Wins, Mathematical Proofs & Confounder Audits

### Confirmed Winning Mechanisms

| ID | Mechanism | Supporting Runs | Summary |
| :--- | :--- | :--- | :--- |
| `mech_smol_tasks_v1` | **SMOL-TASKS Core-13 Suite (short -> 1M procedural narrative)** | — | 12 empirically calibrated pure-prose reasoning tasks across 6 families (logic, multihop, math, state, icl, world) plus delta_ppl, with entity-disjoint coherent filler scaling to 1M tokens in 3ms and O(1) KV-cache cropping. |

### Synthesized Findings & Audits

| ID | Verdict | Finding | Details |
| :--- | :--- | :--- | :--- |
| `find_data_monotonicity` | `CONFIRMED` | **Strong Data-Quality & Scale Separation Confirmed on Core-12** | SmolLM2-135M (FineWeb-Edu) beats Pythia-160M (The Pile, larger) by +7.1% prob_mass / +12.2% greedy and matches Pythia-410M (3x larger). SmolLM2-360M beats Pythia-410M by +8.9% prob_mass / +16.3% greedy. All 12 Core tasks achieve SNR 5.3-21.1 with zero format tricks. |

## 5. Active Direction Graph (Research Roadmap & Queue)

```mermaid
flowchart LR
  classDef theory fill:#ede9fe,stroke:#6d28d9,color:#1e1b4b
  classDef analysis fill:#dbeafe,stroke:#1d4ed8,color:#172554
  classDef experiment fill:#dcfce7,stroke:#15803d,color:#052e16
  classDef scale_up fill:#fef3c7,stroke:#b45309,color:#451a03
  classDef done fill:#f3f4f6,stroke:#6b7280,color:#374151
  ob_extreme_esa_drope["(P0/SCALE_UP) Evaluate Converged 152M/355M ESA + DroPE Checkpoints across 1K -> 1M"]
  class ob_extreme_esa_drope scale_up
  ob_seed_snr_vs_piqa["(P1/ANALYSIS) Quantify Seed-to-Seed SNR vs PIQA / ARC-E / HellaSwag"]
  class ob_seed_snr_vs_piqa analysis
```

### 5B. Directions to Analyze (Mechanistic & Diagnostic X-Rays)

| Status | Priority | ID | Direction | Depends On | How It Differs From Prior Failures | Falsification Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `[ ] queued` | `P1` | `ob_seed_snr_vs_piqa` | **Quantify Seed-to-Seed SNR vs PIQA / ARC-E / HellaSwag** — Evaluate multi-seed FineWeb-Edu 65M & 152M checkpoints on SMOL-TASKS Core-12 vs standard lm-eval PIQA/ARC-E/HellaSwag to empirically prove >=5x higher seed-to-seed SNR. | — | Measures direct cross-seed variance on identical FineWeb-Edu checkpoints rather than single-seed bootstrap SE alone. | SMOL-TASKS Core-12 SNR is <2x higher than PIQA/ARC-E/HellaSwag across matched seeds. |

### 5D. Scale-Up & Generality Gates (Deferred per Scale-Up-Last)

| Status | Priority | ID | Direction | Depends On | How It Differs From Prior Failures | Falsification Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `[ ] queued` | `P0` | `ob_extreme_esa_drope` | **Evaluate Converged 152M/355M ESA + DroPE Checkpoints across 1K -> 1M** — Run SMOL-TASKS Core-13 on our converged sparse-attn-diag 152M & 355M checkpoints (Dense SSMax, Qwen Gated, SP-KV, ESA, ESA+DroPE) from short up to 64K-1M on H100, and audit write-gate g_kv drop rates on clue vs filler sentences to prove zero outlier leakage. | — | Uses calibrated Core-13 zero-outlier narrative suite rather than synthetic NIAH or noisy MC tasks. | Write-gate g_kv drop rate on SMOL-NoLiMa clue sentences differs from background prose by >3%, or ESA+DroPE fails to outperform Dense+YaRN at 64K-1M. |

## 6. Complete Experiment Evidence Log

| Stage | Experiment ID | Scale | Seed | Status | Core-12 PMass | Core-12 Choice | Core-12 Greedy | Split-Elim | Set-Mem | Baseline | Log |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| calibration_v1 | `exp_cal_7models` | 70M-600M (Pythia-70/160/410M, GPT-2 124M, SmolLM2-135/360M, Qwen3-0.6B) | 42 | `completed` | 31.7% -> 65.8% (+34.1%) | 33.3% -> 74.5% (+41.2%) | 8.7% -> 59.2% (+50.5%) | 13.8% -> 57.6% (SNR 10.1) | 11.0% -> 82.9% (SNR 21.1) | — | [`calibration_report_short.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/calibration_report_short.json) |
| auto_import | `exp_ref150m_modern2026_20tpp` | 150m / 3.00B tok | — | `completed` | — | — | — | — | — | — | [`ref150m_modern2026_20tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref150m_modern2026_20tpp.json) |
| auto_import | `exp_ref150m_modern2026_30tpp` | 150m / 4.50B tok | — | `completed` | — | — | — | — | — | — | [`ref150m_modern2026_30tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref150m_modern2026_30tpp.json) |
| auto_import | `exp_ref150m_modern2026_40tpp` | 150m / 6.00B tok | — | `completed` | — | — | — | — | — | — | [`ref150m_modern2026_40tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref150m_modern2026_40tpp.json) |
| auto_import | `exp_ref150m_vanilla2017_20tpp` | 150m / 3.00B tok | — | `completed` | — | — | — | — | — | — | [`ref150m_vanilla2017_20tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref150m_vanilla2017_20tpp.json) |
| auto_import | `exp_ref150m_vanilla2017_lr6e4_20tpp` | 150m / 3.00B tok | — | `completed` | — | — | — | — | — | — | [`ref150m_vanilla2017_lr6e4_20tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref150m_vanilla2017_lr6e4_20tpp.json) |
| auto_import | `exp_ref150m_vanilla2017_lr6e4_30tpp` | 150m / 4.50B tok | — | `completed` | — | — | — | — | — | — | [`ref150m_vanilla2017_lr6e4_30tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref150m_vanilla2017_lr6e4_30tpp.json) |
| auto_import | `exp_ref150m_vanilla2017_lr6e4_40tpp` | 150m / 6.00B tok | — | `completed` | — | — | — | — | — | — | [`ref150m_vanilla2017_lr6e4_40tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref150m_vanilla2017_lr6e4_40tpp.json) |
| auto_import | `exp_ref65m_modern2026_wsd_20tpp` | 65m / 1.30B tok / WSD | — | `completed` | — | — | — | — | — | — | [`ref65m_modern2026_wsd_20tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref65m_modern2026_wsd_20tpp.json) |
| auto_import | `exp_ref65m_vanilla2017_lr6e4_20tpp` | 65m / 1.30B tok | — | `completed` | — | — | — | — | — | — | [`ref65m_vanilla2017_lr6e4_20tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref65m_vanilla2017_lr6e4_20tpp.json) |
| auto_import | `exp_ref65m_vanilla2017_lr6e4_30tpp` | 65m / 1.95B tok | — | `completed` | — | — | — | — | — | — | [`ref65m_vanilla2017_lr6e4_30tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref65m_vanilla2017_lr6e4_30tpp.json) |
| auto_import | `exp_ref65m_vanilla2017_lr6e4_40tpp` | 65m / 2.60B tok | — | `completed` | — | — | — | — | — | — | [`ref65m_vanilla2017_lr6e4_40tpp.json`](file:///Users/ryankim/Desktop/CODING/papers/smol-tasks/results/paper_final/ref65m_vanilla2017_lr6e4_40tpp.json) |
