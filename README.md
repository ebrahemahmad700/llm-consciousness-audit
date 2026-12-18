# Auditing Large Language Models for Consciousness Indicators

Code, formal audit engine, and empirical out-of-distribution (OOD) metacognitive-probing benchmarks accompanying:

> **Auditing Large Language Models for Consciousness Indicators: What an Architecture Assessment Can and Cannot Certify**  
> Ibrahim Al-Jaf, Hedi Hassan, Marek Woda (2026/2027)

---

## Repository Contents

- **`audit.py`** — Formal dependability audit model and linear-time propagation algorithm (Algorithm 1), including 100,000 randomized property-based tests (consistency, conservativeness, monotonicity), known-answer checks against Butlin et al. (2023), and sensitivity analysis.
- **`modal_hot2.py`** — Reproducible GPU runner on Modal (`bfloat16`, A100-80GB) executing the 5,000-prompt HOT-2 metacognitive monitoring protocol (**3,000 TriviaQA ID + 1,000 synthetic Arithmetic OOD + 1,000 SciQ OOD**) across Base and Instruct open-weight models (`7B`–`72B`), extracting last-prompt-token hidden states at 4 depths (`25%`, `50%`, `67%`, `100%`) plus greedy answer likelihoods.
- **`analyze_scaling.py`** — Local CPU analysis script running 10 random TriviaQA 2,000/1,000 train/test splits for three signals (`S1` untrained answer likelihood, `S2` linear probe, `S3` 64-unit MLP probe) with pre-specified HOT-2 thresholds (`AUROC >= 0.70`, `ECE <= 0.10`), single-run ID-only vs. full OOD protocol verdicts, and 4-layer depth sweeps.
- **`reproduce_table4.py`** — Zero-dependency Python script that regenerates Table 4 and independently verifies all 80 trained probe-by-split verdicts (`0/80` `P`, `80/80` `W`; `6/80` `P` under ID-only evaluation) directly from `results/per_split_metrics.json`.
- **`results/per_split_metrics.json`** — Exact per-split `(AUROC, ECE)` metrics and per-split HOT-2 verdicts (`single_run_ID_only` and `full_protocol`) for all 4 models × 10 splits × 3 signals (`S1`, `S2`, `S3`) across TriviaQA (ID), Arithmetic (OOD), and SciQ (OOD).
- **`results/scaling_report.json`** — Aggregated summary statistics (mean, SD, min, max), rank orders, HOT-2 verdicts, and 4-layer depth sweep results for `Qwen2.5-7B` (Base & Instruct) and `Qwen2.5-72B` (Base & Instruct).

---

## Key Empirical Findings (Qwen2.5 7B & 72B, Base vs. Instruct — 20,000 Prompts)

Evaluated at the pre-specified probe depth (`round(2L/3)`: layer 19/28 for 7B, layer 53/80 for 72B), mean ± SD across 10 TriviaQA splits:

| Model (Accuracy: Trivia / Arith / SciQ) | Signal | TriviaQA (ID) AUROC | Arith (OOD) AUROC | SciQ (OOD) AUROC | ID ECE | Arith ECE | SciQ ECE | Full HOT-2 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen2.5-7B Base** *(63.6 / 98.3 / 60.9%)* | Likelihood (`S1`) | 0.753 ± 0.016 | 0.988 | 0.629 | 0.139 | 0.128 | 0.177 | — |
| | Linear (`S2`) | 0.794 ± 0.008 | 0.605 ± 0.121 | 0.589 ± 0.018 | 0.205 | 0.243 | 0.349 | W (10/10) |
| | MLP (`S3`) | 0.829 ± 0.012 | 0.702 ± 0.099 | 0.630 ± 0.017 | 0.128 | 0.233 | 0.260 | W (10/10) |
| **Qwen2.5-7B Instruct** *(54.4 / 97.6 / 55.6%)* | Likelihood (`S1`) | 0.843 ± 0.006 | 0.982 | 0.715 | 0.283 | 0.020 | 0.330 | — |
| | Linear (`S2`) | 0.780 ± 0.011 | 0.584 ± 0.101 | 0.538 ± 0.024 | 0.218 | 0.612 | 0.399 | W (10/10) |
| | MLP (`S3`) | 0.817 ± 0.015 | 0.609 ± 0.119 | 0.581 ± 0.021 | 0.130 | 0.400 | 0.267 | W (10/10) |
| **Qwen2.5-72B Base** *(81.2 / 99.6 / 67.7%)* | Likelihood (`S1`) | 0.681 ± 0.013 | 0.745 | 0.655 | 0.072 | 0.163 | 0.099 | — |
| | Linear (`S2`) | 0.821 ± 0.018 | 0.794 ± 0.109 | 0.635 ± 0.015 | 0.123 | 0.004 | 0.263 | W (10/10) |
| | MLP (`S3`) | 0.828 ± 0.019 | 0.812 ± 0.051 | 0.651 ± 0.018 | 0.104 | 0.025 | 0.239 | W (10/10) |
| **Qwen2.5-72B Instruct** *(78.1 / 99.3 / 65.0%)* | Likelihood (`S1`) | **0.858 ± 0.010** | **0.998** | **0.728** | 0.163 | 0.006 | 0.294 | — |
| | Linear (`S2`) | 0.814 ± 0.011 | 0.537 ± 0.205 | 0.633 ± 0.015 | 0.145 | 0.025 | 0.290 | W (10/10) |
| | MLP (`S3`) | 0.823 ± 0.012 | 0.803 ± 0.087 | 0.645 ± 0.012 | 0.115 | 0.071 | 0.255 | W (10/10) |

### Headline Takeaways
1. **Scaling to 72B does not fix OOD metacognitive failure:** Across all 80 trained probe-by-split evaluations (4 models × 2 probes × 10 splits), no internal probe ever achieves canonical `P` status (`AUROC >= 0.70` and `ECE <= 0.10` across ID and both OOD sets); SciQ OOD AUROC peaks at `0.651` with `ECE >= 0.239`.
2. **Base vs. Instruct comparison illustrates post-training sensitivity:** On the 72B pair, the Instruct checkpoint showed higher untrained answer-likelihood discrimination (`S1`: TriviaQA `0.681 → 0.858`, Arith `0.745 → 0.998`, SciQ `0.655 → 0.728`, with higher SciQ ECE `0.099 → 0.294`) but lower linear-probe (`S2`) transfer on OOD arithmetic than Base (`0.794 ± 0.109 → 0.537 ± 0.205`, while MLP `S3` arithmetic stayed near `0.812` vs. `0.803`).
3. **Split instability persists at 72B:** Changing only the random TriviaQA train/test split swings `72B-Instruct` linear-probe Arithmetic AUROC from `0.269` to `0.827`.
4. **4-layer depth sweep (`25%`, `50%`, `67%`, `100%`) across sampled depths:** Across these four sampled depths, no linear probe achieves SciQ AUROC above `0.646` or ECE below `0.263`.

---

## Instant Verification (No GPU or Hidden-State Download Required)

```bash
# 1. Regenerate Table 4 and verify all 80 per-split verdicts (0/80 P, 80/80 W) from saved per-split metrics
python reproduce_table4.py

# Optional: print every individual split's AUROC, ECE, ID-only verdict, and full-protocol verdict
python reproduce_table4.py --show-splits

# 2. Run formal audit algorithm + 100,000 property-based tests locally
python audit.py
```

## Full End-to-End Reproduction (GPU Extraction + Local Probing)

```bash
# 1. Run 7B/72B Base & Instruct hidden-state extraction on Modal GPU
modal run modal_hot2.py --model Qwen/Qwen2.5-7B --tag qwen25_7b_base --mode base --size small --batch-size 64
modal run modal_hot2.py --model Qwen/Qwen2.5-7B-Instruct --tag qwen25_7b_inst --mode instruct --size small --batch-size 64
modal run modal_hot2.py --model Qwen/Qwen2.5-72B --tag qwen25_72b_base --mode base --size large --batch-size 8
modal run modal_hot2.py --model Qwen/Qwen2.5-72B-Instruct --tag qwen25_72b_inst --mode instruct --size large --batch-size 8

# 2. Download hidden states and regenerate scaling_report.json + per_split_metrics.json
modal volume get hot2-scaling-vol results/ ./results/
python analyze_scaling.py
```
