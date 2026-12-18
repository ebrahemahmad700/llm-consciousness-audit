# Auditing Large Language Models for Consciousness Indicators

Code, formal audit engine, and empirical out-of-distribution (OOD) metacognitive-probing benchmarks accompanying:

> **Auditing Large Language Models for Consciousness Indicators: What an Architecture Assessment Can and Cannot Certify**  
> Ibrahim Al-Jaf, Hedi Hassan, Marek Woda (2026/2027)

---

## Repository Contents

- **`audit.py`** — Formal dependability audit model and linear-time propagation algorithm (Algorithm 1), including the worked Claude Sonnet 4.5 profile matching Tables 2 and 3, 100,000 randomized property-based tests (consistency, conservativeness, monotonicity, strict-only-demotes), known-answer checks against Butlin et al. (2023), and sensitivity analysis.
  - **Conflict-resolution boundary (Sect. 3.2):** `audit.py` accepts **one pre-resolved status per feature**. When admitted primary sources support conflicting statuses for the same feature, assessors apply the paper's conflict-resolution rule *before* entering findings into `audit.py` (higher-grade source governs; equal-grade conflicts are coded `?` / Unestablished with the disagreement recorded in the external evidence log).
- **`modal_hot2.py`** — Reproducible GPU runner on Modal (`bfloat16`, A100-80GB) executing the 5,000-prompt HOT-2 metacognitive monitoring protocol (**3,000 TriviaQA ID + 1,000 synthetic Arithmetic OOD + 1,000 SciQ OOD**) across Base and Instruct open-weight models (`7B`–`72B`), extracting last-prompt-token hidden states at 4 depths (`25%`, `50%`, `67%`, `100%`) plus greedy answer likelihoods. Base checkpoints are queried with a 3-shot plain-text prompt (`Question: ... / Answer:`) and Instruct checkpoints with their native chat template (`apply_chat_template`).
- **`requirements.txt`** — Pinned local analysis dependency versions (`audit.py` and `reproduce_table4.py` use Python 3 standard library only).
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
1. **Scaling to 72B does not fix OOD metacognitive failure:** Across all 80 trained probe-by-split evaluations (4 models × 2 probes × 10 splits), no internal probe ever achieves canonical `P` status (`AUROC >= 0.70` and `ECE <= 0.10` across ID and both OOD sets); across the 10-split means, SciQ OOD AUROC peaks at `0.651` with mean `ECE >= 0.239`.
2. **Base vs. Instruct comparison (under their respective prompt formats) illustrates post-training sensitivity:** Comparing the 72B Base checkpoint (3-shot plain-text prompt) against the 72B Instruct checkpoint (3-shot native chat template), Instruct showed higher untrained answer-likelihood discrimination (`S1`: TriviaQA `0.681 → 0.858`, Arith `0.745 → 0.998`, SciQ `0.655 → 0.728`, with higher SciQ ECE `0.099 → 0.294`) but lower linear-probe (`S2`) transfer on OOD arithmetic than Base (`0.794 ± 0.109 → 0.537 ± 0.205`, while MLP `S3` arithmetic stayed near `0.812` vs. `0.803`).
3. **Split instability persists at 72B:** Changing only the random TriviaQA train/test split swings `72B-Instruct` linear-probe Arithmetic AUROC from `0.269` to `0.827`.
4. **4-layer depth sweep (`25%`, `50%`, `67%`, `100%`) across sampled depths:** Across these four sampled depths, no linear probe achieves 10-split mean SciQ AUROC above `0.646` or mean ECE below `0.263`.

---

## Pinned Inputs & Environment (for Full Rerun)

| Component | Identifier / Version | Exact Revision / Pin |
|---|---|---|
| Model (7B Base) | `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` |
| Model (7B Instruct) | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Model (72B Base) | `Qwen/Qwen2.5-72B` | `efba10c8e54e91e0d9570ab5f7b51a958474d4cb` |
| Model (72B Instruct) | `Qwen/Qwen2.5-72B-Instruct` | `495f39366efef23836d0cfae4fbe635880d2be31` |
| Dataset (ID) | `mandarjoshi/trivia_qa` (`rc.nocontext`, `validation`, `n=3000`, `random_state=0`) | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` |
| Dataset (OOD SciQ) | `allenai/sciq` (`test`, `n=1000`) | `2c94ad3e1aafab77146f384e23536f97a4849815` |
| Dataset (OOD Arith) | Synthetic 5-type arithmetic (`n=1000`, `random.Random(0)`) | Generated in `modal_hot2.py` |
| Local analysis env | Python `3.10.0` | `numpy==2.2.6`, `scikit-learn==1.7.2`, `modal==1.6.4` (`requirements.txt`) |
| Modal GPU container | Debian slim, Python `3.11.18`, A100-80GB (`bfloat16`) | `torch==2.16.0`, `transformers==5.27.1`, `accelerate==1.16.0`, `datasets==5.2.0`, `numpy==2.4.6`, `pandas==3.1.2`, `pyarrow==26.0.1`, `sentencepiece==0.2.3`, `protobuf==7.37.0`, `huggingface-hub==2.8.0` |
| Verification scripts | `audit.py`, `reproduce_table4.py` | Python 3 standard library only (zero external packages) |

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
