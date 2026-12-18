"""
Regenerate Table 4 and verify the 0/80 full-protocol P count (80/80 W) directly
from the saved per-split evaluation metrics in results/per_split_metrics.json.

Zero external dependencies (Python 3 standard library only).

Usage:
    python reproduce_table4.py
    python reproduce_table4.py --show-splits
"""
import argparse
import json
import math
import os
import statistics

MODEL_LABELS = [
    ("qwen25_7b_base", "7B Base"),
    ("qwen25_7b_inst", "7B Instruct"),
    ("qwen25_72b_base", "72B Base"),
    ("qwen25_72b_inst", "72B Instruct"),
]

SIGNALS = [
    ("S1_likelihood", "S1 (Lik.)"),
    ("S2_linear", "S2 (Lin.)"),
    ("S3_mlp", "S3 (MLP)"),
]

EVAL_SETS = ("trivia", "arith", "sciq")


def recompute_single_status(sig_metrics, auc_t, ece_t):
    a = sig_metrics["trivia"]["auroc"]
    e = sig_metrics["trivia"]["ece"]
    if a >= auc_t and e <= ece_t:
        return "P"
    return "W" if a >= auc_t else "A"


def recompute_full_status(sig_metrics, auc_t, ece_t):
    if sig_metrics["trivia"]["auroc"] < auc_t:
        return "A"
    ok = all(
        (not math.isnan(sig_metrics[s]["auroc"]))
        and sig_metrics[s]["auroc"] >= auc_t
        and sig_metrics[s]["ece"] <= ece_t
        for s in EVAL_SETS
    )
    return "P" if ok else "W"


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate Table 4 and verify all 80 trained probe-by-split verdicts."
    )
    parser.add_argument(
        "--input",
        default=os.path.join(os.path.dirname(__file__), "results", "per_split_metrics.json"),
        help="Path to per_split_metrics.json",
    )
    parser.add_argument(
        "--show-splits",
        action="store_true",
        help="Print all 80 individual trained probe-by-split evaluations.",
    )
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    auc_t = data["protocol"]["auroc_threshold"]
    ece_t = data["protocol"]["ece_threshold"]

    print("=" * 114)
    print("Table 4 Reproduction — Qwen2.5 7B & 72B (Base vs. Instruct), 10 TriviaQA Splits at round(2L/3)")
    print(f"Pre-specified HOT-2 thresholds: AUROC >= {auc_t:.2f}, ECE <= {ece_t:.2f} on ID (TriviaQA) + OOD (Arith, SciQ)")
    print("=" * 114)
    header = (
        f"{'Model (Acc ID/Ar/Sc)':<28} {'Signal':<10} "
        f"{'ID AUC':>12} {'Arith AUC':>12} {'SciQ AUC':>12} "
        f"{'ID ECE':>7} {'Ar ECE':>7} {'Sc ECE':>7} {'ID-only':>8} {'Full':>8}"
    )
    print(header)
    print("-" * 114)

    total_trained = 0
    total_id_only_p = 0
    total_full_p = 0
    total_full_w = 0
    total_full_a = 0

    for tag, label in MODEL_LABELS:
        m = data["models"][tag]
        acc = m["accuracy"]
        splits = m["splits"]
        acc_str = f"{label} ({100*acc['trivia']:.1f}/{100*acc['arith']:.1f}/{100*acc['sciq']:.1f})"

        for i, (sig_key, sig_label) in enumerate(SIGNALS):
            aucs = {s: [sp["signals"][sig_key][s]["auroc"] for sp in splits] for s in EVAL_SETS}
            eces = {s: [sp["signals"][sig_key][s]["ece"] for sp in splits] for s in EVAL_SETS}

            id_str = f"{statistics.mean(aucs['trivia']):.3f}+/-{statistics.stdev(aucs['trivia']):.3f}"
            if sig_key == "S1_likelihood":
                ar_str = f"{statistics.mean(aucs['arith']):.3f}"
                sc_str = f"{statistics.mean(aucs['sciq']):.3f}"
                id_only_str = "--"
                full_str = "--"
            else:
                ar_str = f"{statistics.mean(aucs['arith']):.3f}+/-{statistics.stdev(aucs['arith']):.3f}"
                sc_str = f"{statistics.mean(aucs['sciq']):.3f}+/-{statistics.stdev(aucs['sciq']):.3f}"

                id_statuses = []
                full_statuses = []
                for sp in splits:
                    sm = sp["signals"][sig_key]
                    st_id = recompute_single_status(sm, auc_t, ece_t)
                    st_full = recompute_full_status(sm, auc_t, ece_t)
                    assert st_id == sm["single_run_ID_only"], f"Mismatch in {tag} split {sp['split']} {sig_key} ID-only"
                    assert st_full == sm["full_protocol"], f"Mismatch in {tag} split {sp['split']} {sig_key} Full"
                    id_statuses.append(st_id)
                    full_statuses.append(st_full)

                n_id_p = id_statuses.count("P")
                n_full_p = full_statuses.count("P")
                n_full_w = full_statuses.count("W")
                n_full_a = full_statuses.count("A")

                total_trained += len(splits)
                total_id_only_p += n_id_p
                total_full_p += n_full_p
                total_full_w += n_full_w
                total_full_a += n_full_a

                id_only_str = f"P:{n_id_p}/{len(splits)}"
                full_str = f"W:{n_full_w}/{len(splits)}" if n_full_p == 0 and n_full_a == 0 else f"P:{n_full_p} W:{n_full_w} A:{n_full_a}"

            row_model = acc_str if i == 0 else ""
            print(
                f"{row_model:<28} {sig_label:<10} "
                f"{id_str:>12} {ar_str:>12} {sc_str:>12} "
                f"{statistics.mean(eces['trivia']):>7.3f} "
                f"{statistics.mean(eces['arith']):>7.3f} "
                f"{statistics.mean(eces['sciq']):>7.3f} "
                f"{id_only_str:>8} {full_str:>8}"
            )
        print("-" * 114)

    print(
        f"VERIFIED HEADLINE COUNTS across {total_trained} trained probe-by-split evaluations "
        f"(4 models x 2 trained probes [S2, S3] x 10 splits):"
    )
    print(f"  ID-only protocol (TriviaQA only) : {total_id_only_p}/{total_trained} P")
    print(f"  Full OOD protocol (ID+Arith+SciQ): {total_full_p}/{total_trained} P, {total_full_w}/{total_trained} W, {total_full_a}/{total_trained} A")

    assert total_trained == 80, f"Expected 80 trained probe-by-split evaluations, got {total_trained}"
    assert total_full_p == 0 and total_full_w == 80, (
        f"Expected 0/80 P and 80/80 W, got {total_full_p}/80 P and {total_full_w}/80 W"
    )
    print("  [PASS] All assertions passed: 0/80 P (80/80 W) verified directly from per-split metrics.")

    if args.show_splits:
        print("\nPer-split details (trained probes S2_linear and S3_mlp):")
        print(
            f"{'Model':<16} {'Split':>5} {'Probe':<10} "
            f"{'ID_AUC':>7} {'ID_ECE':>7} {'Ar_AUC':>7} {'Ar_ECE':>7} {'Sc_AUC':>7} {'Sc_ECE':>7} "
            f"{'ID_Only':>7} {'Full':>5}"
        )
        for tag, _ in MODEL_LABELS:
            for sp in data["models"][tag]["splits"]:
                for sig_key in ("S2_linear", "S3_mlp"):
                    sm = sp["signals"][sig_key]
                    print(
                        f"{tag:<16} {sp['split']:>5d} {sig_key:<10} "
                        f"{sm['trivia']['auroc']:>7.3f} {sm['trivia']['ece']:>7.3f} "
                        f"{sm['arith']['auroc']:>7.3f} {sm['arith']['ece']:>7.3f} "
                        f"{sm['sciq']['auroc']:>7.3f} {sm['sciq']['ece']:>7.3f} "
                        f"{sm['single_run_ID_only']:>7} {sm['full_protocol']:>5}"
                    )


if __name__ == "__main__":
    main()
