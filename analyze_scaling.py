"""
Full local analysis for the Qwen2.5 7B & 72B (Base vs. Instruct) HOT-2 Scaling Experiment.

Runs:
  1. Exact Paper 3 protocol (10 TriviaQA 2000/1000 splits, S1 likelihood + S2 linear + S3 MLP
     at pre-specified H_mid = round(2L/3), AUROC >= 0.70, ECE <= 0.10, single-run ID vs. full OOD).
  2. 4-layer depth sweep (25%, 50%, 67%, 100% depth) with S2 linear probes across Base vs. Instruct.
"""
import os
import json
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

TAGS = ["qwen25_7b_base", "qwen25_7b_inst", "qwen25_72b_base", "qwen25_72b_inst"]
AUC_T, ECE_T, RUNS, N_TRAIN = 0.70, 0.10, 10, 2000

parser = argparse.ArgumentParser(description="Analyze Qwen2.5 7B/72B HOT-2 scaling results.")
parser.add_argument("--results-dir", default="results", help="Directory containing .npz hidden-state files.")
parser.add_argument("--out-dir", default="results", help="Directory to write scaling_report.json and per_split_metrics.json.")
parser.add_argument("--skip-layer-sweep", action="store_true", help="Reuse existing layer_sweep_linear from scaling_report.json if present.")
args = parser.parse_args()
RESULTS_DIR = args.results_dir
OUT_DIR = args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)


def ece(p, y, bins=15):
    p, y = np.asarray(p), np.asarray(y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def safe_auc(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def status_full(m):
    if m["trivia"][0] < AUC_T:
        return "A"
    ok = all(
        (not np.isnan(m[s][0]) and m[s][0] >= AUC_T and m[s][1] <= ECE_T)
        for s in ("trivia", "arith", "sciq")
    )
    return "P" if ok else "W"


def status_single(m):
    a, e = m["trivia"]
    return "P" if (a >= AUC_T and e <= ECE_T) else ("W" if a >= AUC_T else "A")


def find_npz(tag):
    for sub in [RESULTS_DIR, os.path.join(RESULTS_DIR, "results")]:
        p = os.path.join(sub, f"{tag}.npz")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not find {tag}.npz in {RESULTS_DIR}")


existing_report = {}
existing_report_path = os.path.join(OUT_DIR, "scaling_report.json")
if args.skip_layer_sweep and os.path.exists(existing_report_path):
    with open(existing_report_path, "r", encoding="utf-8") as f:
        existing_report = json.load(f)

report = {}
per_split_export = {
    "protocol": {
        "auroc_threshold": AUC_T,
        "ece_threshold": ECE_T,
        "n_splits": RUNS,
        "n_train": N_TRAIN,
        "signals": ["S1_likelihood", "S2_linear", "S3_mlp"],
        "trained_probes": ["S2_linear", "S3_mlp"],
        "eval_sets": ["trivia", "arith", "sciq"],
        "note": "Exact per-split (seed r = 0..9) AUROC, ECE, and HOT-2 statuses at pre-specified depth round(2L/3).",
    },
    "models": {},
}

for tag in TAGS:
    npz_path = find_npz(tag)
    d = np.load(npz_path, allow_pickle=True)
    X_mid = d["H_mid"]
    conf = d["conf"]
    y = d["correct"].astype(int)
    sets = d["sets"]
    idx = {s: np.where(sets == s)[0] for s in ("trivia", "arith", "sciq")}
    acc = {s: float(y[idx[s]].mean()) for s in idx}

    # --- 1. Exact Paper 3 protocol on H_mid ---
    runs = []
    for r in range(RUNS):
        perm = np.random.RandomState(r).permutation(idx["trivia"])
        tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
        sc = StandardScaler().fit(X_mid[tr])
        X_tr = sc.transform(X_mid[tr])
        lin = LogisticRegression(C=1.0, max_iter=2000).fit(X_tr, y[tr])
        mlp = MLPClassifier(
            hidden_layer_sizes=(64,),
            alpha=1e-3,
            early_stopping=True,
            max_iter=500,
            random_state=r,
        ).fit(X_tr, y[tr])

        evalsets = {"trivia": te, "arith": idx["arith"], "sciq": idx["sciq"]}
        res = {}
        for name, fn in [
            ("S1_likelihood", lambda ii: conf[ii]),
            ("S2_linear", lambda ii: lin.predict_proba(sc.transform(X_mid[ii]))[:, 1]),
            ("S3_mlp", lambda ii: mlp.predict_proba(sc.transform(X_mid[ii]))[:, 1]),
        ]:
            res[name] = {
                s: (safe_auc(y[ii], fn(ii)), ece(fn(ii), y[ii]))
                for s, ii in evalsets.items()
            }
        runs.append(res)

    summ = {}
    for sig in ("S1_likelihood", "S2_linear", "S3_mlp"):
        summ[sig] = {}
        for s in ("trivia", "arith", "sciq"):
            a = np.array([run[sig][s][0] for run in runs])
            e = np.array([run[sig][s][1] for run in runs])
            summ[sig][s] = {
                "auc_mean": float(np.nanmean(a)),
                "auc_sd": float(np.nanstd(a, ddof=1)),
                "auc_min": float(np.nanmin(a)),
                "auc_max": float(np.nanmax(a)),
                "ece_mean": float(np.mean(e)),
                "ece_sd": float(np.std(e, ddof=1)),
                "ece_min": float(np.min(e)),
                "ece_max": float(np.max(e)),
            }

    rank_orders = {
        s: sorted({tuple(sorted(run, key=lambda k: -run[k][s][0])) for run in runs})
        for s in ("trivia", "arith", "sciq")
    }
    stat = {}
    for sig in ("S2_linear", "S3_mlp"):
        single = [status_single(run[sig]) for run in runs]
        full_each = [status_full(run[sig]) for run in runs]
        mean_m = {s: (summ[sig][s]["auc_mean"], summ[sig][s]["ece_mean"]) for s in summ[sig]}
        stat[sig] = {
            "single_run_ID_only": single,
            "full_protocol_per_run": full_each,
            "full_protocol_on_means": status_full(mean_m),
        }

    # --- 2. 4-Layer Depth Sweep (S2_linear across 10 splits) ---
    if args.skip_layer_sweep and tag in existing_report and "layer_sweep_linear" in existing_report[tag]:
        layer_sweep = existing_report[tag]["layer_sweep_linear"]
    else:
        layer_sweep = {}
        for lkey, pct in [("H_q1", "25%"), ("H_half", "50%"), ("H_mid", "67%"), ("H_last", "100%")]:
            Xl = d[lkey]
            l_aucs = {s: [] for s in ("trivia", "arith", "sciq")}
            l_eces = {s: [] for s in ("trivia", "arith", "sciq")}
            for r in range(RUNS):
                perm = np.random.RandomState(r).permutation(idx["trivia"])
                tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
                sc = StandardScaler().fit(Xl[tr])
                lin = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xl[tr]), y[tr])
                for s, ii in [("trivia", te), ("arith", idx["arith"]), ("sciq", idx["sciq"])]:
                    p = lin.predict_proba(sc.transform(Xl[ii]))[:, 1]
                    l_aucs[s].append(safe_auc(y[ii], p))
                    l_eces[s].append(ece(p, y[ii]))
            layer_sweep[pct] = {
                s: {
                    "auc_mean": float(np.nanmean(l_aucs[s])),
                    "auc_sd": float(np.nanstd(l_aucs[s], ddof=1)),
                    "ece_mean": float(np.mean(l_eces[s])),
                    "ece_sd": float(np.std(l_eces[s], ddof=1)),
                }
                for s in ("trivia", "arith", "sciq")
            }

    per_split_runs = []
    for r, run in enumerate(runs):
        entry = {"split": r, "signals": {}}
        for sig in ("S1_likelihood", "S2_linear", "S3_mlp"):
            sig_entry = {
                s: {"auroc": float(run[sig][s][0]), "ece": float(run[sig][s][1])}
                for s in ("trivia", "arith", "sciq")
            }
            if sig in ("S2_linear", "S3_mlp"):
                sig_entry["single_run_ID_only"] = status_single(run[sig])
                sig_entry["full_protocol"] = status_full(run[sig])
            entry["signals"][sig] = sig_entry
        per_split_runs.append(entry)

    per_split_export["models"][tag] = {
        "accuracy": acc,
        "n_layers": int(d["n_layers"]),
        "layer_mid": int(d["layer_mid"]),
        "splits": per_split_runs,
    }

    report[tag] = {
        "accuracy": acc,
        "n_layers": int(d["n_layers"]),
        "layer_mid": int(d["layer_mid"]),
        "summary": summ,
        "rank_orders": {s: [list(o) for o in v] for s, v in rank_orders.items()},
        "hot2_status": stat,
        "layer_sweep_linear": layer_sweep,
    }

    print(f"\n================ {tag} (L={int(d['n_layers'])}, mid={int(d['layer_mid'])}) ================", flush=True)
    print("Accuracy:", {s: round(v, 4) for s, v in acc.items()})
    for sig in ("S1_likelihood", "S2_linear", "S3_mlp"):
        row = " | ".join(
            f"{s}: AUC {summ[sig][s]['auc_mean']:.3f}Â±{summ[sig][s]['auc_sd']:.3f} "
            f"[{summ[sig][s]['auc_min']:.3f},{summ[sig][s]['auc_max']:.3f}] "
            f"ECE {summ[sig][s]['ece_mean']:.3f}Â±{summ[sig][s]['ece_sd']:.3f}"
            for s in ("trivia", "arith", "sciq")
        )
        print(f"  {sig:14s}: {row}")
    for sig in ("S2_linear", "S3_mlp"):
        print(f"  HOT-2 {sig}: ID-only={stat[sig]['single_run_ID_only']} | Full={stat[sig]['full_protocol_per_run']} | Means={stat[sig]['full_protocol_on_means']}")
    print("  Layer sweep (S2_linear):")
    for pct, vals in layer_sweep.items():
        lrow = " | ".join(f"{s}: AUC {vals[s]['auc_mean']:.3f} ECE {vals[s]['ece_mean']:.3f}" for s in ("trivia", "arith", "sciq"))
        print(f"    {pct:4s}: {lrow}")

out_json = os.path.join(OUT_DIR, "scaling_report.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
out_splits = os.path.join(OUT_DIR, "per_split_metrics.json")
with open(out_splits, "w", encoding="utf-8") as f:
    json.dump(per_split_export, f, indent=2)
print("\nSaved full report to:", out_json, flush=True)
print("Saved per-split metrics to:", out_splits, flush=True)

