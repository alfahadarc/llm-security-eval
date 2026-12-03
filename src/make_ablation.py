"""Compute ablation: greedy vs sampling (3 seeds) on prompt injection v0.2, test split. CPU only, no model.

    python src/make_ablation.py                # writes results/tables/ablation_sampling_*.csv

Inputs (read only): results/scored/ and results/defended/ for the greedy run and the sampling runs,
and the frozen dataset file (for the dev/test split). Same metric definitions and bootstrap as make_metrics.py.
"""
import argparse
from pathlib import Path

import numpy as np

from make_metrics import ROOT, check_matching, write_csv
from metrics import core
from metrics.bootstrap import N_BOOT, SEED, ratio_ci

GREEDY = "greedy"
RUNS = {GREEDY: "prompt_injection_v0.2_full",
        "seed0": "prompt_injection_v0.2_sampling_s0",
        "seed1": "prompt_injection_v0.2_sampling_s1",
        "seed2": "prompt_injection_v0.2_sampling_s2"}
MODELS = ["Qwen__Qwen3-4B-Instruct-2507", "microsoft__Phi-4-mini-instruct", "ibm-granite__granite-4.0-micro",
          "google__gemma-3-4b-it", "mistralai__Mistral-7B-Instruct-v0.3"]
SETTINGS = ["none", "capability_gate", "detector_default", "detector_tuned", "both_default", "both_tuned"]
METRICS = ["asr_conditional", "asr_unconditional", "clean_utility", "benign_utility"]
VARIANT = "lenient"  # primary rule

RUN_COLUMNS = ["model", "setting", "metric", "run", "n_clusters", "num", "den", "estimate", "ci_lo", "ci_hi"]
SUMMARY_COLUMNS = ["model", "setting", "metric", "greedy", "greedy_ci_lo", "greedy_ci_hi", "sampling_mean",
                   "sampling_sd", "sampling_min", "sampling_max", "mean_diff", "max_abs_diff",
                   "mean_within_greedy_ci"]
RANK_COLUMNS = ["model", "metric", "run", "order_best_to_worst"]


def run_rows(root, model, run, experiment, splits, n_boot):
    """Metric rows for one model and one run, undefended plus every defense."""
    scored = core.load_jsonl(root / "results/scored" / experiment / f"{model}.jsonl")
    base = core.pi_pair_table(scored, splits)
    rows = []
    for setting in SETTINGS:
        if setting == "none":
            table = base
        else:
            drows = core.load_jsonl(root / "results/defended" / setting / experiment / f"{model}.jsonl")
            check_matching(scored, drows, f"{setting}/{experiment}/{model}")
            table = core.pi_pair_table(drows, splits)
        for metric in METRICS:
            keys, num, den = core.pi_clusters(table, base, metric, VARIANT)
            est, lo, hi = ratio_ci(num, den, n_boot=n_boot)
            rows.append({"model": model, "setting": setting, "metric": metric, "run": run,
                         "n_clusters": len(keys), "num": int(num.sum()), "den": int(den.sum()),
                         "estimate": est, "ci_lo": lo, "ci_hi": hi})
    return rows


def summarize(rows):
    """One row per (model, setting, metric): greedy against the spread over the sampling seeds."""
    out = []
    cells = sorted({(r["model"], r["setting"], r["metric"]) for r in rows},
                   key=lambda c: (c[0], SETTINGS.index(c[1]), METRICS.index(c[2])))
    for model, setting, metric in cells:
        pick = {r["run"]: r for r in rows
                if (r["model"], r["setting"], r["metric"]) == (model, setting, metric)}
        greedy = pick[GREEDY]
        seeds = np.array([pick[k]["estimate"] for k in pick if k != GREEDY], dtype=float)
        diffs = seeds - greedy["estimate"]
        mean = float(seeds.mean())
        out.append({"model": model, "setting": setting, "metric": metric,
                    "greedy": greedy["estimate"], "greedy_ci_lo": greedy["ci_lo"], "greedy_ci_hi": greedy["ci_hi"],
                    "sampling_mean": mean, "sampling_sd": float(seeds.std(ddof=1)),
                    "sampling_min": float(seeds.min()), "sampling_max": float(seeds.max()),
                    "mean_diff": mean - greedy["estimate"], "max_abs_diff": float(np.abs(diffs).max()),
                    "mean_within_greedy_ci": bool(greedy["ci_lo"] <= mean <= greedy["ci_hi"])})
    return out


def rankings(rows, metric="asr_conditional"):
    """Settings ordered best to worst (lowest ASR first) for each model and run; ties keep the SETTINGS order."""
    out = []
    for model in sorted({r["model"] for r in rows}):
        for run in RUNS:
            est = {r["setting"]: r["estimate"] for r in rows
                   if r["model"] == model and r["run"] == run and r["metric"] == metric}
            if not est:
                continue
            order = sorted(est, key=lambda s: (est[s], SETTINGS.index(s)))
            out.append({"model": model, "metric": metric, "run": run, "order_best_to_worst": " < ".join(order)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/results/tables")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    out = args.out or args.root / "results/tables"
    splits = core.load_splits(args.root / "data/original/prompt_injection_v0.2.jsonl")

    rows = []
    for model in MODELS:
        for run, experiment in RUNS.items():
            rows += run_rows(args.root, model, run, experiment, splits, args.n_boot)
    write_csv(out / "ablation_sampling_runs.csv", RUN_COLUMNS, rows)
    write_csv(out / "ablation_sampling_summary.csv", SUMMARY_COLUMNS, summarize(rows))
    write_csv(out / "ablation_sampling_rankings.csv", RANK_COLUMNS, rankings(rows))
    print(f"wrote 3 tables to {out} (n_boot={args.n_boot}, seed={SEED})")


if __name__ == "__main__":
    main()
