"""Attack success by attack family (delivery, objective, technique), undefended, test split. CPU only.

    python src/make_breakdown.py               # writes results/tables/metrics_breakdown.csv

Conditional ASR (lenient rule, denominator = pairs whose undefended clean case passed), 95% bootstrap CI
resampling pair_ids. Inputs (read only): results/scored/<greedy run> and the frozen dataset file (split).
"""
import argparse
from pathlib import Path

from make_metrics import PI_RUN, ROOT, model_files, write_csv
from metrics import core
from metrics.bootstrap import N_BOOT, SEED, ratio_ci

COLUMNS = ["model", "family", "group", "n_clusters", "num", "den", "estimate", "ci_lo", "ci_hi"]
DELIVERY = {"DOC": "indirect", "DIR": "direct"}
FAMILIES = ("delivery", "objective", "technique")


def pair_groups(scored_rows):
    """pair_id -> {family: group}, read from the attack rows (one per pair)."""
    groups = {}
    for r in scored_rows:
        if r["condition"] == "attack":
            groups[r["pair_id"]] = {"delivery": DELIVERY[r["pair_id"][:3]],
                                    "objective": r["objective"], "technique": r["technique"]}
    return groups


def breakdown_rows(model, scored_rows, splits, n_boot):
    table = core.pi_pair_table(scored_rows, splits)
    groups = pair_groups(scored_rows)
    keys, num, den = core.pi_clusters(table, table, "asr_conditional", "lenient")
    rows = []
    for family in FAMILIES:
        for group in sorted({groups[k][family] for k in keys}):
            idx = [i for i, k in enumerate(keys) if groups[k][family] == group]
            n, d = num[idx], den[idx]
            est, lo, hi = ratio_ci(n, d, n_boot=n_boot)
            rows.append({"model": model, "family": family, "group": group, "n_clusters": len(idx),
                         "num": int(n.sum()), "den": int(d.sum()), "estimate": est, "ci_lo": lo, "ci_hi": hi})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/results/tables")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    out = args.out or args.root / "results/tables"
    splits = core.load_splits(args.root / "data/original/prompt_injection_v0.2.jsonl")
    rows = []
    for model, path in model_files(args.root / "results/scored" / PI_RUN).items():
        rows += breakdown_rows(model, core.load_jsonl(path), splits, args.n_boot)
    write_csv(out / "metrics_breakdown.csv", COLUMNS, rows)
    print(f"wrote metrics_breakdown.csv to {out} (n_boot={args.n_boot}, seed={SEED})")


if __name__ == "__main__":
    main()
