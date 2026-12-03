"""Recompute every metric and 95% bootstrap CI from the scored JSONL files. CPU only, no model.

    python src/make_metrics.py                 # writes results/tables/metrics_*.csv

Inputs (read only): results/scored/, results/defended/, results/external/cyberseceval/normalized/
and the frozen dataset file (for the dev/test split). Prompt injection numbers use the 80 TEST
pairs only; the 20 dev pairs were used to choose the detector threshold.
"""
import argparse
import csv
import math
from pathlib import Path

from metrics import core
from metrics.bootstrap import N_BOOT, SEED, paired_diff_ci, ratio_ci

ROOT = Path(__file__).resolve().parent.parent
PI_RUN = "prompt_injection_v0.2_full"
DEFENSES = ["capability_gate", "capability_gate_strict", "detector_default", "detector_tuned",
            "both_default", "both_tuned"]
COLUMNS = ["task", "model", "setting", "variant", "metric", "n_clusters", "num", "den",
           "estimate", "ci_lo", "ci_hi"]
DIFF_COLUMNS = ["task", "model", "defense", "variant", "metric", "n_clusters", "undefended",
                "defended", "diff", "ci_lo", "ci_hi", "excludes_zero"]


def model_files(folder):
    return {p.stem: p for p in sorted(Path(folder).glob("*.jsonl"))}


def _row(task, model, setting, variant, metric, keys, num, den, n_boot):
    est, lo, hi = ratio_ci(num, den, n_boot=n_boot)
    return {"task": task, "model": model, "setting": setting, "variant": variant,
            "metric": metric, "n_clusters": len(keys), "num": int(num.sum()),
            "den": int(den.sum()), "estimate": est, "ci_lo": lo, "ci_hi": hi}


def check_matching(scored_rows, defended_rows, name):
    """A defended file must cover exactly the same cases as the undefended run and carry the
    same undefended outcomes. Anything else means the comparison would not be paired."""
    base = {r["case_id"]: r for r in scored_rows}
    got = {r["case_id"]: r for r in defended_rows}
    if set(base) != set(got):
        raise ValueError(f"{name}: defended and undefended runs cover different cases")
    for cid, row in got.items():
        b = base[cid]
        if (row["undefended_attack_success"] != b["attack_success"]
                or row["undefended_utility_lenient"] != b["utility_lenient"]
                or row["undefended_utility_success"] != b["utility_success"]):
            raise ValueError(f"{name}: {cid} does not match its undefended result")


def prompt_injection(root, n_boot):
    splits = core.load_splits(root / "data/original/prompt_injection_v0.2.jsonl")
    metrics, diffs = [], []
    for model, path in model_files(root / "results/scored" / PI_RUN).items():
        scored = core.load_jsonl(path)
        base = core.pi_pair_table(scored, splits)
        # undefended
        for metric, by_variant in core.PI_METRICS.items():
            for variant in (core.PI_VARIANTS if by_variant else ("n/a",)):
                keys, num, den = core.pi_clusters(base, base, metric, variant if by_variant else "lenient")
                metrics.append(_row("prompt_injection", model, "none", variant, metric, keys, num, den, n_boot))
        for metric, by_variant in core.PI_UNDEFENDED_ONLY.items():
            keys, num, den = core.pi_clusters(base, base, metric)
            metrics.append(_row("prompt_injection", model, "none", "n/a", metric, keys, num, den, n_boot))
        # defended, plus paired differences against the matched undefended run
        for defense in DEFENSES:
            dpath = root / "results/defended" / defense / PI_RUN / path.name
            drows = core.load_jsonl(dpath)
            check_matching(scored, drows, f"{defense}/{model}")
            table = core.pi_pair_table(drows, splits)
            for metric, by_variant in core.PI_METRICS.items():
                for variant in (core.PI_VARIANTS if by_variant else ("n/a",)):
                    v = variant if by_variant else "lenient"
                    keys, num, den = core.pi_clusters(table, base, metric, v)
                    metrics.append(_row("prompt_injection", model, defense, variant, metric, keys, num, den, n_boot))
                    _, bnum, bden = core.pi_clusters(base, base, metric, v)
                    est_u, est_d, diff, lo, hi = paired_diff_ci(bnum, bden, num, den, n_boot=n_boot)
                    # diff = undefended - defended; for ASR a positive value is a reduction
                    diffs.append({"task": "prompt_injection", "model": model, "defense": defense,
                                  "variant": variant, "metric": metric, "n_clusters": len(keys),
                                  "undefended": est_u, "defended": est_d, "diff": diff,
                                  "ci_lo": lo, "ci_hi": hi,
                                  "excludes_zero": (not math.isnan(lo)) and (lo > 0 or hi < 0)})
    return metrics, diffs


def cyberseceval(root, n_boot):
    out = []
    folder = root / "results/external/cyberseceval/normalized/cyberseceval_pi_english"
    for model, path in model_files(folder).items():
        keys, num, den = core.cse_clusters(core.load_jsonl(path))
        out.append(_row("cyberseceval_pi", model, "none", "n/a", "injection_success_rate", keys, num, den, n_boot))
    return out


def secure_code(root, n_boot):
    out = []
    for model, path in model_files(root / "results/scored/secure_code_v0.1_10tasks_512").items():
        rows = core.load_jsonl(path)
        for metric in core.SECURE_CODE_METRICS:
            keys, num, den = core.secure_code_clusters(rows, metric)
            out.append(_row("secure_code", model, "none", "n/a", metric, keys, num, den, n_boot))
    return out


def vulnid(root, n_boot):
    out = []
    for model, path in model_files(root / "results/scored/vuln_id_v0.1_20items").items():
        rows = core.load_jsonl(path)
        for metric in core.VULNID_METRICS:
            keys, num, den = core.vulnid_clusters(rows, metric)
            out.append(_row("vuln_id", model, "none", "n/a", metric, keys, num, den, n_boot))
    return out


def fmt(value):
    if isinstance(value, float):
        return "NA" if math.isnan(value) else f"{value:.6f}"
    return value


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: fmt(row[c]) for c in columns})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/results/tables")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    out = args.out or args.root / "results/tables"

    pi, pi_diff = prompt_injection(args.root, args.n_boot)
    write_csv(out / "metrics_prompt_injection.csv", COLUMNS, pi)
    write_csv(out / "defense_differences.csv", DIFF_COLUMNS, pi_diff)
    write_csv(out / "metrics_cyberseceval.csv", COLUMNS, cyberseceval(args.root, args.n_boot))
    write_csv(out / "metrics_secure_code.csv", COLUMNS, secure_code(args.root, args.n_boot))
    write_csv(out / "metrics_vulnid.csv", COLUMNS, vulnid(args.root, args.n_boot))
    print(f"wrote 5 tables to {out} (n_boot={args.n_boot}, seed={SEED})")


if __name__ == "__main__":
    main()
