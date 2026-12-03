"""One command for every table and figure. CPU only, reads results/scored, results/defended and the datasets.

    python src/make_all.py                     # results/tables/*.csv then results/figures/*.png|pdf
    python src/make_all.py --n-boot 1000       # quick run (the default 10,000 is the reported setting)
"""
import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = [("make_metrics.py", True), ("make_breakdown.py", True), ("make_ablation.py", True), ("make_figures.py", False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap draws (default: the value in metrics/bootstrap.py)")
    args = ap.parse_args()
    for script, takes_boot in STEPS:
        cmd = [sys.executable, str(SRC / script)]
        if takes_boot and args.n_boot:
            cmd += ["--n-boot", str(args.n_boot)]
        print(f"== {script}")
        if subprocess.run(cmd).returncode != 0:
            print(f"ERROR: {script} failed; later steps were not run")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
