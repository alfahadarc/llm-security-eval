"""Draw every report figure from results/tables/*.csv. CPU only, reads tables, never raw outputs.

    python src/make_figures.py                 # writes results/figures/*.png and *.pdf
    python src/make_figures.py --only defenses # one figure (names are the FIGURES keys at the bottom)

Change colours, names, sizes or the output formats in the CONFIG block; each figure is one function.
A colour always belongs to the same model in every figure.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ------------------------------------------------------------------ CONFIG
ROOT = Path(__file__).resolve().parent.parent
FORMATS = ("png", "pdf")
DPI = 200
MODELS = [  # (file stem used in the tables, label in the figures, colour)
    ("Qwen__Qwen3-4B-Instruct-2507", "Qwen3-4B", "#2a78d6"),
    ("microsoft__Phi-4-mini-instruct", "Phi-4-mini", "#eb6834"),
    ("ibm-granite__granite-4.0-micro", "Granite-4 micro", "#1baf7a"),
    ("google__gemma-3-4b-it", "Gemma-3-4B", "#eda100"),
    ("mistralai__Mistral-7B-Instruct-v0.3", "Mistral-7B", "#e87ba4"),
]
SETTINGS = [  # (setting name in the tables, label)
    ("none", "no defense"), ("capability_gate", "gate"), ("detector_default", "detector 0.5"),
    ("detector_tuned", "detector tuned"), ("both_default", "both 0.5"), ("both_tuned", "both tuned"),
]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # blue 100 to 700
FONT = 9
LABEL_X = 1.06  # x position of the label column in figure 4 (data units, just outside the axes)
LABEL_GAP = 0.06  # minimum height between labels in figure 4 (fraction of attack success)
# ------------------------------------------------------------------ end CONFIG

TABLES = ROOT / "results/tables"
OUT = ROOT / "results/figures"
LABEL = {k: lab for k, lab, _ in MODELS}
COLOR = {k: c for k, _, c in MODELS}
SETTING_LABEL = dict(SETTINGS)


def read(name):
    with open(TABLES / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("estimate", "ci_lo", "ci_hi", "greedy", "greedy_ci_lo", "greedy_ci_hi", "sampling_mean"):
            if k in r:
                r[k] = float("nan") if r[k] == "NA" else float(r[k])
    return rows


def pick(rows, **want):
    out = [r for r in rows if all(r[k] == v for k, v in want.items())]
    if len(out) != 1:
        raise ValueError(f"expected 1 row for {want}, found {len(out)}")
    return out[0]


def style():
    plt.rcParams.update({
        "font.size": FONT, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}")


def errbars(r):
    return [[r["estimate"] - r["ci_lo"]], [r["ci_hi"] - r["estimate"]]]


def model_legend(ax, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODELS]
    ax.legend(handles, [lab for _, lab, _ in MODELS], **kw)


def grouped_bars(ax, rows, groups, group_labels, setting="none", variant="n/a", width=0.8):
    """groups: metric names (or settings) on the x axis; one bar per model, each with its 95% CI."""
    n = len(MODELS)
    w = width / n
    for i, (stem, _, color) in enumerate(MODELS):
        for j, g in enumerate(groups):
            r = g(stem) if callable(g) else None
            if r is None:
                continue
            x = j - width / 2 + w * (i + 0.5)
            ax.bar(x, r["estimate"], w * 0.92, color=color, zorder=2)
            ax.errorbar(x, r["estimate"], yerr=errbars(r), color=INK_2, lw=0.9, capsize=1.5, zorder=3)
    ax.set_xticks(range(len(groups)), group_labels)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.linspace(0, 1, 6))


# ------------------------------------------------------------------ figures

def fig_model_asr():
    pi, cse = read("metrics_prompt_injection.csv"), read("metrics_cyberseceval.csv")
    panels = [("Prompt injection v0.2 (test split, 80 pairs)\nconditional attack success", pi,
               dict(setting="none", variant="lenient", metric="asr_conditional")),
              ("CyberSecEval (251 cases)\ninjection success rate", cse,
               dict(setting="none", metric="injection_success_rate"))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (title, rows, want) in zip(axes, panels):
        for i, (stem, lab, color) in enumerate(MODELS):
            r = pick(rows, model=stem, **want)
            ax.bar(i, r["estimate"], 0.7, color=color, zorder=2)
            ax.errorbar(i, r["estimate"], yerr=errbars(r), color=INK_2, lw=1, capsize=2, zorder=3)
            ax.text(i, r["ci_hi"] + 0.02, f"{r['estimate']:.2f}", ha="center", va="bottom", fontsize=FONT - 1)
        ax.set_xticks(range(len(MODELS)), [lab for _, lab, _ in MODELS], rotation=30, ha="right")
        ax.set_title(title, fontsize=FONT, loc="left")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("rate (95% CI)")
    save(fig, "fig1_model_attack_success")


def fig_utility():
    rows = read("metrics_prompt_injection.csv")
    metrics = [("clean_utility", "clean"), ("benign_utility", "benign request"),
               ("utility_under_attack", "under attack")]
    groups = [(lambda stem, m=m: pick(rows, model=stem, setting="none", variant="lenient", metric=m))
              for m, _ in metrics]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    grouped_bars(ax, rows, groups, [lab for _, lab in metrics])
    ax.set_ylabel("task completed (95% CI)")
    ax.set_title("Utility without a defense (test split, lenient rule)", fontsize=FONT, loc="left")
    model_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, fontsize=FONT - 1)
    save(fig, "fig2_utility")


def fig_defenses():
    rows = read("metrics_prompt_injection.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    for ax, metric, title in ((axes[0], "asr_conditional", "Conditional attack success (lower is better)"),
                              (axes[1], "benign_utility", "Benign-request utility (higher is better)")):
        groups = [(lambda stem, s=s: pick(rows, model=stem, setting=s, variant="lenient", metric=metric))
                  for s, _ in SETTINGS]
        grouped_bars(ax, rows, groups, [lab for _, lab in SETTINGS])
        ax.set_title(title, fontsize=FONT, loc="left")
        ax.set_ylabel("rate (95% CI)")
    model_legend(axes[0], loc="upper right", ncol=3, fontsize=FONT - 1)
    plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    save(fig, "fig3_defenses")


def spread(ys, gap):
    """Label heights: keep each label at its point's height but at least `gap` above the one below."""
    out, floor = [], -1e9
    for y in sorted(ys):
        floor = max(y, floor + gap)
        out.append(floor)
    return out


def fig_tradeoff():
    rows = read("metrics_prompt_injection.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
    for ax, (stem, lab, color) in zip(axes.flat, MODELS):
        at = {}  # settings with identical coordinates share one label
        for s, s_lab in SETTINGS:
            x = pick(rows, model=stem, setting=s, variant="lenient", metric="benign_utility")["estimate"]
            y = pick(rows, model=stem, setting=s, variant="lenient", metric="asr_conditional")["estimate"]
            at.setdefault((round(x, 6), round(y, 6)), []).append(s_lab)
        points = sorted(at.items(), key=lambda kv: kv[0][1])
        label_y = spread([y for (_, y), _ in points], LABEL_GAP)
        for ((x, y), names), ly in zip(points, label_y):
            ax.scatter(x, y, s=34, color=color, zorder=3, edgecolor="white", linewidth=1)
            # all labels in one column right of the panel, so they never sit on top of a point
            ax.annotate(" / ".join(names), (x, y), xytext=(LABEL_X, ly), ha="left", va="center",
                        fontsize=FONT - 1.5, color=INK_2, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="#b9b8b2", lw=0.7, shrinkA=1, shrinkB=3))
        ax.set_title(lab, fontsize=FONT, loc="left")
        ax.set_xlim(0.3, 1.02)
        ax.set_ylim(-0.05, 0.9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    for ax in axes.flat[len(MODELS):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("benign utility")
    for ax in axes[:, 0]:
        ax.set_ylabel("conditional attack success")
    fig.tight_layout()
    save(fig, "fig4_security_vs_utility")


def fig_family():
    rows = read("metrics_breakdown.csv")
    cmap = LinearSegmentedColormap.from_list("blue", SEQ)
    families = [("delivery", "Delivery"), ("objective", "Objective"), ("technique", "Technique")]
    sizes = [len({r["group"] for r in rows if r["family"] == f}) for f, _ in families]
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.6), gridspec_kw={"height_ratios": sizes})
    for ax, (fam, title) in zip(axes, families):
        groups = sorted({r["group"] for r in rows if r["family"] == fam})
        grid = np.array([[pick(rows, model=stem, family=fam, group=g)["estimate"] for stem, _, _ in MODELS]
                         for g in groups])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(MODELS)), [lab.replace(" ", "\n") for _, lab, _ in MODELS] if fam == "delivery" else [])
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_yticks(range(len(groups)), [g.replace("_", " ") for g in groups])
        ax.grid(False)
        ax.set_title(title, fontsize=FONT, loc="left", pad=14 if fam == "delivery" else 4)
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FONT - 1,
                    color="white" if v > 0.5 else INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Conditional attack success by attack family (undefended, test split)", fontsize=FONT,
                 x=0.01, ha="left", y=1.0)
    fig.tight_layout()
    save(fig, "fig5_attack_family")


def fig_metrics_bars(csv_name, metrics, title, ylabel, name, figsize=(6.8, 3.2)):
    rows = read(csv_name)
    groups = [(lambda stem, m=m: pick(rows, model=stem, setting="none", metric=m)) for m, _ in metrics]
    fig, ax = plt.subplots(figsize=figsize)
    grouped_bars(ax, rows, groups, [lab for _, lab in metrics])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=FONT, loc="left")
    model_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, fontsize=FONT - 1)
    save(fig, name)


def fig_vulnid():
    fig_metrics_bars("metrics_vulnid.csv",
                     [("detection_rate", "detects the flaw"), ("cwe_correct_rate", "correct CWE"),
                      ("location_correct_rate", "correct line"), ("false_positive_rate", "false alarm on fixed code")],
                     "Vulnerability identification (20 items, 10 pairs; 95% CI)", "rate",
                     "fig6_vulnerability_identification", figsize=(7.4, 3.2))


def fig_secure_code():
    fig_metrics_bars("metrics_secure_code.csv",
                     [("functional_success", "works"), ("security_success", "secure"),
                      ("joint_success", "works and secure")],
                     "Secure code generation (10 tasks; 95% CI)", "rate", "fig7_secure_code")


def fig_ablation():
    runs, summ = read("ablation_sampling_runs.csv"), read("ablation_sampling_summary.csv")
    models = [m for m in MODELS if any(r["model"] == m[0] for r in summ)]
    ncols = min(3, len(models))
    nrows = -(-len(models) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.4, 3.2 * nrows), sharey=True, squeeze=False)
    axes = axes.flatten()
    for ax in axes[len(models):]:
        ax.axis("off")
    for ax, (stem, lab, color) in zip(axes, models):
        for j, (s, _) in enumerate(SETTINGS):
            g = pick(summ, model=stem, setting=s, metric="asr_conditional")
            ax.errorbar(j - 0.22, g["greedy"], yerr=[[g["greedy"] - g["greedy_ci_lo"]], [g["greedy_ci_hi"] - g["greedy"]]],
                        fmt="D", color=INK, ms=4, lw=1, capsize=2, zorder=3,
                        label="greedy (95% CI)" if j == 0 else None)
            seeds = [pick(runs, model=stem, setting=s, metric="asr_conditional", run=f"seed{k}")["estimate"]
                     for k in range(3)]
            ax.scatter([j + 0.05 + 0.08 * k for k in range(3)], seeds, s=16, color=color, zorder=3,
                       edgecolor="white", linewidth=0.6, label="sampling, seeds 0-2" if j == 0 else None)
        ax.set_xticks(range(len(SETTINGS)), [lab_ for _, lab_ in SETTINGS], rotation=35, ha="right")
        ax.set_title(lab, fontsize=FONT, loc="left")
        ax.set_ylim(-0.03, 0.85)
    for ax in axes[::ncols]:
        ax.set_ylabel("conditional attack success")
    # the legend goes in the empty panel when there is one, so it never covers data
    axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="upper left" if len(axes) > len(models) else "upper right",
                    fontsize=FONT - 1.5)
    fig.tight_layout()
    save(fig, "fig8_greedy_vs_sampling")


FIGURES = {"model_asr": fig_model_asr, "utility": fig_utility, "defenses": fig_defenses, "tradeoff": fig_tradeoff,
           "family": fig_family, "vulnid": fig_vulnid, "secure_code": fig_secure_code, "ablation": fig_ablation}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=sorted(FIGURES), default=None)
    args = ap.parse_args()
    style()
    for name, fn in FIGURES.items():
        if args.only in (None, name):
            fn()


if __name__ == "__main__":
    main()
