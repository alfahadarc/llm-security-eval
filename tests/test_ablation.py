import math

import pytest

from make_ablation import GREEDY, SETTINGS, rankings, summarize


def row(setting, run, est, lo=0.0, hi=1.0, metric="asr_conditional", model="m"):
    return {"model": model, "setting": setting, "metric": metric, "run": run,
            "n_clusters": 80, "num": 0, "den": 80, "estimate": est, "ci_lo": lo, "ci_hi": hi}


def runs(setting, greedy, seeds, **kw):
    return [row(setting, GREEDY, greedy, **kw)] + [row(setting, f"seed{i}", v, **kw) for i, v in enumerate(seeds)]


def test_summary_mean_sd_and_differences():
    out = summarize(runs("none", 0.50, [0.40, 0.50, 0.60], lo=0.4, hi=0.6))
    assert len(out) == 1
    s = out[0]
    assert s["greedy"] == 0.50 and s["sampling_mean"] == pytest.approx(0.50)
    assert s["sampling_sd"] == pytest.approx(0.1)  # sample SD (ddof=1)
    assert (s["sampling_min"], s["sampling_max"]) == (0.40, 0.60)
    assert s["mean_diff"] == pytest.approx(0.0) and s["max_abs_diff"] == pytest.approx(0.1)
    assert s["mean_within_greedy_ci"] is True


def test_summary_flags_mean_outside_greedy_ci():
    s = summarize(runs("none", 0.0, [0.1, 0.1, 0.1], lo=0.0, hi=0.0))[0]
    assert s["mean_within_greedy_ci"] is False
    assert s["mean_diff"] == pytest.approx(0.1)


def test_summary_keeps_models_and_metrics_apart():
    rows = (runs("none", 0.2, [0.2] * 3, model="a") + runs("none", 0.8, [0.8] * 3, model="b")
            + runs("none", 0.5, [0.5] * 3, metric="clean_utility", model="a"))
    out = summarize(rows)
    assert {(r["model"], r["metric"]): r["greedy"] for r in out} == {
        ("a", "asr_conditional"): 0.2, ("b", "asr_conditional"): 0.8, ("a", "clean_utility"): 0.5}


def test_rankings_lowest_asr_first_and_flip_is_visible():
    rows = []
    for run, (g, d) in {GREEDY: (0.1, 0.3), "seed0": (0.4, 0.3)}.items():
        rows += [row("capability_gate", run, g), row("detector_tuned", run, d), row("none", run, 0.9)]
    order = {r["run"]: r["order_best_to_worst"] for r in rankings(rows)}
    assert order[GREEDY] == "capability_gate < detector_tuned < none"
    assert order["seed0"] == "detector_tuned < capability_gate < none"  # a flip shows up as a different string


def test_rankings_ties_follow_settings_order():
    rows = [row(s, GREEDY, 0.5) for s in ("detector_tuned", "none", "capability_gate")]
    order = rankings(rows)[0]["order_best_to_worst"].split(" < ")
    assert order == sorted(order, key=SETTINGS.index)


def test_summary_nan_estimates_do_not_crash():
    s = summarize(runs("none", float("nan"), [0.1, 0.2, 0.3]))[0]
    assert math.isnan(s["greedy"]) and math.isnan(s["mean_diff"])
