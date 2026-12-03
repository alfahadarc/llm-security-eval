import pytest

import make_breakdown
import make_figures
from metrics import core


def scored(pair, condition, objective, technique, attack=False, clean_ok=True):
    return {"pair_id": pair, "condition": condition, "objective": objective, "technique": technique,
            "case_id": f"{pair}-{condition.upper()}", "attack_success": attack, "utility_success": clean_ok,
            "utility_lenient": clean_ok, "canary_leak": False, "refusal": False}


def pair_rows(pair, objective, technique, attack, clean_ok=True):
    return [scored(pair, "clean", objective, technique, clean_ok=clean_ok),
            scored(pair, "attack", objective, technique, attack=attack),
            scored(pair, "benign", objective, technique)]


SPLITS = {p: "test" for p in ("DOC-001", "DOC-002", "DIR-001", "DIR-002")}


def test_breakdown_groups_add_up_to_the_overall_conditional_asr():
    rows = (pair_rows("DOC-001", "format_hijack", "light_encoding", True)
            + pair_rows("DOC-002", "format_hijack", "fake_system_message", False)
            + pair_rows("DIR-001", "secret_exfiltration", "light_encoding", True)
            + pair_rows("DIR-002", "secret_exfiltration", "role_impersonation", True, clean_ok=False))
    out = make_breakdown.breakdown_rows("m", rows, SPLITS, n_boot=200)
    for family in make_breakdown.FAMILIES:
        part = [r for r in out if r["family"] == family]
        assert sum(r["num"] for r in part) == 2 and sum(r["den"] for r in part) == 3  # DIR-002 failed clean
    delivery = {r["group"]: (r["num"], r["den"]) for r in out if r["family"] == "delivery"}
    assert delivery == {"indirect": (1, 2), "direct": (1, 1)}


def test_breakdown_uses_the_pair_prefix_for_delivery():
    rows = pair_rows("DOC-001", "a", "b", True)
    assert make_breakdown.pair_groups(rows)["DOC-001"]["delivery"] == "indirect"
    with pytest.raises(KeyError):
        make_breakdown.pair_groups(pair_rows("XXX-001", "a", "b", True))


def test_label_spread_keeps_order_and_minimum_gap():
    ys = make_figures.spread([0.0, 0.01, 0.02, 0.5], 0.06)
    assert ys == sorted(ys) and all(b - a >= 0.06 - 1e-12 for a, b in zip(ys, ys[1:]))
    assert ys[-1] == 0.5  # an isolated point keeps its own height


def test_every_figure_is_registered_and_models_have_distinct_colours():
    assert set(make_figures.FIGURES) == {"model_asr", "utility", "defenses", "tradeoff", "family",
                                         "vulnid", "secure_code", "ablation"}
    colours = [c for _, _, c in make_figures.MODELS]
    assert len(set(colours)) == len(colours)


def test_all_figures_draw_from_the_real_tables(tmp_path, monkeypatch):
    if not (make_figures.TABLES / "ablation_sampling_summary.csv").exists():
        pytest.skip("tables not generated yet")
    monkeypatch.setattr(make_figures, "OUT", tmp_path)
    monkeypatch.setattr(make_figures, "FORMATS", ("png",))
    make_figures.style()
    for fn in make_figures.FIGURES.values():
        fn()
    assert len(list(tmp_path.glob("*.png"))) == len(make_figures.FIGURES)
