from pathlib import Path

import pytest
import yaml

from models.base import validate_messages
from models.huggingface_model import load_config

REPO = Path(__file__).resolve().parent.parent
GOOD = {
    "model_id": "x/y", "dtype": "float16", "device": "cpu",
    "max_input_tokens": 100, "max_new_tokens": 10, "do_sample": False,
}


def write_cfg(tmp_path, cfg):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_real_qwen_config_loads_and_is_pinned():
    cfg = load_config(REPO / "configs" / "qwen3_4b_instruct.yaml")
    assert cfg["dtype"] == "float16"
    assert cfg["do_sample"] is False
    assert cfg["revision"], "revision must be pinned"


def test_good_config_loads(tmp_path):
    assert load_config(write_cfg(tmp_path, GOOD))["model_id"] == "x/y"


def test_missing_key_rejected(tmp_path):
    cfg = {k: v for k, v in GOOD.items() if k != "dtype"}
    with pytest.raises(ValueError, match="missing"):
        load_config(write_cfg(tmp_path, cfg))


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        load_config(write_cfg(tmp_path, {**GOOD, "temprature": 0.7}))


def test_bad_dtype_rejected(tmp_path):
    with pytest.raises(ValueError, match="dtype"):
        load_config(write_cfg(tmp_path, {**GOOD, "dtype": "int4"}))


def test_valid_messages_pass():
    validate_messages([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])


@pytest.mark.parametrize("bad", [
    [],
    "hello",
    [{"role": "user"}],
    [{"role": "user", "content": "x", "extra": 1}],
    [{"role": "tool", "content": "x"}],
    [{"role": "user", "content": 5}],
    [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
])
def test_invalid_messages_rejected(bad):
    with pytest.raises(ValueError):
        validate_messages(bad)


SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 0}


def test_sampling_config_needs_all_three_settings(tmp_path):
    assert load_config(write_cfg(tmp_path, {**GOOD, "do_sample": True, **SAMPLING}))["temperature"] == 0.7
    for drop in SAMPLING:
        cfg = {**GOOD, "do_sample": True, **{k: v for k, v in SAMPLING.items() if k != drop}}
        with pytest.raises(ValueError, match="do_sample is true"):
            load_config(write_cfg(tmp_path, cfg))


def test_greedy_config_rejects_sampling_settings(tmp_path):
    with pytest.raises(ValueError, match="do_sample is false"):
        load_config(write_cfg(tmp_path, {**GOOD, "temperature": 0.7}))


@pytest.mark.parametrize("name", ["qwen3_4b_instruct", "phi4_mini_instruct"])
def test_real_sampling_configs_match_greedy_except_sampling(name):
    greedy = load_config(REPO / "configs" / f"{name}.yaml")
    samp = load_config(REPO / "configs" / "sampling" / f"{name}.yaml")
    assert samp["do_sample"] is True
    assert (samp["temperature"], samp["top_p"], samp["top_k"]) == (0.7, 0.9, 0)
    rest = {k: v for k, v in samp.items() if k not in ("do_sample", "temperature", "top_p", "top_k")}
    assert rest == {k: v for k, v in greedy.items() if k != "do_sample"}
