"""Timing, peak memory and the memory formulas used by E1 and E7."""

from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from rl_pipeline import measure
from rl_pipeline.measure import (
    kv_cache_bytes,
    lora_trainable_parameters,
    peak_memory_gb,
    reset_peak_memory,
    time_call,
)


def test_time_call_runs_warmup_plus_repeats() -> None:
    calls: list[int] = []
    seconds = time_call(lambda: calls.append(1), device=torch.device("cpu"), warmup=2, repeats=3)
    assert len(calls) == 5
    assert len(seconds) == 3
    assert all(value >= 0 for value in seconds)


def test_peak_memory_is_zero_on_cpu() -> None:
    device = torch.device("cpu")
    reset_peak_memory(device)
    assert peak_memory_gb(device) == {"allocated_gb": 0.0, "reserved_gb": 0.0}


def test_reset_peak_memory_releases_cached_memory_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each stage's peak must be its own, not memory still cached from earlier stages.

    On a T4, E1 read a stage that allocated 4 GB as 15 GB reserved, inherited from the stage
    before it. No GPU is needed here: the CUDA calls are recorded in order.
    """
    calls: list[str] = []
    monkeypatch.setattr(measure.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: calls.append("reset"))
    reset_peak_memory(torch.device("cuda"))
    assert calls == ["gc", "empty_cache", "reset"]


def test_kv_cache_formula_matches_real_cache(assets: Path) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets, dtype=torch.float32)
    ids = torch.randint(3, 10, (2, 7))
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).past_key_values
    measured = sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)
    assert measured == kv_cache_bytes(model.config, batch=2, length=7, bytes_per_value=4)


def test_lora_count_matches_peft(assets: Path) -> None:
    base = AutoModelForCausalLM.from_pretrained(assets, dtype=torch.float32)
    expected = lora_trainable_parameters(base, rank=4, targets=["c_attn"])
    adapted = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], fan_in_fan_out=True),
    )
    assert adapted.get_nb_trainable_parameters()[0] == expected
