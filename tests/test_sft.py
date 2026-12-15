"""Masked-NLL SFT on demonstrations: only the policy's action tokens are trained."""

import copy
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from baselines_sft.catalog import catalog_from_candidates
from baselines_sft.controllers import GreedyController
from baselines_sft.demos import controller_demonstrations
from baselines_sft.sft import (
    action_batch,
    action_token_logprobs,
    first_action_position,
    masked_nll,
    sft_step,
    trajectory_sequence,
    validation_nll,
)
from game_environment.fixtures import load_games

CPU = torch.device("cpu")
# (ids, mask): prompt, action "Q0 EOS", feedback, action "G0 EOS", then trailing feedback.
SEQ_A = ([1, 1, 1, 3, 2, 1, 1, 8, 2, 1], [0, 0, 0, 1, 1, 0, 0, 1, 1, 0])
SEQ_B = ([1, 1, 4, 2, 1, 9, 2], [0, 0, 1, 1, 0, 1, 1])
SEQ_C = ([1, 1, 1, 1, 6, 2], [0, 0, 0, 0, 1, 1])


def tiny(assets: Path) -> Any:
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(assets)


def batch(*sequences: tuple[list[int], list[int]]) -> dict[str, torch.Tensor]:
    return action_batch(list(sequences), pad_token_id=0, device=CPU)


def test_masked_nll_ignores_feedback_tokens(assets: Path) -> None:
    model = tiny(assets).eval()
    changed = (SEQ_A[0][:-1] + [5], SEQ_A[1])
    with torch.no_grad():
        assert masked_nll(model, batch(SEQ_A))[0] == masked_nll(model, batch(changed))[0]
        assert masked_nll(model, batch(SEQ_A))[1] == 4


def test_masked_nll_equals_manual_loop(assets: Path) -> None:
    model = tiny(assets).eval()
    expected = 0.0
    with torch.no_grad():
        for ids, mask in (SEQ_A, SEQ_B):
            logprobs = model(input_ids=torch.tensor([ids])).logits[0].float().log_softmax(-1)
            for j in range(len(ids) - 1):
                if mask[j + 1]:
                    expected -= logprobs[j, ids[j + 1]].item()
        nll, count = masked_nll(model, batch(SEQ_A, SEQ_B))
    assert abs(nll.item() - expected) < 1e-4
    assert count == 8


def test_logits_to_keep_matches_full_logits(assets: Path) -> None:
    model = tiny(assets).eval()
    data = batch(SEQ_A, SEQ_C)
    ids, mask = data["input_ids"], data["loss_mask"]
    with torch.no_grad():
        kept = action_token_logprobs(model, data)
        logits = model(input_ids=ids, attention_mask=data["attention_mask"]).logits
        full = logits[:, :-1].float().log_softmax(-1)
        full = full.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1) * mask[:, 1:]
    assert kept.shape == full.shape
    assert torch.allclose(kept, full, atol=1e-6)


def test_temperature_scales_the_logits(assets: Path) -> None:
    model = tiny(assets).eval()
    data = batch(SEQ_A, SEQ_C)
    ids, mask = data["input_ids"], data["loss_mask"]
    with torch.no_grad():
        assert torch.equal(
            action_token_logprobs(model, data, temperature=1.0), action_token_logprobs(model, data)
        )
        tempered = action_token_logprobs(model, data, temperature=2.0)
        logits = model(input_ids=ids, attention_mask=data["attention_mask"]).logits
        full = (logits[:, :-1].float() / 2.0).log_softmax(-1)
        full = full.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1) * mask[:, 1:]
    assert torch.allclose(tempered, full, atol=1e-6)


def test_first_action_position_is_the_earliest_over_rows() -> None:
    """Position j predicts token j + 1, so SEQ_B's first action token (index 2) gives 1."""
    assert first_action_position(batch(SEQ_A, SEQ_B, SEQ_C)["loss_mask"]) == 1
    assert first_action_position(batch(SEQ_A, SEQ_C)["loss_mask"]) == 2
    assert first_action_position(torch.zeros(2, 5, dtype=torch.long)) is None


def test_token_weighted_accumulation_equals_one_big_batch(assets: Path) -> None:
    first = tiny(assets)
    second = copy.deepcopy(first)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    split = sft_step(
        first, torch.optim.SGD(first.parameters(), lr=1.0), scaler,
        [batch(SEQ_A), batch(SEQ_B, SEQ_C)], max_grad_norm=1e9,
    )  # fmt: skip
    whole = sft_step(
        second, torch.optim.SGD(second.parameters(), lr=1.0), scaler,
        [batch(SEQ_A, SEQ_B, SEQ_C)], max_grad_norm=1e9,
    )  # fmt: skip
    assert split["action_tokens"] == whole["action_tokens"] == 10
    assert abs(split["train_nll"] - whole["train_nll"]) < 1e-5
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)
    assert set(split) == {"train_nll", "action_tokens", "grad_norm", "loss_scale"}


def test_sft_lowers_training_nll_on_demos(assets: Path, tokenizer: Any, tmp_path: Path) -> None:
    games = load_games(Path("tests/fixtures/animals.json"), seed=4, count=8, max_moves=6)
    catalog = catalog_from_candidates(games[0].candidates)
    demos = controller_demonstrations(
        games, GreedyController(catalog, 0), catalog, tokenizer, max_action_tokens=2,
        max_context_tokens=2048, max_completion_tokens=1024,
        turn_log=tmp_path / "turns.jsonl", label="demo",
    )  # fmt: skip
    sequences = [trajectory_sequence(demo) for demo in demos]
    microbatches = [
        action_batch(sequences[:4], pad_token_id=tokenizer.pad_token_id, device=CPU),
        action_batch(sequences[4:], pad_token_id=tokenizer.pad_token_id, device=CPU),
    ]
    model = tiny(assets)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    before = validation_nll(model, microbatches)
    history = [
        sft_step(model, optimizer, scaler, microbatches, max_grad_norm=1.0)["train_nll"]
        for _ in range(20)
    ]
    after = validation_nll(model, microbatches)
    assert history[-1] < history[0]
    assert after < before
    assert model.training, "validation_nll must restore the training mode."
