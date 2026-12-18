"""Real CPU GRPO tests, including native loss masking and interrupted resume."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig

from contracts import GameSpec, Observation, ParseResult, RewardBreakdown
from integration.artifacts import latest_checkpoint
from parser.base import QuestionParser
from reward_design.rewards import FixtureReward
from rl_pipeline.config import RunConfig
from rl_pipeline.models import load_inference_policy, load_training_policy
from rl_pipeline.rollout import check_token_limits, public_prompt
from rl_pipeline.train import (
    build_parser,
    build_scorer,
    build_trainer,
    default_trainer_options,
    load_training_games,
    train_worker,
    validate_options,
)
from rl_pipeline.trainer import GameGRPOTrainer, RunCallback


def run_config() -> RunConfig:
    return RunConfig(dataset_path=str(Path(__file__).parent / "fixtures/animals.json"), max_moves=3)


class UnsupportedParser(QuestionParser):
    """Treat every action as unsupported, so each game runs to the move limit.

    The tiny vocabulary is mostly G tokens, and a guess ends the game, so with the real
    parser most rollouts would end after one action and receive no environment tokens.
    """

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        return [ParseResult("unsupported") for _ in texts]


@pytest.mark.parametrize("show_remaining", [False, True])
def test_native_grpo_masks_environment_tokens(
    tmp_path: Path,
    assets: Path,
    game: GameSpec,
    monkeypatch: pytest.MonkeyPatch,
    show_remaining: bool,
) -> None:
    torch.set_num_threads(1)
    run = replace(run_config(), max_moves=3, show_remaining=show_remaining)
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    options = default_trainer_options(str(tmp_path))
    if show_remaining:
        # Two feedback turns that each list all 32 fixture candidates need more room.
        options["max_completion_length"] = 256
    prompt = public_prompt(game)
    trainer = GameGRPOTrainer(
        games_by_prompt={prompt: game},
        parser=UnsupportedParser(),
        scorer=FixtureReward(),
        run=run,
        model=model,
        processing_class=tokenizer,
        args=GRPOConfig(**options),
        train_dataset=Dataset.from_dict({"prompt": [prompt]}),
    )
    model.train()
    # The native training loop sets this before calling compute_loss.
    trainer.current_gradient_accumulation_steps = 1
    batch = trainer._generate_and_score_completions([{"prompt": prompt} for _ in range(4)])
    mask = batch["completion_mask"] * batch["tool_mask"]
    assert (mask == 0).any() and (mask == 1).any()
    # Candidate labels reach the environment's tokens only through the shown list, and
    # those tokens are never trained.
    g_ids = torch.tensor([tokenizer.convert_tokens_to_ids(f"G{i}") for i in range(32)])
    environment_tokens = batch["completion_ids"][batch["tool_mask"] == 0]
    assert bool(torch.isin(environment_tokens, g_ids).any()) == show_remaining
    # TRL must not end a completion at its first <|im_end|>: the transcript has one after
    # every non-final move, and every token up to the last of them keeps completion_mask 1.
    is_eos = batch["completion_ids"] == tokenizer.eos_token_id
    assert is_eos.sum(1).min() >= 2
    width = is_eos.shape[1]
    last_eos = width - 1 - is_eos.flip(1).int().argmax(1)
    up_to_last_eos = torch.arange(width)[None, :] <= last_eos[:, None]
    assert (batch["completion_mask"][up_to_last_eos] == 1).all()
    assert torch.isfinite(batch["advantages"]).all()
    assert batch["advantages"].abs().sum() > 0
    with torch.no_grad():
        recomputed, _ = trainer._get_per_token_logps_and_entropies(
            model,
            torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1),
            torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1),
            batch["completion_ids"].shape[1],
        )
    assert torch.allclose(
        recomputed[mask.bool()],
        batch["sampling_per_token_logps"][mask.bool()],
        atol=1e-5,
    )
    captured: list[torch.Tensor] = []
    original = trainer._get_per_token_logps_and_entropies

    def record(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if result[0].requires_grad:
            result[0].retain_grad()
            captured.append(result[0])
        return result

    monkeypatch.setattr(trainer, "_get_per_token_logps_and_entropies", record)
    loss = trainer.compute_loss(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert captured[0].grad is not None
    assert torch.count_nonzero(captured[0].grad[mask == 0]) == 0
    assert torch.count_nonzero(captured[0].grad[mask == 1]) > 0
    # Equal-return groups also pass through native advantage calculation.
    monkeypatch.setattr(trainer.scorer, "score", lambda trace, game: RewardBreakdown({"zero": 0.0}))
    trainer.state.global_step = 1
    equal = trainer._generate_and_score_completions([{"prompt": prompt} for _ in range(4)])
    assert torch.isfinite(equal["advantages"]).all()
    assert torch.count_nonzero(equal["advantages"]) == 0


def test_resume_matches_uninterrupted_cpu_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uninterrupted = tmp_path / "uninterrupted"
    restarted = tmp_path / "restarted"
    run = run_config()
    train_worker(run, default_trainer_options(str(uninterrupted)))
    original_end = RunCallback.on_step_end

    def interrupt(self: RunCallback, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        original_end(self, args, state, control, **kwargs)
        if state.global_step == 2:
            raise RuntimeError("Simulated notebook interruption")

    monkeypatch.setattr(RunCallback, "on_step_end", interrupt)
    with pytest.raises(RuntimeError, match="Simulated"):
        train_worker(run, default_trainer_options(str(restarted)))
    monkeypatch.setattr(RunCallback, "on_step_end", original_end)
    assert latest_checkpoint(restarted) == restarted / "checkpoint-1"
    train_worker(run, default_trainer_options(str(restarted)), "latest")
    assert "reuse_batch" in (restarted / "events-0.jsonl").read_text()
    first = load_file(uninterrupted / "final/adapter_model.safetensors")
    second = load_file(restarted / "final/adapter_model.safetensors")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert any(torch.count_nonzero(value) for name, value in first.items() if "lora_B" in name)
    model, tokenizer = load_inference_policy(restarted / "final")
    assert not model.training and tokenizer.pad_token_id is not None
    assert list((restarted / "tensorboard").glob("events.out.tfevents.*"))
    train_worker(run, default_trainer_options(str(restarted)), "latest")
    assert latest_checkpoint(restarted) == restarted / "checkpoint-2"


def test_incomplete_checkpoint_is_ignored(tmp_path: Path) -> None:
    from integration.artifacts import mark_checkpoint, write_json

    good = tmp_path / "checkpoint-1"
    write_json(good / "state.json", {"step": 1})
    mark_checkpoint(good)
    write_json(tmp_path / "checkpoint-2/state.json", {"step": 2})
    assert latest_checkpoint(tmp_path) == good
    write_json(good / "state.json", {"step": 99})
    assert latest_checkpoint(tmp_path) is None


def test_backup_has_verified_checkpoint_and_private_metadata(tmp_path: Path) -> None:
    backup = tmp_path / "durable"
    root = tmp_path / "local"
    run = replace(run_config(), backup_dir=str(backup))
    train_worker(run, default_trainer_options(str(root)))
    assert latest_checkpoint(backup) is not None
    assert json.loads((backup / "run.json").read_text())["world_size"] == 1
    from rl_pipeline.profiling import summarize_run

    summary = summarize_run(root, warmup_updates=1)
    assert summary["measured_updates"] == 1
    assert summary["action_tokens_per_second"] > 0
    metrics_text = (root / "metrics-0.jsonl").read_text()
    assert '"loss"' in metrics_text and '"grad_norm"' in metrics_text
    assert '"tokens/completion"' in metrics_text


def test_gradient_accumulation_keeps_complete_groups(tmp_path: Path) -> None:
    options = default_trainer_options(str(tmp_path))
    options.update(max_steps=1, gradient_accumulation_steps=2)
    train_worker(run_config(), options)
    records = list((tmp_path / "batches/step-00000000/rank-0").glob("*.json"))
    assert len(records) == 8
    groups: dict[str, set[str]] = {}
    for path in records:
        trace = json.loads(path.read_text())["trajectory"]
        groups.setdefault(trace["group_id"], set()).add(trace["game_id"])
    assert len(groups) == 2 and all(len(ids) == 1 for ids in groups.values())


class GradientRecorder(TrainerCallback):
    """Copy the trainable gradients just before the optimizer step, and count microbatches."""

    def __init__(self) -> None:
        self.gradients: dict[str, torch.Tensor] = {}
        self.microbatches = 0

    def on_substep_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.microbatches += 1  # every microbatch of an update but the last

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.microbatches += 1  # the last microbatch
        self.gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in kwargs["model"].named_parameters()
            if parameter.requires_grad
        }


def one_update(
    tmp_path: Path, assets: Path, microbatch: int, accumulation: int
) -> GradientRecorder:
    """One real GRPO update with the decided loss, through the notebooks' trainer path."""
    run = run_config()
    options = {
        **default_trainer_options(str(tmp_path)),
        "max_steps": 1,
        "per_device_train_batch_size": microbatch,
        "gradient_accumulation_steps": accumulation,
        "steps_per_generation": accumulation,
        # The decided loss settings (configs/explore/shared.json).
        "loss_type": "dr_grpo",
        "scale_rewards": "none",
        "beta": 0.04,
        # Clipping runs before the gradients are read: switched off so that a scale
        # difference between the two settings cannot hide behind it.
        "max_grad_norm": 0.0,
        "save_strategy": "no",
        "report_to": [],
    }
    validate_options(options)
    torch.set_num_threads(1)
    set_seed(options["seed"])
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    games, catalog, definitions = load_training_games(run)
    parser = build_parser(run, catalog, definitions, cache_dir=tmp_path / "parser", num_processes=1)
    trainer = build_trainer(
        run, GRPOConfig(**options), model=model, tokenizer=tokenizer, games=games,
        catalog=catalog, definitions=definitions, parser=parser, scorer=build_scorer(run),
    )  # fmt: skip
    recorder = GradientRecorder()
    trainer.add_callback(recorder)
    model.train()
    trainer.train()
    return recorder


def test_dr_grpo_update_does_not_depend_on_the_microbatch(tmp_path: Path, assets: Path) -> None:
    """Microbatch 2 x 4 steps gives the same gradient as 4 x 2 steps under dr_grpo.

    dr_grpo divides each microbatch's summed token loss by (its rows x
    max_completion_length) and by the accumulation steps, so the accumulated gradient is
    the sum over all rows / (rows per update x max_completion_length) either way. Both
    settings play the same 8 games (2 groups of 4), seeded alike. Measured on 2026-12-13:
    the two gradients differ by 7e-7 of their norm, while bnpo (each microbatch divided by
    its own token count) differs by 21% on the same games, so the comparison can fail.
    The KL term adds no gradient here (policy = reference at the first update); TRL adds
    it to the per-token loss before the same normalization.
    """
    four = one_update(tmp_path / "four", assets, microbatch=4, accumulation=2)
    two = one_update(tmp_path / "two", assets, microbatch=2, accumulation=4)
    assert (four.microbatches, two.microbatches) == (2, 4)
    assert four.gradients.keys() == two.gradients.keys()
    total = torch.cat([g.flatten() for g in four.gradients.values()])
    assert total.abs().max() > 0, "A zero gradient would make the comparison empty."
    for name, gradient in four.gradients.items():
        torch.testing.assert_close(two.gradients[name], gradient, rtol=1e-4, atol=1e-8)


def test_train_worker_rejects_a_completion_limit_below_the_worst_case(tmp_path: Path) -> None:
    options = default_trainer_options(str(tmp_path))
    options["max_completion_length"] = 8
    with pytest.raises(ValueError, match="completion limit 8"):
        train_worker(run_config(), options)
    assert not (tmp_path / "run.json").exists()


def test_train_worker_checks_and_records_the_shown_candidates(
    tmp_path: Path, tokenizer: Any
) -> None:
    run = replace(run_config(), show_remaining=True)
    games, catalog, _ = load_training_games(run)
    hidden, _ = check_token_limits(
        games, tokenizer, max_action_tokens=run.max_action_tokens, max_context_tokens=10**6,
        max_completion_tokens=10**6, catalog=catalog,
    )  # fmt: skip
    shown, _ = check_token_limits(
        games, tokenizer, max_action_tokens=run.max_action_tokens, max_context_tokens=10**6,
        max_completion_tokens=10**6, catalog=catalog, show_remaining=True,
    )  # fmt: skip
    # The hidden protocol's worst case is too small once the candidates are shown.
    options = {**default_trainer_options(str(tmp_path / "small")), "max_completion_length": hidden}
    with pytest.raises(ValueError, match=f"completion limit {hidden}"):
        train_worker(run, options)
    # Refused before the run writes anything.
    assert not (tmp_path / "small" / "run.json").exists()
    root = tmp_path / "large"
    options = {
        **default_trainer_options(str(root)),
        "max_completion_length": shown,
        "max_steps": 1,
        "save_strategy": "no",
    }
    train_worker(run, options)
    assert json.loads((root / "run.json").read_text())["contract_version"] == (
        "chat-transcript-v2-remaining"
    )
