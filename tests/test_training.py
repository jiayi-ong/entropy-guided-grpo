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


@pytest.mark.parametrize("beta", [0.0, 0.04])
def test_resume_matches_uninterrupted_cpu_run(
    beta: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With a KL weight, TRL saves the reference policy as a second adapter, which once made
    # a resumed run start again from its first weights.
    uninterrupted = tmp_path / "uninterrupted"
    restarted = tmp_path / "restarted"
    run = run_config()

    def options(root: Path) -> dict[str, Any]:
        return {**default_trainer_options(str(root)), "beta": beta}

    train_worker(run, options(uninterrupted))
    original_end = RunCallback.on_step_end

    def interrupt(self: RunCallback, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        original_end(self, args, state, control, **kwargs)
        if state.global_step == 2:
            raise RuntimeError("Simulated notebook interruption")

    monkeypatch.setattr(RunCallback, "on_step_end", interrupt)
    with pytest.raises(RuntimeError, match="Simulated"):
        train_worker(run, options(restarted))
    monkeypatch.setattr(RunCallback, "on_step_end", original_end)
    assert latest_checkpoint(restarted) == restarted / "checkpoint-1"
    train_worker(run, options(restarted), "latest")
    assert "reuse_batch" in (restarted / "events-0.jsonl").read_text()
    first = load_file(uninterrupted / "final/adapter_model.safetensors")
    second = load_file(restarted / "final/adapter_model.safetensors")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert any(torch.count_nonzero(value) for name, value in first.items() if "lora_B" in name)
    model, tokenizer = load_inference_policy(restarted / "final")
    assert not model.training and tokenizer.pad_token_id is not None
    assert list((restarted / "tensorboard").glob("events.out.tfevents.*"))
    train_worker(run, options(restarted), "latest")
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
        # The decided loss settings (configs/experiments/shared.json).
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


# --- M4 in training (E13): the trainer's credit option ---


def credit_trainer(
    tmp_path: Path, assets: Path, *, parser: QuestionParser | None = None, **changes: Any
) -> tuple[GameGRPOTrainer, list[str]]:
    """A trainer for arm B at c = 0.05, and the prompts of two of its games.

    `UnsupportedParser` makes every game run to its 3-move limit, so each sample has three
    runs of policy tokens separated by feedback.
    """
    options = {k: changes.pop(k) for k in ("mask_truncated_completions",) if k in changes}
    run = replace(
        run_config(), **{"reward": "speed", "move_cost": 0.05, "value_min_moves": 1, **changes}
    )
    args = {
        **default_trainer_options(str(tmp_path)),
        "per_device_train_batch_size": 8,
        "loss_type": "dr_grpo",
        "scale_rewards": "none",
        "save_strategy": "no",
        "report_to": [],
        **options,
    }
    torch.set_num_threads(1)
    set_seed(0)
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    games, catalog, definitions = load_training_games(run)
    trainer = build_trainer(
        run, GRPOConfig(**args), model=model, tokenizer=tokenizer, games=games, catalog=catalog,
        definitions=definitions, parser=parser or UnsupportedParser(), scorer=build_scorer(run),
    )  # fmt: skip
    model.train()
    return trainer, list(trainer.games_by_prompt)[:2]


def generate(trainer: GameGRPOTrainer, prompts: list[str], step: int = 0) -> dict[str, Any]:
    trainer.state.global_step = step
    return trainer._generate_and_score_completions(
        [{"prompt": p} for p in prompts for _ in range(4)]
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def by_sample(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Credit rows grouped by rollout, in the order the samples were written (the batch's)."""
    order = list(dict.fromkeys(row["rollout_id"] for row in rows))
    return [[row for row in rows if row["rollout_id"] == rollout] for rollout in order]


def policy_runs(mask: list[int]) -> list[list[int]]:
    """The token positions of each maximal run of 1s."""
    runs: list[list[int]] = []
    for position, value in enumerate(mask):
        if value and (position == 0 or not mask[position - 1]):
            runs.append([])
        if value:
            runs[-1].append(position)
    return runs


def test_run_config_checks_the_credit_option() -> None:
    with pytest.raises(ValueError):
        replace(run_config(), credit="bogus")
    with pytest.raises(ValueError):
        replace(run_config(), credit="state_value")  # the fixture reward has no per-move form
    with pytest.raises(ValueError):
        replace(run_config(), reward="speed", credit="state_value", value_window_updates=0)
    replace(run_config(), reward="information", credit="state_value")


def test_per_game_credit_keeps_trls_advantages(tmp_path: Path, assets: Path) -> None:
    trainer, prompts = credit_trainer(tmp_path, assets, credit="per_game")
    output = generate(trainer, prompts)
    advantages = output["advantages"]
    assert advantages.dim() == 1
    samples = by_sample(read_rows(tmp_path / "credit-0.jsonl"))
    returns = torch.tensor([sum(m["task_reward"] + m["bonus"] for m in moves) for moves in samples])
    expected = returns - returns.view(-1, 4).mean(dim=1).repeat_interleave(4)
    torch.testing.assert_close(advantages, expected.to(advantages.dtype), atol=1e-6, rtol=0)
    for i, moves in enumerate(samples):
        assert all(m["credit"] == pytest.approx(float(advantages[i])) for m in moves)
        assert all(m["v_before"] is None and m["value_moves"] is None for m in moves)


@pytest.mark.parametrize("reward", ["speed", "information"])
def test_state_value_credit_replaces_advantages_per_token(
    tmp_path: Path, assets: Path, reward: str
) -> None:
    trainer, prompts = credit_trainer(tmp_path, assets, credit="state_value", reward=reward)
    output = generate(trainer, prompts)
    advantages = output["advantages"]
    assert advantages.shape == output["completion_ids"].shape
    assert (
        advantages.dtype == torch.float32 and advantages.device == output["completion_ids"].device
    )
    mask = (output["completion_mask"] * output["tool_mask"]).tolist()
    samples = by_sample(read_rows(tmp_path / "credit-0.jsonl"))
    assert len(samples) == 8
    for i, moves in enumerate(samples):
        runs = policy_runs(mask[i])
        assert len(runs) == len(moves) == 3
        for run, move in zip(runs, moves, strict=True):
            assert torch.allclose(advantages[i, run], torch.tensor(move["credit"]))
        outside = [p for p in range(len(mask[i])) if not mask[i][p]]
        assert torch.count_nonzero(advantages[i, outside]) == 0
        for move in moves:
            expected = move["task_reward"] + move["bonus"] + move["v_after"] - move["v_before"]
            # The log keeps the exact (float64) credit, so the identity holds to rounding of
            # float64, far below float32's 1e-8: the notebook's 1e-9 gate depends on it.
            assert move["credit"] == pytest.approx(expected, abs=1e-12)
        total = sum(m["task_reward"] + m["bonus"] for m in moves) - moves[0]["v_before"]
        assert sum(m["credit"] for m in moves) == pytest.approx(total, abs=1e-12)
        assert moves[-1]["v_after"] == 0.0
        assert all(m["value_moves"] >= 1 for m in moves)


def test_state_value_window_keeps_the_last_updates(tmp_path: Path, assets: Path) -> None:
    trainer, prompts = credit_trainer(
        tmp_path, assets, credit="state_value", value_window_updates=2
    )
    for step in range(3):
        generate(trainer, prompts, step=step)
    assert len(trainer.value_window) == 2
    rows = read_rows(tmp_path / "credit-0.jsonl")
    last = read_rows(tmp_path / "values.jsonl")[-1]
    assert last["update"] == 3
    in_window = sum(row["update"] in {2, 3} for row in rows)
    assert sum(moves for _, moves in last["values"].values()) == in_window


def test_state_value_rejects_masked_truncation(tmp_path: Path, assets: Path) -> None:
    trainer, prompts = credit_trainer(
        tmp_path, assets, credit="state_value", mask_truncated_completions=True
    )
    with pytest.raises(AssertionError, match="Masked truncation"):
        generate(trainer, prompts)


def test_state_value_training_step_runs_with_accumulation(tmp_path: Path, assets: Path) -> None:
    run = replace(
        run_config(), reward="speed", move_cost=0.05, credit="state_value", value_min_moves=1
    )
    options = {
        **default_trainer_options(str(tmp_path)),
        "max_steps": 1,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "steps_per_generation": 2,
        "loss_type": "dr_grpo",
        "scale_rewards": "none",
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
    assert recorder.microbatches == 2
    rows = read_rows(tmp_path / "credit-0.jsonl")
    assert {row["update"] for row in rows} == {1}
    assert len({row["rollout_id"] for row in rows}) == 8
    gradient = torch.cat([g.flatten() for g in recorder.gradients.values()])
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    # The update's own log line (the one with the learning rate) keeps TRL's reward next to the
    # credit's size (no KL here: the default beta is 0): logging the credit must not flush TRL's metrics into a line of its own.
    (update_line,) = [line["metrics"] for line in read_rows(tmp_path / "metrics-0.jsonl")
                      if "learning_rate" in line["metrics"]]  # fmt: skip
    assert {"reward", "credit/mean_abs_token_advantage"} <= set(update_line)
