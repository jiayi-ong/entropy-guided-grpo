"""One training run of E14: train, measure, save every few updates, and resume after a disconnect.

A run is E12's and E13's: 60 GRPO updates from E3's SFT start, each training game used once, with
greedy play on the dev games as the score. Only the four searched settings, the arm and the seed
change between runs. New here: the run saves itself regularly, and a run continued from a save
gives the same result as one that was never interrupted.
"""

import gc
import json
import math
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import PrinterCallback, TrainerCallback, set_seed
from trl import GRPOConfig

from contracts import GameSpec, Predicate, Trajectory
from experiment_design.search_model import ScoreObservation, fit_model
from experiment_design.search_rules import stop_reason
from experiment_design.search_session import Job, safe_callbacks, search_observations
from experiment_design.search_space import Config, SearchSpace
from integration.artifacts import append_json, is_complete_checkpoint, load_json, write_json
from integration.search_store import RunSpec, SearchStore
from rl_pipeline.config import RunConfig
from rl_pipeline.evaluation import game_summary, play_eval_games
from rl_pipeline.models import CachedTransformersPolicy, load_training_policy
from rl_pipeline.progress import measure_line, update_line
from rl_pipeline.rollout import play_games
from rl_pipeline.telemetry import GpuMonitor, play_speed, run_cost, serving_cost
from rl_pipeline.train import (
    build_parser,
    build_scorer,
    build_trainer,
    default_trainer_options,
    load_training_games,
    validate_options,
)
from rl_pipeline.trainer import MeasureCallback, restore_rng, rng_state

REWARDS = {"B": "speed", "I": "information"}
ENVIRONMENT_FIELDS = ("git_commit", "gpu_name", "packages", "python")
SPEED_FIELDS = ("games_per_second", "action_tokens_per_second", "seconds_per_move_round")
StopRule = Callable[[int, dict[str, float]], str | None]


@dataclass(frozen=True)
class RunContext:
    """What every run of a session shares: settings, games, tokenizer and device."""

    shared: dict[str, Any]
    settings: dict[str, Any]
    project: Path
    train_games: list[GameSpec]
    dev_games: list[GameSpec]
    test_games: list[GameSpec]
    catalog: list[Predicate] | None
    definitions: dict[str, str] | None
    tokenizer: Any
    parser: Any
    start_adapter: str | None
    tiny_assets: Path
    device: torch.device
    dtype: torch.dtype
    environment: dict[str, Any]


def build_context(
    shared: dict[str, Any],
    settings: dict[str, Any],
    *,
    project: Path,
    start_adapter: str | None,
    tiny_assets: Path,
    device: torch.device,
    dtype: torch.dtype,
    environment: dict[str, Any],
) -> RunContext:
    """Load the games and the tokenizer once per session, and check the splits.

    Args:
        shared: configs/explore/shared.json (with the smoke changes in smoke mode).
        settings: configs/explore/search.json (likewise).
        project: The repository's root, where the data paths start.
        start_adapter: E3's SFT adapter; None for the tiny model.
        tiny_assets: The tiny model's folder, used when the model's name is "tiny".
        device: Where to train.
        dtype: The model's number format.
        environment: The session's environment record (integration.runs.start_run).
    """
    training = settings["training"]
    expected = training["updates"] * shared["grpo"]["groups_per_update"]
    assert training["train_games"] == expected, "Each training game is used exactly once."
    default = Config(**settings["default"])

    def load(split: str) -> tuple[list[GameSpec], Any, Any]:
        return load_training_games(
            _run_config(
                shared,
                settings,
                project,
                start_adapter,
                "B",
                default,
                split=split,
                count=training[f"{split}_games"],
                seed=training[f"{split}_game_seed"],
            )
        )

    train_games, catalog, definitions = load("train")
    dev_games, test_games = load("dev")[0], load("test")[0]
    if shared["model"]["name"] != "tiny":  # the smoke fixture has no splits
        train_ids, dev_ids, test_ids = (
            {game.game_id for game in games} for games in (train_games, dev_games, test_games)
        )
        overlap = (train_ids & dev_ids) | (train_ids & test_ids) | (dev_ids & test_ids)
        assert not overlap, "The splits overlap."
    run = _run_config(shared, settings, project, start_adapter, "B", default)
    # The tokenizer comes with a copy of the model, which is dropped at once.
    _, tokenizer = load_training_policy(run, tiny_assets, dtype=dtype)
    parser = build_parser(run, catalog, definitions, cache_dir=tiny_assets, num_processes=1)
    return RunContext(
        shared=shared,
        settings=settings,
        project=project,
        train_games=train_games,
        dev_games=dev_games,
        test_games=test_games,
        catalog=catalog,
        definitions=definitions,
        tokenizer=tokenizer,
        parser=parser,
        start_adapter=start_adapter,
        tiny_assets=tiny_assets,
        device=device,
        dtype=dtype,
        environment=environment,
    )


def run_config(context: RunContext, arm: str, config: Config) -> RunConfig:
    """The project's run settings for one arm at one config, on the training games."""
    return _run_config(
        context.shared, context.settings, context.project, context.start_adapter, arm, config
    )


def _run_config(
    shared: dict[str, Any],
    settings: dict[str, Any],
    project: Path,
    start_adapter: str | None,
    arm: str,
    config: Config,
    *,
    split: str = "train",
    count: int | None = None,
    seed: int | None = None,
) -> RunConfig:
    data, model, training = shared["data"], shared["model"], settings["training"]
    tiny = model["name"] == "tiny"
    if tiny:
        source: dict[str, Any] = {"dataset_path": str(project / "tests/fixtures/animals.json")}
    else:
        source = {
            "dataset_path": str(project / data["games_path"]),
            "profile_audit_path": str(project / data["profile_audit_path"]),
            "split": split,
            "candidate_count": data["candidate_count"],
            "variant": data["variant"],
        }
    return RunConfig(
        **source,
        game_count=training["train_games"] if count is None else count,
        game_seed=training["train_game_seed"] if seed is None else seed,
        max_moves=data["max_moves"],
        model_name=None if tiny else model["name"],
        model_revision=model["revision"],
        max_action_tokens=model["max_action_tokens"],
        max_context_tokens=model["max_context_tokens"],
        reward=REWARDS[arm],
        move_cost=config.move_cost,
        information_weight=settings["test"]["information_weight"],
        information_discount=settings["test"]["information_discount"],
        credit="per_game",
        start_adapter=start_adapter,
        lora_rank=model["lora"]["rank"],
        lora_alpha=model["lora"]["alpha"],
        lora_targets=() if tiny else tuple(model["lora"]["targets"]),
        show_remaining=shared["environment"]["show_remaining"],
        backup_rollouts=False,
    )


def trainer_options(
    context: RunContext, config: Config, seed: int, output_dir: Path
) -> dict[str, Any]:
    """The native GRPO options of one run: E13's, with the searched settings and saving on."""
    grpo, model = context.shared["grpo"], context.shared["model"]
    training = context.settings["training"]
    rows = grpo["group_size"] * grpo["groups_per_update"]
    accumulation = rows // grpo["micro_batch"]
    assert accumulation * grpo["micro_batch"] == rows, "Microbatches must tile the update."
    options = {
        **default_trainer_options(str(output_dir)),
        "max_steps": training["updates"],
        "per_device_train_batch_size": grpo["micro_batch"],
        "gradient_accumulation_steps": accumulation,
        "steps_per_generation": accumulation,
        "num_generations": grpo["group_size"],
        "learning_rate": config.learning_rate,
        "beta": config.beta,
        "temperature": config.temperature,
        "epsilon": grpo["epsilon"],
        "loss_type": grpo["loss_type"],
        "scale_rewards": grpo["scale_rewards"],
        "max_completion_length": model["max_completion_length"],
        "save_strategy": "steps",
        "save_steps": training["checkpoint_every"],
        "save_total_limit": 2,
        "use_cpu": context.device.type == "cpu",
        "fp16": context.device.type == "cuda" and context.dtype == torch.float16,
        "gradient_checkpointing": bool(model["gradient_checkpointing"]),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "seed": seed,
        "data_seed": seed,
    }
    assert options["lr_scheduler_type"] == "constant", "Every update uses the same step size."
    validate_options(options)
    return options


class MeasureAndDecide(MeasureCallback):
    """Measure play at chosen updates, and stop the run if the decision says so."""

    def __init__(
        self,
        at_steps: set[int],
        play: Callable[[Any, int], dict[str, Any]],
        decide: Callable[[int, dict[str, Any]], str | None],
    ) -> None:
        """Args: play: Measures and returns the point. decide: Returns why to stop, or None."""
        super().__init__(at_steps, self._measure)
        self._play = play
        self._decide = decide
        self.reason: str | None = None

    def _measure(self, model: Any, step: int) -> None:
        self.reason = self._decide(step, self._play(model, step))

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        super().on_step_end(args, state, control, **kwargs)
        if self.reason is not None:
            control.should_training_stop = True


class Progress(TrainerCallback):
    """Log the GPU's use every update, and print one line every few updates.

    It acts when the trainer logs an update's loss. By then the run's metrics file holds
    everything about that update, so the line is read back from the file that is kept.
    """

    def __init__(
        self,
        metrics_file: Path,
        monitor: GpuMonitor,
        *,
        every: int,
        show_scores: bool,
        minutes_left: Callable[[int, float], float],
        on_progress: Callable[[int], None],
    ) -> None:
        """Set what to print and whom to tell.

        Args:
            metrics_file: The run's metrics-0.jsonl.
            monitor: Reads the GPU's use.
            every: Print a line after this many updates.
            show_scores: False hides the reward (I-vs-B runs).
            minutes_left: Estimates the time left from the update and the seconds per update.
            on_progress: Told the update with every printed line.
        """
        self.metrics_file = metrics_file
        self.monitor = monitor
        self.every = every
        self.show_scores = show_scores
        self.minutes_left = minutes_left
        self.on_progress = on_progress
        self.printed = 0

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.printed = state.global_step

    def on_log(
        self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        if not logs or "loss" not in logs:
            return
        step = state.global_step
        used = self.monitor.mean_since_last()
        if used is not None:
            row = {"step": step, "metrics": {"resources/gpu_utilization": used}}
            append_json(self.metrics_file, row)
        if step % self.every and step != state.max_steps:
            return
        recent = metric_means(self.metrics_file, self.printed, step)
        self.printed = step
        left = self.minutes_left(step, recent["perf/update_seconds"])
        print(
            update_line(
                step, state.max_steps, recent, minutes_left=left, show_scores=self.show_scores
            ),
            flush=True,
        )
        self.on_progress(step)


class CheckRestored(TrainerCallback):
    """Refuse to continue a run whose policy is not exactly the saved one."""

    def __init__(self, checkpoint: Path) -> None:
        """Args: checkpoint: The save the run continues from."""
        self.checkpoint = checkpoint

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        saved = adapter_weights(self.checkpoint)
        now = get_peft_model_state_dict(kwargs["model"], adapter_name="default")
        if saved.keys() != now.keys() or not all(
            torch.equal(saved[name], now[name].cpu()) for name in saved
        ):
            raise RuntimeError(f"The policy differs from the save in {self.checkpoint}.")


def adapter_weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The trained adapter's weights in a save."""
    weights: dict[str, torch.Tensor] = load_file(checkpoint / "adapter_model.safetensors")
    return weights


def restore_policy(model: Any, checkpoint: Path) -> None:
    """Put the trained adapter back.

    With a KL weight above 0, TRL keeps the reference policy as a second adapter ("ref") and saves
    it in a subfolder of the checkpoint. On resume, transformers then loads only the adapters in
    subfolders, so the policy would silently start again from its first weights.
    """
    set_peft_model_state_dict(model, adapter_weights(checkpoint), adapter_name="default")


class SaveCopy(TrainerCallback):
    """After each native checkpoint, hand over a folder from which the run can continue."""

    def __init__(self, folder: Path, on_checkpoint: Callable[[int, Path], None]) -> None:
        """Args: folder: The run's folder. on_checkpoint: Called with the update and the copy."""
        self.folder = folder
        self.on_checkpoint = on_checkpoint
        self.started = time.monotonic()
        saved = folder / "elapsed.json"
        self.earlier = float(load_json(saved)["seconds"]) if saved.exists() else 0.0

    def elapsed(self) -> float:
        """Seconds this run has taken, the part before the last save included."""
        return self.earlier + time.monotonic() - self.started

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        step = state.global_step
        write_json(self.folder / "elapsed.json", {"seconds": self.elapsed()})
        copy = self.folder.parent / f"{self.folder.name}-save"
        shutil.rmtree(copy, ignore_errors=True)

        def skip(directory: str, names: list[str]) -> set[str]:
            # Older checkpoints and the cached batches are not needed to continue from here.
            in_batches = "batches" in Path(directory).relative_to(self.folder).parts
            return {
                name
                for name in names
                if (name.startswith("checkpoint-") and name != f"checkpoint-{step}")
                or (in_batches and name.endswith(".pt"))
            }

        shutil.copytree(self.folder, copy, ignore=skip)
        self.on_checkpoint(step, copy)
        shutil.rmtree(copy)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file; a missing file has no rows."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def metric_means(path: Path, after: int, until: int) -> dict[str, float]:
    """Each logged metric's mean over the updates after `after`, up to and including `until`."""
    values: dict[str, list[float]] = {}
    for row in read_rows(path):
        if after < row["step"] <= until:
            for name, value in row["metrics"].items():
                if isinstance(value, int | float):
                    values.setdefault(name, []).append(float(value))
    return {name: sum(found) / len(found) for name, found in values.items()}


def play_greedy(
    context: RunContext, model: Any, games: list[GameSpec], folder: Path, label: str
) -> tuple[list[Trajectory], float]:
    """Play each game once, greedily, and time it."""
    limits = context.shared["model"]
    began = time.perf_counter()
    traces = play_eval_games(
        model,
        context.tokenizer,
        games,
        context.parser,
        catalog=context.catalog,
        max_action_tokens=limits["max_action_tokens"],
        max_context_tokens=limits["max_context_tokens"],
        max_completion_tokens=limits["max_completion_length"],
        turn_log=folder / "eval_turns.jsonl",
        batch_size=context.settings["training"]["eval_batch"],
        label=label,
        show_remaining=context.shared["environment"]["show_remaining"],
    )
    return traces, time.perf_counter() - began


def play_sampled(
    context: RunContext, model: Any, temperature: float, folder: Path, label: str
) -> list[Trajectory]:
    """Play each dev game once at the run's training temperature.

    The random generators are put back afterwards, so this cannot change the training games.
    """
    limits = context.shared["model"]
    batch = context.settings["training"]["eval_batch"]
    saved = rng_state()
    set_seed(context.shared["seeds"]["sampling"][0])
    policy = CachedTransformersPolicy(model, context.tokenizer, temperature=temperature)
    traces: list[Trajectory] = []
    try:
        for start in range(0, len(context.dev_games), batch):
            games = context.dev_games[start : start + batch]
            groups = [f"{label}-{game.game_id}" for game in games]
            traces += play_games(
                games,
                policy,
                context.parser,
                context.tokenizer,
                group_ids=groups,
                rollout_ids=[f"{group}-0" for group in groups],
                max_action_tokens=limits["max_action_tokens"],
                max_context_tokens=limits["max_context_tokens"],
                max_completion_tokens=limits["max_completion_length"],
                turn_log=folder / "sampled_turns.jsonl",
                catalog=context.catalog,
                definitions=context.definitions,
                show_remaining=context.shared["environment"]["show_remaining"],
            )
    finally:
        restore_rng(saved)
    return traces


def measure(
    context: RunContext,
    model: Any,
    step: int,
    folder: Path,
    *,
    sampled_at: float | None,
    test_games: bool,
) -> dict[str, Any]:
    """Measure play after an update, save every game, and return the averages.

    Args:
        context: The session's shared inputs.
        model: The policy, in evaluation mode.
        step: The update; it labels the saved rows.
        folder: The run's folder. Games go to games.jsonl and the averages to points.jsonl.
        sampled_at: A temperature to also play the dev games at, or None.
        test_games: Whether to also play the test games.

    Returns:
        dev_M, dev_wins and dev_valid_rate (greedy play), eval_seconds, the greedy dev play's
        speed, and sampled_* and test_* values if asked for.
    """
    traces, seconds = play_greedy(context, model, context.dev_games, folder, f"step-{step}-dev")
    batch = context.settings["training"]["eval_batch"]
    point: dict[str, Any] = {"step": step, **play_speed(traces, seconds, batch)}
    tables = [("dev", "greedy", traces, context.dev_games)]
    if sampled_at is not None:
        began = time.perf_counter()
        traces = play_sampled(context, model, sampled_at, folder, f"step-{step}-sampled")
        seconds += time.perf_counter() - began
        tables.append(("dev", "sampled", traces, context.dev_games))
    if test_games:
        traces, took = play_greedy(context, model, context.test_games, folder, f"step-{step}-test")
        seconds += took
        tables.append(("test", "greedy", traces, context.test_games))
    point["eval_seconds"] = seconds
    for split, decoding, played, games in tables:
        rows = [
            game_summary(trace, game, eos_token_id=context.tokenizer.eos_token_id)
            for trace, game in zip(played, games, strict=True)
        ]
        for row in rows:
            labels = {"step": step, "split": split, "decoding": decoding}
            append_json(folder / "games.jsonl", jsonable({**labels, **row}))
        name = "sampled" if decoding == "sampled" else split
        wins = sum(bool(row["success"]) for row in rows)
        point[f"{name}_M"] = float(np.mean([row["M"] for row in rows]))
        point[f"{name}_wins"] = wins
        point[f"{name}_success"] = wins / len(rows)
        point[f"{name}_valid_rate"] = sum(row["n_valid"] for row in rows) / sum(
            row["n_actions"] for row in rows
        )
        point[f"{name}_early_eig"] = pd.Series([row["early_question_eig"] for row in rows]).mean()
    saved: dict[str, Any] = jsonable(point)
    append_json(folder / "points.jsonl", saved)
    return saved


def train(
    spec: RunSpec,
    context: RunContext,
    folder: Path,
    *,
    resume_step: int | None,
    callbacks: Sequence[TrainerCallback],
) -> Any:
    """Train one run, from its start or from a save, and return the trainer.

    Args:
        spec: The arm, config and seed.
        context: The session's shared inputs.
        folder: The run's folder: new, or restored from a save.
        resume_step: The save's update, or None for a new run.
        callbacks: Added after the trainer's own.
    """
    output = folder / "trainer"
    checkpoint = None
    if resume_step is not None:
        checkpoint = output / f"checkpoint-{resume_step}"
        assert is_complete_checkpoint(checkpoint), f"{checkpoint} is missing or damaged."
    run = run_config(context, spec.arm, spec.config)
    options = trainer_options(context, spec.config, spec.seed, output)
    write_json(folder / "run.json", {"spec": asdict(spec), "run": asdict(run), "trainer": options})
    set_seed(spec.seed)  # the new adapter's start; the trainer seeds sampling and game order
    model, _ = load_training_policy(run, context.tiny_assets, dtype=context.dtype)
    model = model.to(context.device)
    trainer = build_trainer(
        run,
        GRPOConfig(**options),
        model=model,
        tokenizer=context.tokenizer,
        games=context.train_games,
        catalog=context.catalog,
        definitions=context.definitions,
        parser=context.parser,
        scorer=build_scorer(run),
    )
    # The library's own printer would show every logged value, the hidden I-vs-B scores included.
    trainer.remove_callback(PrinterCallback)
    for callback in callbacks:
        trainer.add_callback(callback)
    if checkpoint is not None:
        restore_policy(trainer.model, checkpoint)
        trainer.add_callback(CheckRestored(checkpoint))
    model.train()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    return trainer


def train_one(
    spec: RunSpec,
    context: RunContext,
    folder: Path,
    *,
    resume_step: int | None,
    on_checkpoint: Callable[[int, Path], None],
    on_progress: Callable[[int], None],
    stop_rule: StopRule,
) -> dict[str, Any]:
    """Train and measure one run, and return its summary.

    Args:
        spec: The arm, config and seed.
        context: The session's shared inputs.
        folder: The run's folder: new, or restored from a save.
        resume_step: The save's update, or None for a new run.
        on_checkpoint: Called with the update and a folder to keep after every save.
        on_progress: Called with the update at every progress line and before a measurement.
        stop_rule: Called with the update and the measured point; returns why to stop, or None.
            Only search runs ask it: stopping an I-vs-B run early would break the pair.

    Returns:
        The run's results, speed, cost and provenance. The run's folder then holds the logs,
        every game and the trained adapter, without checkpoints.
    """
    training = context.settings["training"]
    searching = spec.phase == "search"
    last = training["updates"]
    metrics_file = folder / "trainer" / "metrics-0.jsonl"
    folder.mkdir(parents=True, exist_ok=True)
    if context.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def play(model: Any, step: int) -> dict[str, Any]:
        final = step == last
        on_progress(step)  # a measurement is long, and a silent run would be taken over
        return measure(
            context,
            model,
            step,
            folder,
            sampled_at=spec.config.temperature if final else None,
            test_games=final and not searching,
        )

    def decide(step: int, point: dict[str, Any]) -> str | None:
        reason = None
        if searching and step < last:
            reason = stop_rule(step, point)
        line = measure_line(
            step,
            point,
            start_dev_M=training["start_dev_M"],
            decision=reason,
            show_scores=searching,
        )
        print(line, flush=True)
        return reason

    def minutes_left(step: int, seconds_per_update: float) -> float:
        points = read_rows(folder / "points.jsonl")
        each = points[-1]["eval_seconds"] if points else 0.0
        waiting = sum(point > step for point in training["points"])
        return ((last - step) * seconds_per_update + waiting * each) / 60

    with GpuMonitor() as monitor:
        progress = Progress(
            metrics_file,
            monitor,
            every=training["print_every"],
            show_scores=searching,
            minutes_left=minutes_left,
            on_progress=on_progress,
        )
        measuring = MeasureAndDecide(set(training["points"]), play, decide)
        saving = SaveCopy(folder, on_checkpoint)
        trainer = train(
            spec,
            context,
            folder,
            resume_step=resume_step,
            callbacks=[progress, measuring, saving],
        )
    # Only the trained adapter: the model also holds the start's, as the KL reference.
    trainer.model.save_pretrained(str(folder / "adapter"), selected_adapters=["default"])
    step = int(trainer.state.global_step)
    if measuring.reason is None and step < last:
        raise RuntimeError(f"Training ended at update {step} of {last} without a reason.")
    drop_tensors(folder)
    return summarize(context, folder, step, measuring.reason, saving.elapsed(), gpu=spec.gpu)


def drop_tensors(folder: Path) -> None:
    """Delete checkpoints and cached batches, which a finished run no longer needs."""
    for checkpoint in (folder / "trainer").glob("checkpoint-*"):
        shutil.rmtree(checkpoint)
    for cache in (folder / "trainer" / "batches").rglob("*.pt"):
        cache.unlink()


def summarize(
    context: RunContext, folder: Path, step: int, stopped: str | None, seconds: float, *, gpu: str
) -> dict[str, Any]:
    """Build a run's summary from the files it keeps.

    Args:
        context: The session's shared inputs.
        folder: The run's folder.
        step: The last update.
        stopped: Why the run stopped early, or None if it finished.
        seconds: How long the run took, earlier sessions included.
        gpu: The GPU type, for the cost.
    """
    settings, training = context.settings, context.settings["training"]
    points = read_rows(folder / "points.jsonl")
    final = points[-1]
    assert final["step"] == step, "A run ends right after a measurement."
    metrics_file = folder / "trainer" / "metrics-0.jsonl"
    means = metric_means(metrics_file, 0, step)
    speed = {name: final[name] for name in SPEED_FIELDS}
    model = context.shared["model"]
    adapter = context.shared["shared_store"]["artifacts"]["sft_adapter"]["sha256"]
    summary = {
        "status": "finished" if stopped is None else "stopped",
        "stop_reason": stopped,
        "last_update": step,
        "points": points,
        "dev_M": final["dev_M"],
        "dev_wins": final["dev_wins"],
        "score": final["dev_M"] - training["start_dev_M"],
        "test_M": final.get("test_M"),
        "test_success": final.get("test_success"),
        "training_thirds": training_thirds(metrics_file, training["updates"], step),
        "peak_allocated_gib": largest(metrics_file, "resources/peak_allocated_gib"),
        "peak_reserved_gib": largest(metrics_file, "resources/peak_reserved_gib"),
        "gpu_utilization": means.get("resources/gpu_utilization"),
        "update_seconds": means["perf/update_seconds"],
        "rollout_seconds": means["perf/rollout_seconds"],
        "eval_seconds": sum(point["eval_seconds"] for point in points),
        "speed": speed,
        "minutes": seconds / 60,
        "cost": run_cost(seconds / 3600, settings["prices"], gpu=gpu),
        "serving_cost": serving_cost(speed, settings["prices"], gpu=gpu),
        "adapter_bytes": sum(
            path.stat().st_size for path in (folder / "adapter").rglob("*") if path.is_file()
        ),
        "model": f"{model['name']} @ {model['revision']}",
        "data_sha256": context.shared["data"]["manifests_sha256"],
        "start_adapter": adapter if context.start_adapter else None,
        **{name: context.environment.get(name) for name in ENVIRONMENT_FIELDS},
    }
    result: dict[str, Any] = jsonable(summary)
    return result


def largest(metrics_file: Path, name: str) -> float | None:
    """A logged metric's largest value, or None if it was never logged (memory on a CPU)."""
    values = [r["metrics"][name] for r in read_rows(metrics_file) if name in r["metrics"]]
    return max(values, default=None)


def training_thirds(metrics_file: Path, updates: int, step: int) -> list[dict[str, Any]]:
    """Training metrics averaged over each third of the run, as E12 and E13 report them."""
    size = max(1, updates // 3)
    rows = []
    for start in range(0, step, size):
        end = min(start + size, step)
        kept = {
            name: value
            for name, value in metric_means(metrics_file, start, end).items()
            if name in ("loss", "kl", "entropy", "reward", "grad_norm")
            or name.startswith(("rollout/", "reward_components/"))
        }
        rows.append({"updates": f"{start + 1}-{end}", **kept})
    return rows


def jsonable(value: Any) -> Any:
    """Make a value safe for JSON: missing and infinite numbers become None."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def measure_start(context: RunContext, folder: Path, *, split: str) -> dict[str, Any]:
    """Measure the untrained start, so every session can check it loaded the same one.

    Args:
        context: The session's shared inputs.
        folder: Where the games are saved.
        split: "dev" plays the dev games; "test" also plays the test games.
    """
    folder.mkdir(parents=True, exist_ok=True)
    run = run_config(context, "B", Config(**context.settings["default"]))
    model, _ = load_training_policy(run, context.tiny_assets, dtype=context.dtype)
    model = model.to(context.device)
    model.eval()
    with torch.no_grad():
        return measure(context, model, 0, folder, sampled_at=None, test_games=split == "test")


def execute_job(
    job: Job,
    folder: Path,
    *,
    context: RunContext,
    store: SearchStore,
    space: SearchSpace,
    extra: Callable[[], Sequence[ScoreObservation]],
) -> dict[str, Any]:
    """Carry out one job of the session loop (`run_session`) and return its summary.

    A training run continues from its furthest save on Drive, whichever session made it, and
    starts from the beginning if there is none.

    Args:
        job: From `next_job`.
        folder: An empty local folder for the run.
        context: The session's shared inputs.
        store: This session's access to the shared folder.
        space: The search space, for the early-stop rule's model.
        extra: Reads E13's results.
    """
    free_memory()
    spec = job.spec
    assert spec is not None, "Choosing the config is not a run."
    if job.kind == "start_on_test_games":
        began = time.monotonic()
        point = measure_start(context, folder, split="test")
        seconds = time.monotonic() - began
        return {
            "status": "finished",
            "last_update": 0,
            "points": [point],
            "dev_M": point["dev_M"],
            "dev_wins": point["dev_wins"],
            "score": None,
            "test_M": point["test_M"],
            "test_success": point["test_success"],
            "minutes": seconds / 60,
            "cost": run_cost(seconds / 3600, context.settings["prices"], gpu=spec.gpu),
            **{name: context.environment.get(name) for name in ENVIRONMENT_FIELDS},
        }
    step = store.wait_out(store.latest_checkpoint, spec, folder)
    if step is not None:
        print(f"continuing from the save after update {step}", flush=True)

    def stop_rule(update: int, point: dict[str, float]) -> str | None:
        # Every result on Drive counts, also those that arrived since this run started.
        try:
            observations = search_observations(store.view(), extra(), context.settings)
        except OSError as error:
            print(f"WARNING: no early-stop check, Drive did not answer ({error}); training goes on")
            return None
        model = fit_model(space, observations, seed=0)
        return stop_reason(update, point, model, observations, context.settings)

    on_checkpoint, on_progress = safe_callbacks(store, spec)
    return train_one(
        spec,
        context,
        folder,
        resume_step=step,
        on_checkpoint=on_checkpoint,
        on_progress=on_progress,
        stop_rule=stop_rule,
    )


def recovery_check(context: RunContext, folder: Path, store: SearchStore) -> dict[str, Any]:
    """Prove that a run continued from a save on Drive goes on as if nothing had happened.

    One run trains 4 updates and saves after 2. A second run restores that save from Drive and
    repeats updates 3 and 4. Update 3 starts from the saved weights and random state, so its
    games must be the same token for token. Update 4 also depends on update 3's training step,
    whose GPU arithmetic may not repeat exactly, so its match is reported but not required.

    Returns:
        passed, and the share of games that match in updates 3 and 4.
    """
    training = {**context.settings["training"], "updates": 4, "checkpoint_every": 2}
    short = replace(context, settings={**context.settings, "training": training})
    default = Config(**context.settings["default"])
    run_id = f"recovery-check-{store.session}"
    spec = RunSpec(run_id, "recovery-check", "check", "B", default, 0, str(context.device))

    def save_after_2(step: int, copy: Path) -> None:
        if step == 2:
            store.save_checkpoint(spec, step, copy)

    whole, resumed = folder / "whole", folder / "resumed"
    whole.mkdir(parents=True)
    train(spec, short, whole, resume_step=None, callbacks=[SaveCopy(whole, save_after_2)])
    free_memory()
    restored = store.latest_checkpoint(spec, resumed)
    assert restored == 2, f"The save after update 2 was not found on Drive (found {restored})."
    train(spec, short, resumed, resume_step=2, callbacks=[])
    store.drop_checkpoints(spec)
    free_memory()
    shares = {}
    for step in (2, 3):  # the games of an update are saved under the update before it
        first, second = (games_of_update(path, step) for path in (whole, resumed))
        assert first and first.keys() == second.keys(), "Both runs play the same games."
        same = sum(first[name] == second[name] for name in first)
        shares[f"update_{step + 1}_matches"] = same / len(first)
    return {"passed": shares["update_3_matches"] == 1.0, **shares}


def games_of_update(folder: Path, step: int) -> dict[str, list[int]]:
    """Each training game's tokens, by game, for the update after `step`."""
    batch = folder / "trainer" / "batches" / f"step-{step:08d}" / "rank-0"
    records = [load_json(path)["trajectory"] for path in sorted(batch.glob("*.json"))]
    return {record["rollout_id"]: record["completion_ids"] for record in records}


def free_memory() -> None:
    """Let go of the last run's model before the next one loads."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
