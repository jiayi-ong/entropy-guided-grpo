"""A narrow TRL 0.29.0 adapter for local multi-turn generation.

TRL keeps ownership of GRPO advantages, loss, accumulation, optimization, and
distributed gradient synchronization. This file overrides only generation.
The version pin and mask integration tests protect that internal boundary.
"""

import hashlib
import random
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from accelerate.utils import broadcast_object_list, gather_object
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.models import unwrap_model_for_generation

from contracts import GameSpec, Predicate, RewardBreakdown, Trajectory
from integration.artifacts import (
    append_json,
    fingerprint,
    mark_checkpoint,
    publish_run,
    write_json,
)
from parser.base import QuestionParser
from reward_design.rewards import RewardCalculator, shuffle_information
from rl_pipeline.config import RunConfig
from rl_pipeline.models import CachedTransformersPolicy
from rl_pipeline.rollout import play_games


def episode_reward(
    completions: list[Any], episode_rewards: list[float], **kwargs: Any
) -> list[float]:
    """Pass the driver's complete-game returns to native TRL reward handling."""
    if len(completions) != len(episode_rewards):
        raise ValueError("Every complete trajectory needs one reward.")
    return episode_rewards


def rng_state() -> dict[str, Any]:
    """Store all sampling streams after a cached batch has been generated."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict[str, Any]) -> None:
    """Cache reuse must advance randomness exactly as generation did."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def trainable_hash(model: Any) -> str:
    """Bind cached rollouts to their exact LoRA weights and base-model identity."""
    digest = hashlib.sha256(model.config.to_json_string().encode())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class GameGRPOTrainer(GRPOTrainer):
    """Replace single-turn generation with the shared game-playing function."""

    def __init__(
        self,
        *,
        games_by_prompt: dict[str, GameSpec],
        parser: QuestionParser,
        scorer: RewardCalculator,
        run: RunConfig,
        catalog: list[Predicate] | None = None,
        definitions: dict[str, str] | None = None,
        reserve_games: list[GameSpec] | None = None,
        **kwargs: Any,
    ) -> None:
        self.games_by_prompt = games_by_prompt
        self.parser = parser
        self.scorer = scorer
        self.run_config = run
        # Rollouts rebuild each prompt; they must use the catalog games_by_prompt was keyed with.
        self.catalog = catalog
        self.definitions = definitions
        # The mixed filter refills an update from these games, in order, cycling back to
        # the first when they run out (filter/reserve_passes counts the cycles). The
        # position is not saved in checkpoints, so a resumed filtered run would start the
        # reserve again from its first game; the E12 notebook never resumes.
        self.reserve_games = list(reserve_games or [])
        self.reserve_cursor = 0
        self.reserve_passes = 0
        if run.group_filter == "mixed":
            if not self.reserve_games:
                raise ValueError("The mixed group filter needs reserve games to refill from.")
            main_ids = {game.game_id for game in games_by_prompt.values()}
            if main_ids & {game.game_id for game in self.reserve_games}:
                raise ValueError("Reserve games must not repeat a training game.")
        elif self.reserve_games:
            raise ValueError("Reserve games are used only by the mixed group filter.")
        super().__init__(reward_funcs=episode_reward, **kwargs)
        if run.group_filter == "mixed" and self.accelerator.num_processes != 1:
            # Every worker would walk the same reserve; one process is all E12 needs.
            raise ValueError("The mixed group filter supports one process only.")

    def publish(self) -> None:
        """All workers observe a backup failure, rather than leaving peers waiting."""
        errors: list[Any] = [None]
        if self.accelerator.is_main_process:
            try:
                for callback in self.callback_handler.callbacks:
                    writer = getattr(callback, "tb_writer", None)
                    if writer is not None:
                        writer.flush()
                publish_run(
                    Path(self.args.output_dir),
                    backup_dir=self.run_config.backup_dir,
                    hub_repo=self.run_config.hub_repo,
                )
            except Exception as error:
                errors[0] = f"Durable backup failed: {error}"
        broadcast_object_list(errors, from_process=0)
        if errors[0]:
            raise RuntimeError(errors[0])

    def _generate_single_turn(self, prompts: list[str]) -> tuple[Any, Any, Any, dict[str, Any]]:
        """Return TRL's native generation tuple with its supported env_mask field."""
        root = Path(self.args.output_dir)
        rank = self.accelerator.process_index
        step = self.state.global_step
        batch_key = fingerprint(
            {
                "prompts": prompts,
                "weights": trainable_hash(self.model),
                "run": asdict(self.run_config),
                "temperature": self.temperature,
                "completion_limit": self.max_completion_length,
            }
        )
        folder = root / "batches" / f"step-{step:08d}" / f"rank-{rank}"
        cache = folder / f"{batch_key}.pt"
        output = None
        error_message = None
        started = time.perf_counter()
        try:
            if cache.exists():
                stored = torch.load(cache, map_location="cpu", weights_only=False)
                restore_rng(stored["rng_after"])
                output = stored["output"]
                append_json(
                    root / f"events-{rank}.jsonl",
                    {
                        "event": "reuse_batch",
                        "step": step,
                        "batch": str(cache.relative_to(root)),
                    },
                )
            else:
                output = self._play_batch(prompts, folder)
                folder.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".tmp")
                torch.save({"output": output, "rng_after": rng_state()}, temporary)
                temporary.replace(cache)
        except Exception as error:
            error_message = f"Worker {rank} could not complete a rollout group: {error}"
        errors = gather_object([error_message])
        if any(errors):
            append_json(
                root / f"events-{rank}.jsonl",
                {
                    "event": "incomplete_batch",
                    "step": step,
                    "errors": errors,
                },
            )
            raise RuntimeError("; ".join(str(error) for error in errors if error))
        assert output is not None
        if self.run_config.backup_rollouts:
            self.publish()
        seconds = time.perf_counter() - started
        self.log({"perf/rollout_seconds": seconds})
        return output

    def _play_groups(
        self, games: list[GameSpec], *, first_group: int, folder: Path
    ) -> tuple[list[Trajectory], list[RewardBreakdown]]:
        """Play and score games laid out as whole groups, numbering groups from first_group.

        Args:
            games: Each group's game repeated group-size times, group after group.
            first_group: The number of this call's first group within the update, so that
                refill rounds get group IDs that do not collide with earlier rounds.
            folder: The update's batch folder (for the turn log).

        Returns:
            The trajectories and their unshuffled returns, in the order of games.
        """
        group_size = self.num_generations
        assert group_size is not None
        rank = self.accelerator.process_index
        step = self.state.global_step
        groups = [
            f"step-{step}-rank-{rank}-group-{first_group + i // group_size}"
            for i in range(len(games))
        ]
        rollouts = [f"{group}-sample-{i % group_size}" for i, group in enumerate(groups)]
        with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as model:
            policy = CachedTransformersPolicy(
                model, self.processing_class, temperature=self.temperature
            )
            traces = play_games(
                games,
                policy,
                self.parser,
                self.processing_class,
                group_ids=groups,
                rollout_ids=rollouts,
                max_action_tokens=self.run_config.max_action_tokens,
                max_context_tokens=self.run_config.max_context_tokens,
                max_completion_tokens=self.max_completion_length,
                turn_log=folder / "turns.jsonl",
                free_form=self.run_config.free_form_questions,
                catalog=self.catalog,
                definitions=self.definitions,
                show_remaining=self.run_config.show_remaining,
            )
        rewards = [
            self.scorer.score(trace, game) for trace, game in zip(traces, games, strict=True)
        ]
        return traces, rewards

    def _next_reserve_game(self) -> GameSpec:
        """The next reserve game, cycling back to the first after the last one."""
        game = self.reserve_games[self.reserve_cursor]
        self.reserve_cursor += 1
        if self.reserve_cursor == len(self.reserve_games):
            self.reserve_cursor = 0
            self.reserve_passes += 1
        return game

    def _refill_mixed(
        self,
        traces: list[Trajectory],
        rewards: list[RewardBreakdown],
        group_count: int,
        folder: Path,
    ) -> tuple[list[Trajectory], list[RewardBreakdown], list[str]]:
        """Keep group_count groups with a win and a loss, playing reserve games as needed.

        A group whose games all won (or all lost) has outcomes that do not differ, so its
        advantages come only from small differences in moves and give little signal (E4,
        iteration 3). This keeps the mixed groups of the given batch, then plays reserve
        games in rounds of group_count groups (the size of a normal batch, whose memory E1
        measured) until group_count mixed groups are found or filter_cap_groups groups have
        been played. If the cap is reached first, the earliest unmixed groups fill the
        update, so it still has its normal size; filter/groups_filled counts them.

        Args:
            traces: The batch's trajectories, whole groups in order.
            rewards: Their returns.
            group_count: Groups the update must train on.
            folder: The update's batch folder.

        Returns:
            All played trajectories, their returns, and one role per trajectory: "mixed"
            (trained, from a mixed group), "filled" (trained, from an unmixed group, cap
            reached) or "dropped" (played but not trained).

        Raises:
            ValueError: If the cap is below the groups of one update.
        """
        group_size = self.num_generations
        assert group_size is not None
        cap = self.run_config.filter_cap_groups
        if cap < group_count:
            raise ValueError("filter_cap_groups must be at least the groups of one update.")
        started = time.perf_counter()
        reserve_groups = 0

        def mixed_groups() -> list[int]:
            # A group is mixed when it holds at least one win and at least one loss.
            outcomes = [trace.success for trace in traces]
            return [
                group
                for group in range(len(outcomes) // group_size)
                if 0 < sum(outcomes[group * group_size : (group + 1) * group_size]) < group_size
            ]

        while len(mixed_groups()) < group_count and len(traces) // group_size < cap:
            count = min(group_count, cap - len(traces) // group_size)
            reserve = [self._next_reserve_game() for _ in range(count)]
            games = [game for game in reserve for _ in range(group_size)]
            more_traces, more_rewards = self._play_groups(
                games, first_group=len(traces) // group_size, folder=folder
            )
            traces, rewards = traces + more_traces, rewards + more_rewards
            reserve_groups += count
        played = len(traces) // group_size
        all_mixed = mixed_groups()
        mixed = all_mixed[:group_count]
        unmixed = [group for group in range(played) if group not in all_mixed]
        filled = unmixed[: group_count - len(mixed)]
        roles = []
        for index in range(len(traces)):
            group = index // group_size
            roles.append("mixed" if group in mixed else "filled" if group in filled else "dropped")
        self.log(
            {
                "filter/groups_played": float(played),
                "filter/groups_mixed": float(len(all_mixed)),
                "filter/groups_filled": float(len(filled)),
                "filter/reserve_groups": float(reserve_groups),
                "filter/reserve_passes": float(self.reserve_passes),
                "filter/played_success": sum(trace.success for trace in traces) / len(traces),
                "filter/refill_seconds": time.perf_counter() - started,
            }
        )
        return traces, rewards, roles

    def _play_batch(self, prompts: list[str], folder: Path) -> tuple[Any, Any, Any, dict[str, Any]]:
        group_size = self.num_generations
        assert group_size is not None
        if len(prompts) % group_size:
            raise ValueError("Local generation batches must contain whole GRPO groups.")
        for offset in range(0, len(prompts), group_size):
            if len(set(prompts[offset : offset + group_size])) != 1:
                raise ValueError("Group members must have the same initial game.")
        step = self.state.global_step
        games = [self.games_by_prompt[prompt] for prompt in prompts]
        group_count = len(prompts) // group_size
        traces, rewards = self._play_groups(games, first_group=0, folder=folder)
        roles = ["trained"] * len(traces)
        if self.run_config.group_filter == "mixed":
            traces, rewards, roles = self._refill_mixed(traces, rewards, group_count, folder)
        trained = [index for index, role in enumerate(roles) if role != "dropped"]
        assert len(trained) == len(prompts), "An update trains on as many games as it was given."
        unshuffled = [rewards[index] for index in trained]
        rewards_out = unshuffled
        if self.run_config.reward == "shuffled":
            # Arm S: each trajectory gets the information term of a random group member, so
            # the bonus keeps its size and spread but loses its link to the trajectory.
            rewards_out = shuffle_information(
                unshuffled,
                [traces[index].group_id for index in trained],
                self.run_config.shuffle_seed,
            )
        shuffled_by_index = dict(zip(trained, rewards_out, strict=True))
        # Every played game is saved, also those the filter dropped, so the share of mixed
        # groups can be recomputed from the raw records. filter_role says what happened to it.
        for index, (trace, reward, role) in enumerate(zip(traces, rewards, roles, strict=True)):
            record: dict[str, Any] = {
                "policy_step": step,
                "trajectory": trace,
                "reward": shuffled_by_index.get(index, reward),
                "outcome_status": "complete",
                "success": trace.success,
                "actual_moves": len(trace.transitions),
                "training_action_tokens": sum(trace.policy_mask),
                "filter_role": role,
            }
            if self.run_config.reward == "shuffled":
                record["unshuffled_reward"] = reward
            write_json(folder / f"{trace.rollout_id}.json", record)
        traces = [traces[index] for index in trained]
        rewards = rewards_out
        count = len(traces)
        metrics = {
            "rollout/success": sum(trace.success for trace in traces) / count,
            "rollout/moves": sum(len(trace.transitions) for trace in traces) / count,
            "rollout/action_tokens": float(sum(sum(trace.policy_mask) for trace in traces)),
            # Token counts of this local batch. padded_batch is its size as TRL pads it for
            # the training forward pass: every rollout padded to the longest prompt plus
            # the longest completion.
            "tokens/prompt": float(sum(len(trace.prompt_ids) for trace in traces)),
            "tokens/completion": float(sum(len(trace.completion_ids) for trace in traces)),
            "tokens/padded_batch": float(
                count
                * (
                    max(len(trace.prompt_ids) for trace in traces)
                    + max(len(trace.completion_ids) for trace in traces)
                )
            ),
            "parser/cache_hits": float(
                sum(
                    bool(cast(dict[str, Any], turn["parse"])["cache_hit"])
                    for trace in traces
                    for turn in trace.turns
                )
            ),
        }
        for name in rewards[0].components:
            metrics[f"reward_components/{name}"] = (
                sum(reward.components.get(name, 0.0) for reward in rewards) / count
            )
        self.log(metrics)
        return (
            [trace.prompt_ids for trace in traces],
            [trace.completion_ids for trace in traces],
            [trace.logprobs for trace in traces],
            {
                "env_mask": [trace.policy_mask for trace in traces],
                "episode_rewards": [reward.total for reward in rewards],
            },
        )


class RunCallback(TrainerCallback):
    """Write native metrics and publish only complete native checkpoints."""

    def __init__(self, trainer: GameGRPOTrainer) -> None:
        self.trainer = trainer
        self.started = 0.0

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.started = time.perf_counter()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        metrics = {"perf/update_seconds": time.perf_counter() - self.started}
        if self.trainer.accelerator.device.type == "cuda":
            metrics["resources/peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
            metrics["resources/peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 1024**3
        self._write_custom_metrics(args, state, control, metrics)

    def _write_custom_metrics(
        self, args: Any, state: Any, control: Any, metrics: dict[str, float]
    ) -> None:
        # Calling trainer.log here would clear the native pending loss/gradient log flag.
        self.on_log(args, state, control, logs=metrics)
        if self.trainer.accelerator.is_main_process:
            for callback in self.trainer.callback_handler.callbacks:
                writer = getattr(callback, "tb_writer", None)
                if writer is not None:
                    for name, value in metrics.items():
                        writer.add_scalar(f"train/{name}", value, state.global_step)

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        rank = self.trainer.accelerator.process_index
        append_json(
            Path(args.output_dir) / f"metrics-{rank}.jsonl",
            {
                "step": state.global_step,
                "metrics": logs or {},
            },
        )

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        trainer = self.trainer
        started = time.perf_counter()
        trainer.accelerator.wait_for_everyone()
        errors: list[Any] = [None]
        if trainer.accelerator.is_main_process:
            try:
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                mark_checkpoint(checkpoint)
                write_json(Path(args.output_dir) / "latest.json", {"checkpoint": checkpoint.name})
            except Exception as error:
                errors[0] = f"Checkpoint completion failed: {error}"
        broadcast_object_list(errors, from_process=0)
        if errors[0]:
            raise RuntimeError(errors[0])
        trainer.publish()
        self._write_custom_metrics(
            args,
            state,
            control,
            {
                "perf/checkpoint_publish_seconds": time.perf_counter() - started,
            },
        )


class MeasureCallback(TrainerCallback):
    """Run a measurement on the current policy after chosen optimizer steps.

    The model is switched to eval mode (no dropout) and gradients are off while
    `measure(model, step)` runs, so measuring cannot change training; the previous
    mode is restored afterwards. E6 uses it for its fixed probe battery.
    """

    def __init__(self, at_steps: set[int], measure: Callable[[Any, int], None]) -> None:
        """Args: at_steps: Global steps to measure after. measure: Called as measure(model, step)."""
        self.at_steps = at_steps
        self.measure = measure

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step not in self.at_steps:
            return
        model = kwargs["model"]
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                self.measure(model, state.global_step)
        finally:
            model.train(was_training)
