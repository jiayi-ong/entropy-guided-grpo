"""A narrow TRL 0.29.0 adapter for local multi-turn generation.

TRL keeps ownership of the loss, accumulation, optimization, and distributed gradient
synchronization. This file overrides generation, and, only under RunConfig.credit =
"state_value" (M4, E13), the advantages: TRL's per-sample advantage is replaced by one credit
per move, spread over that move's tokens. Under the default "per_game" TRL's advantages are
kept untouched. The version pin and mask integration tests protect that internal boundary.
"""

import hashlib
import json
import random
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from accelerate.utils import broadcast_object_list, gather_object
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.models import unwrap_model_for_generation

from contracts import GameSpec, Predicate
from integration.artifacts import (
    append_json,
    fingerprint,
    json_default,
    mark_checkpoint,
    publish_run,
    write_json,
)
from parser.base import QuestionParser
from reward_design.rewards import RewardCalculator, SpeedReward, shuffle_information
from rl_pipeline.advantages import (
    group_state_sums,
    pooled_state_values,
    state_value_credit,
    state_value_sums,
    token_credit,
    window_values,
)
from rl_pipeline.config import PER_MOVE_REWARDS, RunConfig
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
        **kwargs: Any,
    ) -> None:
        self.games_by_prompt = games_by_prompt
        self.parser = parser
        self.scorer = scorer
        self.run_config = run
        # Rollouts rebuild each prompt; they must use the catalog games_by_prompt was keyed with.
        self.catalog = catalog
        self.definitions = definitions
        # M4's value window: one entry per generation call (one update), each a list of
        # (game_id, state_value_sums of one sample). It lives only in memory, so a run resumed
        # from a checkpoint would start with an empty window; E13 never resumes inside a run.
        self.value_window: deque[list[tuple[str, dict[int, tuple[float, int]]]]] = deque(
            maxlen=run.value_window_updates
        )
        super().__init__(reward_funcs=episode_reward, **kwargs)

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

    def _play_batch(self, prompts: list[str], folder: Path) -> tuple[Any, Any, Any, dict[str, Any]]:
        group_size = self.num_generations
        assert group_size is not None
        if len(prompts) % group_size:
            raise ValueError("Local generation batches must contain whole GRPO groups.")
        for offset in range(0, len(prompts), group_size):
            if len(set(prompts[offset : offset + group_size])) != 1:
                raise ValueError("Group members must have the same initial game.")
        rank = self.accelerator.process_index
        step = self.state.global_step
        groups = [f"step-{step}-rank-{rank}-group-{i // group_size}" for i in range(len(prompts))]
        rollouts = [f"{group}-sample-{i % group_size}" for i, group in enumerate(groups)]
        games = [self.games_by_prompt[prompt] for prompt in prompts]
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
        unshuffled = rewards
        if self.run_config.reward == "shuffled":
            # Arm S: each trajectory gets the information term of a random group member, so
            # the bonus keeps its size and spread but loses its link to the trajectory.
            rewards = shuffle_information(rewards, groups, self.run_config.shuffle_seed)
        for trace, reward, original in zip(traces, rewards, unshuffled, strict=True):
            record: dict[str, Any] = {
                "policy_step": step,
                "trajectory": trace,
                "reward": reward,
                "outcome_status": "complete",
                "success": trace.success,
                "actual_moves": len(trace.transitions),
                "training_action_tokens": sum(trace.policy_mask),
            }
            if self.run_config.reward == "shuffled":
                record["unshuffled_reward"] = original
            write_json(folder / f"{trace.rollout_id}.json", record)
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
        extra: dict[str, Any] = {
            "env_mask": [trace.policy_mask for trace in traces],
            "episode_rewards": [reward.total for reward in rewards],
        }
        if self.run_config.reward in PER_MOVE_REWARDS:
            # Per-move data for the credit log and for M4. TRL merges these lists into its
            # inputs, one entry per sample, before it scores the batch.
            extra |= {
                "game_id": [trace.game_id for trace in traces],
                "rollout_id": [trace.rollout_id for trace in traces],
                "moves": [
                    self._move_records(trace, game, reward.total)
                    for trace, game, reward in zip(traces, games, rewards, strict=True)
                ],
            }
        return (
            [trace.prompt_ids for trace in traces],
            [trace.completion_ids for trace in traces],
            [trace.logprobs for trace in traces],
            extra,
        )

    def _move_records(self, trace: Any, game: GameSpec, total: float) -> list[dict[str, Any]]:
        """One record per move: the state, the move's kind, and its task reward and bonus.

        The task reward is arm B's per-move reward at this run's c; the bonus is the rest of
        the scorer's per-move reward (0 for arm B). They must add up to the game's return.
        """
        task = SpeedReward(move_cost=self.run_config.move_cost).move_rewards(trace, game)
        full = self.scorer.move_rewards(trace, game)
        assert trace.transitions, "Every sample has at least one move."
        assert abs(sum(full) - total) <= 1e-9, "Per-move rewards must add up to the return."
        return [
            {
                "k_before": move.surviving_before,
                "k_after": move.surviving_after,
                "eligible": move.information_eligible,
                "eig": move.expected_information_gain,
                "end_reason": move.end_reason,
                "task_reward": task_reward,
                "bonus": full_reward - task_reward,
            }
            for move, task_reward, full_reward in zip(trace.transitions, task, full, strict=True)
        ]

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        """TRL's batch, with the credit of every move logged, and M4's advantages if chosen.

        Under "per_game" the batch is TRL's own; each move is logged with its sample's
        advantage. Under "state_value" (M4, Eq. M4 in notebooks/experiments/README.md, section 4):

            A_t = r_t + V(k_{t+1}) - V(k_t) + b_t,   V = 0 after the last move,

        with r_t the task reward, b_t the bonus, and V from the value window (`window_values`,
        leaving the scored game out). Each token of move t's action carries A_t, and other
        tokens 0, so TRL receives a (samples x completion tokens) advantage tensor. There is
        no group mean and no scaling. Rows go to <output_dir>/credit-<rank>.jsonl, and under
        "state_value" the window's values to <output_dir>/values.jsonl.
        """
        output = super()._generate_and_score_completions(inputs)
        assert self.model is not None, "TRL sets the model before it generates."
        if not self.model.training or "moves" not in inputs[0]:
            return output
        run = self.run_config
        update = self.state.global_step + 1
        moves = [example["moves"] for example in inputs]
        game_ids = [example["game_id"] for example in inputs]
        task = [np.array([m["task_reward"] for m in sample]) for sample in moves]
        bonus = [np.array([m["bonus"] for m in sample]) for sample in moves]
        policy = (output["completion_mask"] * output["tool_mask"]).cpu().numpy()
        values_used: list[list[tuple[float, float, int]] | None] = [None] * len(moves)
        # Each move's credit as computed, in float64. Under per_game it is the sample's TRL
        # advantage (float32); under state_value the exact M4 credit, before the cast to TRL's
        # dtype, so the log's identities hold to float64 rounding.
        credits = [
            np.full(len(sample), float(output["advantages"][i])) for i, sample in enumerate(moves)
        ]
        if run.credit == "state_value":
            # The value window assumes one generation call per update on one process, and
            # one run of policy tokens per move (masked truncation would erase whole samples).
            assert self.accelerator.num_processes == 1, "State-value credit runs on one process."
            assert self.args.steps_per_generation == self.args.gradient_accumulation_steps, (
                "State-value credit needs one generation per update."
            )
            assert not self.args.mask_truncated_completions, (
                "Masked truncation would erase moves that state-value credit gives credit to."
            )
            self.value_window.append(
                [
                    (game, state_value_sums(rewards, [m["k_before"] for m in sample]))
                    for game, rewards, sample in zip(game_ids, task, moves, strict=True)
                ]
            )
            window = [entry for batch in self.value_window for entry in batch]
            groups, tables = window_values(window, game_ids, min_moves=run.value_min_moves)
            rows = []
            for i, sample in enumerate(moves):
                labels = [groups[m["k_before"]] for m in sample]
                table = tables[game_ids[i]]
                values = {label: value for label, (value, _) in table.items()}
                credit = state_value_credit(task[i], labels, values) + bonus[i]
                credits[i] = credit
                before = [values[label] for label in labels]
                values_used[i] = [
                    (v_before, v_after, table[label][1])
                    for v_before, v_after, label in zip(
                        before, [*before[1:], 0.0], labels, strict=True
                    )
                ]
                rows.append(token_credit(credit, policy[i]))
            advantages = output["advantages"]
            output["advantages"] = torch.tensor(
                np.stack(rows), dtype=advantages.dtype, device=advantages.device
            )
            grouped = [(game, group_state_sums(sums, groups)) for game, sums in window]
            pooled = pooled_state_values(grouped, leave_out=None)
            append_json(
                Path(self.args.output_dir) / "values.jsonl",
                {"update": update, "groups": groups, "values": pooled},
            )
        self._log_credit(inputs, output, update, credits, values_used, policy)
        return output

    def _log_credit(
        self,
        inputs: list[dict[str, Any]],
        output: dict[str, Any],
        update: int,
        credits: list[np.ndarray],
        values_used: list[list[tuple[float, float, int]] | None],
        policy: np.ndarray,
    ) -> None:
        """Write one row per move, and the mean size of the advantage on policy tokens."""
        advantages = output["advantages"].detach().cpu().numpy()
        rank = self.accelerator.process_index
        lines = []
        for i, example in enumerate(inputs):
            for t, move in enumerate(example["moves"]):
                used = values_used[i]
                row = {
                    "update": update,
                    "rollout_id": example["rollout_id"],
                    "game_id": example["game_id"],
                    "move": t + 1,
                    **move,
                    "credit": float(credits[i][t]),
                    "v_before": used[t][0] if used else None,
                    "v_after": used[t][1] if used else None,
                    "value_moves": used[t][2] if used else None,
                }
                lines.append(json.dumps(row, default=json_default))
        with (Path(self.args.output_dir) / f"credit-{rank}.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        per_token = advantages if advantages.ndim == 2 else advantages[:, None] * policy
        # Added to TRL's metric buffer, so it is averaged into the update's own log line. A call
        # to self.log here would flush TRL's pending metrics (the reward among them) into a line
        # of its own, without the learning rate.
        size = float(np.abs(per_token[policy == 1]).mean())
        self._metrics["train"]["credit/mean_abs_token_advantage"].append(size)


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
