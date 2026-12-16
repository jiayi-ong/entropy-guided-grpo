"""Notebook and command-line entry points. GPU initialization stays inside the worker."""

import argparse
import importlib.metadata
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from baselines_sft.catalog import question_catalog
from contracts import GameSpec, Predicate
from game_environment.fixtures import load_games
from game_environment.manifests import load_manifest, to_game_spec
from game_environment.profiles import load_audit
from integration.artifacts import (
    configure_logging,
    fingerprint,
    is_complete_checkpoint,
    latest_checkpoint,
    load_json,
    write_json,
)
from rl_pipeline.config import RunConfig


def load_training_games(
    run: RunConfig,
) -> tuple[list[GameSpec], list[Predicate] | None, dict[str, str] | None]:
    """Load the training games and the question language that goes with them.

    A fixture table (.json) has no schema, so it returns no catalog and no definitions,
    and everything behaves as before. A Zoo manifest (games.jsonl) returns the first
    game_count games of the chosen split and candidate count, in manifest order (the
    manifest is already shuffled), plus the schema's catalog and attribute definitions.

    Args:
        run: Run settings; see RunConfig for the manifest-only fields.

    Returns:
        The games, the question catalog (None for a fixture), and attribute name to
        definition (None for a fixture).

    Raises:
        ValueError: If the manifest has fewer than game_count games for the split and
            candidate count, or if the manifest and audit schema versions differ.
    """
    path = Path(run.dataset_path)
    if path.suffix != ".jsonl":
        games = load_games(path, seed=run.game_seed, count=run.game_count, max_moves=run.max_moves)
        return games, None, None
    assert run.profile_audit_path is not None, "RunConfig checks this for manifests"
    profiles, schema = load_audit(Path(run.profile_audit_path))
    rows = [
        game
        for game in load_manifest(path)
        if game["split"] == run.split and game["candidate_count"] == run.candidate_count
    ]
    if len(rows) < run.game_count:
        raise ValueError(
            f"Asked for {run.game_count} {run.split} games with {run.candidate_count} "
            f"candidates, but the manifest has only {len(rows)}."
        )
    games = [
        to_game_spec(row, profiles, schema, variant=run.variant, max_moves=run.max_moves)
        for row in rows[: run.game_count]
    ]
    definitions = {attribute.name: attribute.definition for attribute in schema.attributes}
    return games, question_catalog(schema), definitions


def default_trainer_options(output_dir: str) -> dict[str, Any]:
    """Explicit defaults for a short CPU run; notebooks may override native options."""
    return {
        "output_dir": output_dir,
        "max_steps": 2,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 1,
        "num_generations": 4,
        "num_iterations": 1,
        "learning_rate": 1e-3,
        "lr_scheduler_type": "constant",
        "weight_decay": 0.0,
        "warmup_steps": 0,
        "max_grad_norm": 1.0,
        "beta": 0.0,
        "epsilon": 0.2,
        "loss_type": "grpo",
        "scale_rewards": "group",
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "max_completion_length": 128,
        "mask_truncated_completions": False,
        "logging_steps": 1,
        "save_steps": 1,
        "save_strategy": "steps",
        "save_total_limit": 2,
        "report_to": ["tensorboard"],
        "logging_dir": str(Path(output_dir) / "tensorboard"),
        "use_cpu": True,
        "fp16": False,
        "bf16": False,
        "gradient_checkpointing": False,
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "seed": 42,
        "data_seed": 42,
        "disable_tqdm": True,
        "ddp_find_unused_parameters": False,
    }


def validate_options(options: dict[str, Any]) -> None:
    """Reject unsupported combinations rather than quietly changing the experiment."""
    group_size = options["num_generations"]
    # TRL 0.29 plays one generation batch per update (microbatch x steps_per_generation
    # rows per worker), computes advantages over its whole groups, then shuffles the rows
    # and splits them into microbatches. So a microbatch need not hold whole groups, and
    # under dr_grpo the update does not depend on its size
    # (test_dr_grpo_update_does_not_depend_on_the_microbatch). The generation batch must:
    # the trainer plays and labels whole groups, and arm S shuffles within them.
    steps = options.get("steps_per_generation") or options["gradient_accumulation_steps"]
    if group_size < 2 or options["per_device_train_batch_size"] * steps % group_size:
        raise ValueError(
            "Each worker's generation batch (microbatch x steps per generation) must hold "
            "whole groups, of at least two."
        )
    if options.get("num_iterations", 1) != 1:
        raise ValueError("The starter supports one update pass per fresh rollout batch.")
    if options.get("use_vllm", False) or options.get("use_transformers_paged", False):
        raise ValueError("This adapter uses ordinary Transformers generation.")
    if options.get("top_p", 1.0) != 1.0 or options.get("top_k", 0) not in (0, None):
        raise ValueError("Use untruncated temperature sampling so stored log probabilities agree.")
    if options.get("mask_truncated_completions", False):
        raise ValueError(
            "Whole games need their explicit policy mask, including move-limit endings."
        )
    if options.get("save_total_limit", 2) is not None and options["save_total_limit"] < 2:
        raise ValueError("Keep at least two checkpoints so an interrupted save has a fallback.")
    if options.get("save_only_model", False):
        raise ValueError("Full optimizer, scheduler, and RNG state is required for resume.")
    if options.get("fsdp") or options.get("deepspeed"):
        raise ValueError("The initial supported distributed configuration is DDP.")


def build_parser(
    run: RunConfig,
    catalog: list[Predicate] | None,
    definitions: dict[str, str] | None,
    *,
    cache_dir: Path,
    num_processes: int,
) -> Any:
    """The action parser: local Q/G IDs, or the API parser when run.parser_model is set.

    The parser, the prompts and the trainer's rollouts share one catalog, so a Q-number
    means the same question everywhere (None on the fixture: column order).

    Args:
        run: The run settings.
        catalog: The question catalog.
        definitions: Attribute definitions given to the API parser.
        cache_dir: This worker's API response cache.
        num_processes: Workers sharing the API limits.

    Raises:
        ValueError: If the API concurrency cannot give each worker one request.
    """
    from parser.api import ApiParserConfig, ApiQuestionParser
    from parser.deterministic import QuestionIDParser

    if not run.parser_model:
        return QuestionIDParser(catalog)
    if run.parser_concurrency < num_processes:
        raise ValueError("Shared API concurrency must allow at least one request per worker.")
    return ApiQuestionParser(
        ApiParserConfig(
            model=run.parser_model,
            cache_dir=str(cache_dir),
            max_concurrency=run.parser_concurrency // num_processes,
            requests_per_minute=run.parser_requests_per_minute / num_processes,
            max_attempts=run.parser_max_attempts,
        ),
        catalog=catalog,
        definitions=definitions,
    )


def build_scorer(run: RunConfig) -> Any:
    """The complete-game reward named by run.reward.

    "shuffled" scores exactly like "information"; the trainer then permutes the
    information term within each group (arm S).
    """
    from reward_design.rewards import (
        EIGReward,
        FixtureReward,
        InformationReward,
        SpeedReward,
        SuccessReward,
        TaskReward,
    )

    if run.reward == "fixture":
        return FixtureReward()
    if run.reward == "task":
        return TaskReward(move_cost=run.move_cost)
    if run.reward == "eig":
        return EIGReward(move_cost=run.move_cost, weight=run.information_weight)
    if run.reward == "success":
        return SuccessReward()
    if run.reward == "speed":
        return SpeedReward(move_cost=run.move_cost)
    assert run.reward in {"information", "shuffled"}, run.reward
    return InformationReward(
        move_cost=run.move_cost, weight=run.information_weight, discount=run.information_discount
    )


def build_trainer(
    run: RunConfig,
    args: Any,
    *,
    model: Any,
    tokenizer: Any,
    games: list[GameSpec],
    catalog: list[Predicate] | None,
    definitions: dict[str, str] | None,
    parser: Any,
    scorer: Any,
    reserve_games: list[GameSpec] | None = None,
) -> Any:
    """The GRPO trainer over the games, with the run callback attached.

    Each game's rendered prompt is one dataset row; the trainer looks the game up by prompt.

    Args:
        run: The run settings.
        args: The native GRPOConfig.
        model: The policy with its RL adapter.
        tokenizer: Its tokenizer.
        games: The training games.
        catalog: The question catalog shown in prompts.
        definitions: Attribute definitions shown in free-form prompts.
        parser: From `build_parser`.
        scorer: From `build_scorer`.
        reserve_games: Games the mixed group filter refills updates from
            (run.group_filter == "mixed"); None otherwise. They are not dataset rows.

    Raises:
        ValueError: If a token limit is below the worst-case game (check_token_limits).
    """
    from datasets import Dataset

    from rl_pipeline.rollout import check_token_limits, render_prompt
    from rl_pipeline.trainer import GameGRPOTrainer, RunCallback

    # train_worker checks this too, before it writes the run's files; notebooks build the
    # trainer directly, so the check also lives here.
    check_token_limits(
        games + list(reserve_games or []),
        tokenizer,
        max_action_tokens=run.max_action_tokens,
        max_context_tokens=run.max_context_tokens,
        max_completion_tokens=args.max_completion_length,
        free_form=run.free_form_questions,
        catalog=catalog,
        definitions=definitions,
        show_remaining=run.show_remaining,
    )
    # The dataset's prompt strings are only lookup keys for the games: rollouts rebuild
    # the exact prompt token IDs themselves (play_games), so TRL never tokenizes them.
    mapping = {
        render_prompt(
            game,
            tokenizer,
            free_form=run.free_form_questions,
            catalog=catalog,
            definitions=definitions,
        ): game
        for game in games
    }
    trainer = GameGRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=args,
        train_dataset=Dataset.from_dict({"prompt": list(mapping)}),
        games_by_prompt=mapping,
        parser=parser,
        scorer=scorer,
        run=run,
        catalog=catalog,
        definitions=definitions,
        reserve_games=reserve_games,
    )
    trainer.add_callback(RunCallback(trainer))
    return trainer


def train_worker(
    run: RunConfig,
    trainer_options: dict[str, Any],
    resume_from_checkpoint: str | None = None,
) -> str:
    """Run one seed, optionally under a notebook launcher or torchrun.

    Resume requires the same experiment settings and worker count. Set resume
    to 'latest' to verify saved checksums before loading native training state.
    """
    import torch
    from accelerate import PartialState
    from accelerate.utils import set_seed
    from trl import GRPOConfig

    from rl_pipeline.models import create_tiny_assets, load_training_policy
    from rl_pipeline.rollout import (
        REMAINING_TRANSCRIPT_VERSION,
        TRANSCRIPT_VERSION,
        check_token_limits,
    )
    from rl_pipeline.trainer import RunCallback

    options = dict(trainer_options)
    validate_options(options)
    options["steps_per_generation"] = options["gradient_accumulation_steps"]
    state = PartialState(cpu=options.get("use_cpu", False))
    root = Path(options["output_dir"]).expanduser().resolve()
    options["output_dir"] = str(root)
    configure_logging(root, rank=state.process_index)
    # Avoid many CPU threads competing over the very small fixture model.
    if options.get("use_cpu", False):
        torch.set_num_threads(1)
    set_seed(options["seed"])
    args = GRPOConfig(**options)
    games, catalog, definitions = load_training_games(run)
    contract = REMAINING_TRANSCRIPT_VERSION if run.show_remaining else TRANSCRIPT_VERSION
    identity_options = {k: v for k, v in options.items() if k not in {"output_dir", "logging_dir"}}
    identity_run = {k: v for k, v in asdict(run).items() if k not in {"backup_dir", "hub_repo"}}
    source_root = Path(__file__).resolve().parents[1]
    source_version = fingerprint(
        {
            str(path.relative_to(source_root)): path.read_text(encoding="utf-8")
            for path in source_root.rglob("*.py")
        }
    )
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "transformers",
            "trl",
            "peft",
            "accelerate",
        )
    }
    identity = fingerprint(
        {
            "run": identity_run,
            "trainer": identity_options,
            "games": games,
            "world_size": state.num_processes,
            "contract": contract,
            "source_version": source_version,
            "versions": versions,
        }
    )
    metadata_path = root / "run.json"
    if metadata_path.exists():
        if not resume_from_checkpoint:
            raise ValueError("Use a new output directory or explicitly request resume.")
        if load_json(metadata_path)["identity"] != identity:
            raise ValueError("Resume settings, data, or worker count differ from the saved run.")
    elif resume_from_checkpoint:
        raise ValueError("Restore the whole run directory, including run.json, before resuming.")
    assets = root / "assets" / "tiny_base"
    if state.is_main_process and run.model_name is None and not assets.exists():
        create_tiny_assets(assets, context_length=run.max_context_tokens)
    state.wait_for_everyone()
    dtype = torch.float16 if args.fp16 else torch.bfloat16 if args.bf16 else torch.float32
    loading_run = run
    if metadata_path.exists() and run.model_name:
        saved_revision = load_json(metadata_path)["resolved_model_revision"]
        loading_run = replace(run, model_revision=saved_revision or run.model_revision)
    model, tokenizer = load_training_policy(loading_run, assets, dtype=dtype)
    # Refuse limits that would cut the longest possible game short, before anything is
    # written for the run.
    check_token_limits(
        games,
        tokenizer,
        max_action_tokens=run.max_action_tokens,
        max_context_tokens=run.max_context_tokens,
        max_completion_tokens=options["max_completion_length"],
        free_form=run.free_form_questions,
        catalog=catalog,
        definitions=definitions,
        show_remaining=run.show_remaining,
    )
    resolved_revision = getattr(model.config, "_commit_hash", None)
    if (
        metadata_path.exists()
        and load_json(metadata_path)["resolved_model_revision"] != resolved_revision
    ):
        raise ValueError(
            "The remote model revision changed. Pin the original commit before resuming."
        )
    if state.is_main_process and not metadata_path.exists():
        write_json(
            metadata_path,
            {
                "identity": identity,
                "contract_version": contract,
                "run": run,
                "trainer_options": options,
                "world_size": state.num_processes,
                "resolved_model_revision": resolved_revision,
                "reference": "initial policy (base, with start_adapter merged if set) with the new RL adapter disabled",
                "source_version": source_version,
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in (
                        "torch",
                        "transformers",
                        "trl",
                        "peft",
                        "accelerate",
                    )
                },
            },
        )
        write_json(root / "games.json", games)
    state.wait_for_everyone()
    parser = build_parser(
        run,
        catalog,
        definitions,
        cache_dir=root / "parser_cache" / f"rank-{state.process_index}",
        num_processes=state.num_processes,
    )
    trainer = build_trainer(
        run,
        args,
        model=model,
        tokenizer=tokenizer,
        games=games,
        catalog=catalog,
        definitions=definitions,
        parser=parser,
        scorer=build_scorer(run),
    )
    # Native trainer construction seeds model setup; offset only the later sampling stream.
    set_seed(options["seed"] + state.process_index)
    resume = resume_from_checkpoint
    if resume == "latest":
        checkpoint = latest_checkpoint(root)
        if checkpoint is None:
            raise ValueError("No complete checkpoint exists. Use a new run directory.")
        resume = str(checkpoint)
    if resume:
        checkpoint = Path(resume)
        if not is_complete_checkpoint(checkpoint):
            raise ValueError("Choose a complete checkpoint whose file checksums match.")
        if load_json(checkpoint / "trainer_state.json")["global_step"] >= args.max_steps:
            # A finished run must not accidentally perform one additional optimizer step.
            trainer.remove_callback(RunCallback)
            return str(root)
    if state.is_main_process:
        from torch.utils.tensorboard import SummaryWriter
        from transformers.integrations import TensorBoardCallback

        resumed_step = (
            load_json(Path(resume) / "trainer_state.json")["global_step"] if resume else 0
        )
        for callback in trainer.callback_handler.callbacks:
            if isinstance(callback, TensorBoardCallback):
                callback.tb_writer = SummaryWriter(
                    log_dir=args.logging_dir,
                    flush_secs=run.tensorboard_flush_seconds,
                    purge_step=resumed_step + 1 if resume else None,
                )
    try:
        trainer.train(resume_from_checkpoint=resume)
    finally:
        for callback in trainer.callback_handler.callbacks:
            writer = getattr(callback, "tb_writer", None)
            if writer is not None:
                writer.flush()
                writer.close()
                callback.tb_writer = None
        trainer.remove_callback(RunCallback)
    trainer.save_model(str(root / "final"))
    state.wait_for_everyone()
    if state.is_main_process:
        write_json(
            root / "finished.json",
            {
                "step": trainer.state.global_step,
                "final_policy": "final",
                "identity": identity,
            },
        )
    state.wait_for_everyone()
    trainer.publish()
    # Callers in notebooks use saved files; do not return a GPU model from workers.
    return str(root)


def main() -> None:
    """Run a smoke test or a saved notebook configuration."""
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--output-dir", default="runs/smoke")
    command.add_argument("--steps", type=int, default=2)
    command.add_argument("--resume", action="store_true")
    command.add_argument(
        "--config", type=Path, help="JSON containing run and trainer_options objects"
    )
    arguments = command.parse_args()
    if arguments.config:
        values = json.loads(arguments.config.read_text(encoding="utf-8"))
        run, options = RunConfig(**values["run"]), values["trainer_options"]
    else:
        run = RunConfig()
        options = default_trainer_options(arguments.output_dir)
        options["max_steps"] = arguments.steps
    train_worker(run, options, "latest" if arguments.resume else None)


if __name__ == "__main__":
    main()
