"""Trainer assembly for the reward arms: builders, the S-arm shuffle, warm start, measuring."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from trl import GRPOConfig

from baselines_sft.catalog import catalog_from_candidates
from contracts import Action, Observation, ParseResult
from parser.base import QuestionParser
from reward_design.rewards import (
    EIGReward,
    FixtureReward,
    InformationReward,
    SpeedReward,
    SuccessReward,
    TaskReward,
)
from rl_pipeline.config import RunConfig
from rl_pipeline.models import load_training_policy
from rl_pipeline.rollout import check_token_limits
from rl_pipeline.train import (
    build_scorer,
    build_trainer,
    default_trainer_options,
    load_training_games,
    train_worker,
)
from rl_pipeline.trainer import MeasureCallback

FIXTURE = str(Path(__file__).parent / "fixtures/animals.json")


def test_build_scorer_maps_each_arm() -> None:
    expected = {
        "fixture": FixtureReward,
        "task": TaskReward,
        "eig": EIGReward,
        "success": SuccessReward,
        "speed": SpeedReward,
        "information": InformationReward,
        "shuffled": InformationReward,
    }
    for reward, kind in expected.items():
        assert type(build_scorer(RunConfig(reward=reward))) is kind
    scorer = build_scorer(RunConfig(reward="information", information_discount=1.0))
    assert isinstance(scorer, InformationReward) and scorer.discount == 1.0


def test_runconfig_rejects_bad_discount() -> None:
    with pytest.raises(ValueError, match="discount"):
        RunConfig(information_discount=0.0)
    with pytest.raises(ValueError, match="reward"):
        RunConfig(reward="bogus")


class TextHashParser(QuestionParser):
    """Turn any text into one of the fixture's questions, chosen by the text's characters.

    Sampled texts differ between group members, so their questions and realized
    information differ too, which gives the shuffle something to permute.
    """

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        results = []
        for text, context in zip(texts, contexts, strict=True):
            catalog = catalog_from_candidates(context.candidates)
            choice = catalog[sum(map(ord, text)) % len(catalog)]
            results.append(ParseResult("valid", Action(predicate=choice)))
        return results


def test_shuffled_arm_permutes_information_within_groups(tmp_path: Path, assets: Path) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    run = RunConfig(dataset_path=FIXTURE, max_moves=3, reward="shuffled", shuffle_seed=4)
    options = {**default_trainer_options(str(tmp_path)), "max_steps": 1, "save_strategy": "no"}
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    games, catalog, definitions = load_training_games(run)
    trainer = build_trainer(
        run, GRPOConfig(**options), model=model, tokenizer=tokenizer, games=games,
        catalog=catalog, definitions=definitions, parser=TextHashParser(),
        scorer=build_scorer(run),
    )  # fmt: skip
    trainer.train()
    records = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("batches/**/*sample*.json"))]
    assert len(records) == 4
    by_group: dict[str, tuple[Counter[float], Counter[float]]] = {}
    for record in records:
        shuffled = record["reward"]["components"]
        original = record["unshuffled_reward"]["components"]
        assert shuffled["success"] == original["success"]
        assert shuffled["move_cost"] == original["move_cost"]
        group = record["trajectory"]["group_id"]
        after, before = by_group.setdefault(group, (Counter(), Counter()))
        after[shuffled["information"]] += 1
        before[original["information"]] += 1
    assert all(after == before for after, before in by_group.values())
    assert any(len(before) > 1 for _, before in by_group.values()), "Nothing to permute."


def test_build_trainer_refuses_a_completion_limit_below_the_worst_case(
    tmp_path: Path, assets: Path
) -> None:
    run = RunConfig(dataset_path=FIXTURE, max_moves=3)
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    games, catalog, definitions = load_training_games(run)
    worst_completion, _ = check_token_limits(
        games, tokenizer, max_action_tokens=run.max_action_tokens,
        max_context_tokens=run.max_context_tokens, max_completion_tokens=10**6, catalog=catalog,
    )  # fmt: skip
    options = {
        **default_trainer_options(str(tmp_path)),
        "max_completion_length": worst_completion - 1,
    }
    with pytest.raises(ValueError, match="completion limit"):
        build_trainer(
            run, GRPOConfig(**options), model=model, tokenizer=tokenizer, games=games,
            catalog=catalog, definitions=definitions, parser=TextHashParser(),
            scorer=build_scorer(run),
        )  # fmt: skip


def test_start_adapter_is_merged_and_is_the_reference(tmp_path: Path, assets: Path) -> None:
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(assets)
    warm = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["c_attn"],
            fan_in_fan_out=True, init_lora_weights=False,
        ),
    )  # fmt: skip
    assert any(p.abs().sum() > 0 for n, p in warm.named_parameters() if "lora_B" in n)
    warm.save_pretrained(str(tmp_path / "warm"))
    ids = torch.tensor([[3, 4, 10, 11, 2]])
    with torch.no_grad():
        expected = warm(input_ids=ids).logits
        plain = AutoModelForCausalLM.from_pretrained(assets)(input_ids=ids).logits
    assert not torch.allclose(expected, plain, atol=1e-4), "The warm adapter changes nothing."
    run = replace(RunConfig(dataset_path=FIXTURE), start_adapter=str(tmp_path / "warm"))
    model, _ = load_training_policy(run, assets, dtype=torch.float32)
    with torch.no_grad():
        with model.disable_adapter():
            reference = model(input_ids=ids).logits
        policy = model(input_ids=ids).logits
    assert torch.allclose(reference, expected, atol=1e-5)
    assert torch.allclose(policy, expected, atol=1e-5)


def test_start_adapter_leaves_only_the_rl_adapter(
    tmp_path: Path, assets: Path, recwarn: pytest.WarningsRecorder
) -> None:
    warm = get_peft_model(
        AutoModelForCausalLM.from_pretrained(assets),
        LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["c_attn"],
                   fan_in_fan_out=True),
    )  # fmt: skip
    warm.save_pretrained(str(tmp_path / "warm"))
    run = replace(RunConfig(dataset_path=FIXTURE), start_adapter=str(tmp_path / "warm"))
    model, _ = load_training_policy(run, assets, dtype=torch.float32)
    assert not [w for w in recwarn if "peft_config" in str(w.message)]
    assert list(model.peft_config) == ["default"]
    assert model.peft_config["default"].r == run.lora_rank


def test_exploratory_options_pass_validation_and_save_no_checkpoints(tmp_path: Path) -> None:
    run = RunConfig(dataset_path=FIXTURE, max_moves=3, backup_rollouts=False)
    options = {**default_trainer_options(str(tmp_path)), "save_strategy": "no"}
    train_worker(run, options)
    assert (tmp_path / "finished.json").exists()
    assert not list(tmp_path.glob("checkpoint-*"))


def test_measure_callback_runs_in_eval_mode_at_requested_steps() -> None:
    model = torch.nn.Linear(2, 2)
    model.train()
    seen: list[tuple[int, bool, bool]] = []

    def measure(measured: Any, step: int) -> None:
        seen.append((step, measured.training, torch.is_grad_enabled()))

    callback = MeasureCallback({1, 2}, measure)
    for step in (1, 2, 3):
        callback.on_step_end(None, SimpleNamespace(global_step=step), None, model=model)
        assert model.training
    assert seen == [(1, False, False), (2, False, False)]


def test_build_trainer_checks_limits_with_the_shown_candidates(
    tmp_path: Path, assets: Path
) -> None:
    run = RunConfig(dataset_path=FIXTURE, max_moves=3, show_remaining=True)
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    games, catalog, definitions = load_training_games(run)
    hidden, _ = check_token_limits(
        games, tokenizer, max_action_tokens=run.max_action_tokens,
        max_context_tokens=run.max_context_tokens, max_completion_tokens=10**6, catalog=catalog,
    )  # fmt: skip
    options = {**default_trainer_options(str(tmp_path)), "max_completion_length": hidden}
    with pytest.raises(ValueError, match="completion limit"):
        build_trainer(
            run, GRPOConfig(**options), model=model, tokenizer=tokenizer, games=games,
            catalog=catalog, definitions=definitions, parser=TextHashParser(),
            scorer=build_scorer(run),
        )  # fmt: skip
