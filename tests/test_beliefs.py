"""Entropy, expected information gain, the EIG reward, and greedy rollout determinism."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM

from contracts import GameSpec, Scalar, Trajectory
from game_environment.beliefs import belief_entropy_bits, expected_information_gain_bits
from game_environment.environment import TableGameEnvironment
from parser.deterministic import QuestionIDParser
from reward_design.rewards import EIGReward, TaskReward
from rl_pipeline.models import TransformersPolicy
from rl_pipeline.rollout import play_games


def eight_animal_game() -> GameSpec:
    """Three balanced binary attributes: each question halves the candidates exactly."""
    candidates: dict[str, dict[str, Scalar]] = {
        f"animal-{i}": {f"attribute_{bit}": bool(i >> (2 - bit) & 1) for bit in range(3)}
        for i in range(8)
    }
    return GameSpec("eight", candidates, "animal-5", max_moves=6)


def test_entropy_is_log2_of_surviving_count() -> None:
    assert [belief_entropy_bits(n) for n in (8, 4, 2, 1)] == [3.0, 2.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        belief_entropy_bits(0)


def test_expected_information_gain_is_binary_entropy_of_the_split() -> None:
    assert expected_information_gain_bits([True] * 4 + [False] * 4) == 1.0
    assert expected_information_gain_bits([True] * 8) == 0.0
    split = 1 / 4
    binary = -(split * math.log2(split) + (1 - split) * math.log2(1 - split))
    assert expected_information_gain_bits([True] + [False] * 3) == pytest.approx(binary)


def test_scripted_game_reduces_eight_to_four_two_one() -> None:
    game = eight_animal_game()
    env, parser = TableGameEnvironment(), QuestionIDParser()
    observation = env.reset(game)
    trace = Trajectory(game.game_id, "group", "rollout")
    # Target animal-5 is 101 in binary, so the answers are yes, no, yes; then guess G5.
    for action in ["Q0", "Q1", "Q2", "G5"]:
        result = env.step(parser.parse_batch([action], [observation])[0])
        observation = result.observation
        trace.transitions.append(result.transition)
    t = trace.transitions
    assert [x.surviving_after for x in t] == [4, 2, 1, 1]
    assert [x.entropy_before for x in t] == [3.0, 2.0, 1.0, 0.0]
    assert [x.entropy_after for x in t] == [2.0, 1.0, 0.0, 0.0]
    assert [x.expected_information_gain for x in t] == [1.0, 1.0, 1.0, 0.0]
    assert trace.success
    reward = EIGReward(move_cost=0.02, weight=0.1).score(trace, game)
    assert reward.components == pytest.approx(
        {"success": 1.0, "move_cost": -0.08, "information": 0.3}
    )
    assert TaskReward().score(trace, game).total == pytest.approx(reward.total - 0.3)


def test_repeated_and_uninformative_questions_earn_nothing() -> None:
    game = eight_animal_game()
    env, parser = TableGameEnvironment(), QuestionIDParser()
    observation = env.reset(game)
    trace = Trajectory(game.game_id, "group", "rollout")
    for action in ["Q0", "Q0", "Q9", "G4"]:
        result = env.step(parser.parse_batch([action], [observation])[0])
        observation = result.observation
        trace.transitions.append(result.transition)
    first, repeat, unsupported, wrong_guess = trace.transitions
    assert first.expected_information_gain == 1.0
    assert repeat.feedback == "repeated" and not repeat.information_eligible
    assert repeat.expected_information_gain == 0.0
    assert repeat.entropy_after == repeat.entropy_before
    assert unsupported.expected_information_gain == 0.0
    # Q0 leaves animals 4-7. Guessing animal-4 is wrong and ends the game: no filtering
    # and no EIG bonus.
    assert wrong_guess.done and wrong_guess.end_reason == "wrong_guess"
    assert wrong_guess.entropy_after == wrong_guess.entropy_before
    assert wrong_guess.expected_information_gain == 0.0
    information = EIGReward(move_cost=0.02, weight=0.1).score(trace, game).components["information"]
    assert information == pytest.approx(0.1)


def test_greedy_rejects_a_temperature_it_would_ignore(assets: Path, tokenizer: Any) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    with pytest.raises(ValueError, match="greedy decoding ignores temperature"):
        TransformersPolicy(model, tokenizer, temperature=0.7, greedy=True)


def test_greedy_rollout_is_deterministic_and_saves_entropy(
    tmp_path: Path, assets: Path, tokenizer: Any, game: GameSpec
) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    policy = TransformersPolicy(model, tokenizer, greedy=True)
    runs = []
    for attempt in range(2):
        # Different global seeds must not change a greedy rollout.
        torch.manual_seed(attempt)
        log = tmp_path / f"turns-{attempt}.jsonl"
        traces = play_games(
            [game, game],
            policy,
            QuestionIDParser(),
            tokenizer,
            group_ids=["g", "g"],
            rollout_ids=["a", "b"],
            max_action_tokens=1,
            max_context_tokens=2048,
            max_completion_tokens=128,
            turn_log=log,
        )
        runs.append(traces)
        records = [json.loads(line) for line in log.read_text().splitlines()]
        transitions = [r["transition"] for r in records if "transition" in r]
        assert transitions and all(
            {"entropy_before", "entropy_after", "expected_information_gain"} <= set(t)
            for t in transitions
        )
    first, second = runs
    assert [t.action_texts for t in first] == [t.action_texts for t in second]
    assert [t.completion_ids for t in first] == [t.completion_ids for t in second]
    # Both copies of the same game in one batch also match.
    assert first[0].action_texts == first[1].action_texts
