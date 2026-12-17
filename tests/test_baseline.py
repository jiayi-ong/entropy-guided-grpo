"""Baseline rollout saving and metric definitions, using the tiny local model."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoModelForCausalLM

from contracts import GameSpec, Trajectory, Transition
from parser.deterministic import QuestionIDParser
from rl_pipeline.baseline import run_rollouts, summarize
from rl_pipeline.models import TransformersPolicy


def transition(feedback: str, before: int, after: int, eig: float, eligible: bool) -> Transition:
    """Build one transition with entropies computed from the surviving counts."""
    return Transition(
        0,
        feedback,
        before,
        after,
        eligible,
        feedback == "correct",
        feedback == "correct",
        "correct_guess" if feedback == "correct" else None,
        math.log2(before),
        math.log2(after),
        eig,
    )


def test_summary_metrics_follow_their_definitions(game: GameSpec) -> None:
    other = GameSpec("other", game.candidates, game.target_id, game.max_moves)
    won = Trajectory(game.game_id, "g", "won")
    won.transitions = [
        transition("yes", 32, 16, 1.0, True),
        transition("repeated", 16, 16, 0.0, False),
        transition("invalid", 16, 16, 0.0, False),
        transition("correct", 16, 16, 0.0, False),
    ]
    lost = Trajectory("other", "g", "lost", end_reason="wrong_guess")
    lost.transitions = [transition("incorrect", 32, 32, 0.0, False)]
    summary = summarize([won, lost], [game, other], move_cost=0.02, information_weight=0.1)
    assert summary["win_rate"] == 0.5
    assert summary["mean_charged_moves"] == (4 + game.max_moves) / 2
    assert summary["actions"] == 5
    assert summary["invalid_per_action"] == pytest.approx(0.2)
    assert summary["repeat_per_action"] == pytest.approx(0.2)
    assert summary["wrong_guess_per_action"] == pytest.approx(0.2)
    assert summary["mean_eig_per_answered"] == 1.0
    assert summary["mean_entropy_drop_per_answered"] == 1.0
    expected_eig_reward = ((1 - 0.02 * 4 + 0.1 * 1.0) + (-0.02 * game.max_moves)) / 2
    assert summary["mean_eig_reward"] == pytest.approx(expected_eig_reward)


def test_run_rollouts_saves_raw_games(tmp_path: Path, assets: Path, tokenizer: Any) -> None:
    rows = json.loads((Path(__file__).parent / "fixtures" / "animals.json").read_text())
    games = [GameSpec(f"g{i}", rows, f"animal-{i:02d}", 3) for i in range(3)]
    policy = TransformersPolicy(
        AutoModelForCausalLM.from_pretrained(assets), tokenizer, greedy=True
    )
    traces = run_rollouts(
        games,
        policy,
        QuestionIDParser(),
        tokenizer,
        label="named",
        out_dir=tmp_path,
        batch_size=2,
        max_action_tokens=1,
        max_context_tokens=2048,
        max_completion_tokens=128,
    )
    saved = [json.loads(line) for line in (tmp_path / "named-games.jsonl").read_text().splitlines()]
    assert [record["game_id"] for record in saved] == ["g0", "g1", "g2"]
    assert all(
        len(r["transitions"]) == len(t.transitions) for r, t in zip(saved, traces, strict=True)
    )
    assert "expected_information_gain" in saved[0]["transitions"][0]
    summary = summarize(traces, games, move_cost=0.02, information_weight=0.1)
    assert summary["games"] == 3


def test_run_rollouts_rejects_a_completion_limit_below_the_worst_case(
    tmp_path: Path, assets: Path, tokenizer: Any
) -> None:
    rows = json.loads((Path(__file__).parent / "fixtures" / "animals.json").read_text())
    games = [GameSpec(f"g{i}", rows, f"animal-{i:02d}", 3) for i in range(3)]
    policy = TransformersPolicy(
        AutoModelForCausalLM.from_pretrained(assets), tokenizer, greedy=True
    )
    with pytest.raises(ValueError, match="completion limit 8"):
        run_rollouts(
            games,
            policy,
            QuestionIDParser(),
            tokenizer,
            label="named",
            out_dir=tmp_path,
            batch_size=2,
            max_action_tokens=1,
            max_context_tokens=2048,
            max_completion_tokens=8,
        )
    assert not (tmp_path / "named-games.jsonl").exists()
