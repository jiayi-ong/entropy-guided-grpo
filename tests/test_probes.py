"""Probe states and exact probe metrics (spec §5.3)."""

import math
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM

from baselines_sft.catalog import catalog_from_candidates
from baselines_sft.controllers import GreedyController
from baselines_sft.demos import controller_demonstrations
from contracts import GameSpec, Scalar, Trajectory
from game_environment.fixtures import load_games
from rl_pipeline.probes import (
    action_logprobs,
    build_probe_states,
    load_probe_states,
    probe_metrics,
    probe_policy,
    save_probe_states,
)

LIMITS: dict[str, Any] = {
    "max_action_tokens": 2,
    "max_context_tokens": 2048,
    "max_completion_tokens": 1024,
}


def demos_for(
    games: list[GameSpec], tokenizer: Any, tmp_path: Path
) -> tuple[list[Trajectory], dict[str, GameSpec]]:
    catalog = catalog_from_candidates(games[0].candidates)
    traces = controller_demonstrations(
        games, GreedyController(catalog, 0), catalog, tokenizer,
        turn_log=tmp_path / "turns.jsonl", label="demo", **LIMITS,
    )  # fmt: skip
    return traces, {game.game_id: game for game in games}


@pytest.fixture
def four_table() -> GameSpec:
    # Catalog order is x, y, z = Q0, Q1, Q2. Greedy asks x first (target a answers yes).
    rows: dict[str, dict[str, Scalar]] = {
        "a": {"x": True, "y": True, "z": False},
        "b": {"x": True, "y": False, "z": False},
        "c": {"x": False, "y": True, "z": False},
        "d": {"x": False, "y": False, "z": True},
    }
    return GameSpec("four", rows, "a", 6)


def test_probe_metrics_hand_values() -> None:
    p = [0.5, 0.25, 0.125]
    metrics = probe_metrics([math.log(v) for v in p], [1.0, 0.5, 0.0], ["Q0", "Q1", "G0"])
    assert metrics["probe_eig"] == pytest.approx(0.625)
    assert metrics["question_mass"] == pytest.approx(0.75)
    assert metrics["conditional_probe_eig"] == pytest.approx(0.625 / 0.75)
    assert metrics["regret"] == pytest.approx(1 - 0.625 / 0.75)
    assert metrics["action_entropy"] == pytest.approx(-sum(v * math.log(v) for v in p))
    assert metrics["invalid_mass"] == pytest.approx(0.125)


def test_conditional_probe_eig_is_nan_without_question_mass() -> None:
    metrics = probe_metrics([math.log(0.5)], [0.0], ["G0"])
    assert math.isnan(metrics["conditional_probe_eig"])


def test_cached_logprobs_equal_full_forward(assets: Path) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets).eval()
    prefix = [1, 1, 3, 2, 1, 1, 9, 2, 1, 1, 1, 4]
    actions = [[3, 2], [10, 2], [5, 6, 2], [7]]
    cached = action_logprobs(model, prefix, actions)
    full = []
    with torch.no_grad():
        for action in actions:
            ids = torch.tensor([prefix + action])
            logprobs = model(input_ids=ids).logits.float().log_softmax(-1)[0]
            full.append(
                sum(logprobs[len(prefix) - 1 + j, token].item() for j, token in enumerate(action))
            )
    assert max(abs(a - b) for a, b in zip(cached, full, strict=True)) < 1e-5


def test_build_probe_states_depths_and_legal_actions(tokenizer: Any, tmp_path: Path) -> None:
    games = load_games(Path("tests/fixtures/animals.json"), seed=2, count=10, max_moves=6)
    demos, by_id = demos_for(games, tokenizer, tmp_path)
    catalog = catalog_from_candidates(games[0].candidates)
    states = build_probe_states(demos, by_id, catalog, source="greedy", count=8, max_depth=3)
    assert [s.depth for s in states] == [0, 1, 2, 3, 0, 1, 2, 3]
    demo_by_game = {d.game_id: d for d in demos}
    for state in states:
        demo = demo_by_game[state.game_id]
        asked = set(demo.action_texts[: state.depth])
        assert not asked & set(state.actions)
        assert sum(a.startswith("Q") for a in state.actions) == len(catalog) - state.depth
        assert sum(a.startswith("G") for a in state.actions) == len(games[0].candidates)
        assert len(state.action_eig) == len(state.actions)
        # The prefix stops right before the next action's tokens.
        cut = len(state.prefix_ids) - len(demo.prompt_ids)
        assert state.prefix_ids == demo.prompt_ids + demo.completion_ids[:cut]
        assert demo.policy_mask[cut] == 1
        if state.depth:
            assert demo.policy_mask[cut - 1] == 0, "The prefix must end with feedback."


def test_probe_eig_uses_survivors_after_the_answers(
    four_table: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    demos, by_id = demos_for([four_table], tokenizer, tmp_path)
    assert demos[0].action_texts[0] == "Q0"
    catalog = catalog_from_candidates(four_table.candidates)
    states = build_probe_states(demos * 2, by_id, catalog, source="greedy", count=2, max_depth=1)
    start, after_x = states
    assert start.actions == ["Q0", "Q1", "Q2", "G0", "G1", "G2", "G3"]
    assert start.action_eig == pytest.approx([1.0, 1.0, 0.8112781, 0, 0, 0, 0])
    # After "x: yes", a and b survive: y splits them (1 bit), z does not (0 bits).
    assert after_x.actions == ["Q1", "Q2", "G0", "G1", "G2", "G3"]
    assert after_x.action_eig == pytest.approx([1.0, 0.0, 0, 0, 0, 0])


def test_build_probe_states_fails_when_too_few_demos_qualify(
    four_table: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    demos, by_id = demos_for([four_table], tokenizer, tmp_path)
    catalog = catalog_from_candidates(four_table.candidates)
    with pytest.raises(ValueError, match="probe states"):
        build_probe_states(demos, by_id, catalog, source="greedy", count=2, max_depth=1)


def test_probe_states_round_trip(four_table: GameSpec, tokenizer: Any, tmp_path: Path) -> None:
    demos, by_id = demos_for([four_table], tokenizer, tmp_path)
    catalog = catalog_from_candidates(four_table.candidates)
    states = build_probe_states(demos * 2, by_id, catalog, source="greedy", count=2, max_depth=1)
    save_probe_states(states, tmp_path / "states.jsonl")
    assert load_probe_states(tmp_path / "states.jsonl") == states


def test_action_probabilities_are_disjoint_events(
    assets: Path, four_table: GameSpec, tokenizer: Any, tmp_path: Path
) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets).eval()
    demos, by_id = demos_for([four_table], tokenizer, tmp_path)
    catalog = catalog_from_candidates(four_table.candidates)
    states = build_probe_states(demos * 2, by_id, catalog, source="greedy", count=2, max_depth=1)
    rows = probe_policy(model, tokenizer, states)
    for row, state in zip(rows, states, strict=True):
        assert sum(math.exp(v) for v in row["logprobs"]) <= 1 + 1e-6
        assert row["invalid_mass"] >= -1e-6
        assert (row["game_id"], row["source"], row["depth"]) == (
            state.game_id,
            state.source,
            state.depth,
        )
