"""chat-transcript-v2 and scripted demonstrations replayed through the real rollout code."""

from pathlib import Path
from typing import Any

import pytest

from baselines_sft.catalog import catalog_from_candidates
from baselines_sft.controllers import EpsilonGreedyController, GreedyController, predicate_answer
from baselines_sft.demos import ReplayPolicy, action_text, controller_demonstrations
from contracts import Action, GameSpec
from game_environment.environment import TableGameEnvironment
from game_environment.fixtures import load_games
from parser.deterministic import parse_id
from rl_pipeline import rollout
from rl_pipeline.rollout import feedback_text

LIMITS: dict[str, Any] = {
    "max_action_tokens": 2,
    "max_context_tokens": 2048,
    "max_completion_tokens": 1024,
}


def fixture_games(count: int = 6) -> list[GameSpec]:
    return load_games(Path("tests/fixtures/animals.json"), seed=3, count=count, max_moves=6)


def test_transcript_version_is_chat_v2() -> None:
    assert rollout.TRANSCRIPT_VERSION == "chat-transcript-v2"


@pytest.mark.parametrize("epsilon", [None, 0.5])
def test_replayed_demonstrations_match_controller_games(
    tokenizer: Any, tmp_path: Path, epsilon: float | None
) -> None:
    games = fixture_games()
    catalog = catalog_from_candidates(games[0].candidates)
    controller = (
        GreedyController(catalog, 0)
        if epsilon is None
        else EpsilonGreedyController(catalog, 0, epsilon=epsilon)
    )
    traces = controller_demonstrations(
        games, controller, catalog, tokenizer, turn_log=tmp_path / "turns.jsonl", label="demo",
        **LIMITS,
    )  # fmt: skip
    assert [t.game_id for t in traces] == [g.game_id for g in games]
    assert all(t.group_id == f"demo-{t.game_id}" for t in traces)
    assert all(t.rollout_id == f"demo-{t.game_id}-0" for t in traces)
    assert all(t.end_reason != "token_limit" for t in traces)
    assert (tmp_path / "turns.jsonl").exists()


def test_every_action_ends_with_eos_and_only_actions_are_masked(
    tokenizer: Any, tmp_path: Path
) -> None:
    games = fixture_games(3)
    catalog = catalog_from_candidates(games[0].candidates)
    traces = controller_demonstrations(
        games, GreedyController(catalog, 0), catalog, tokenizer,
        turn_log=tmp_path / "turns.jsonl", label="demo", **LIMITS,
    )  # fmt: skip
    eos = tokenizer.eos_token_id
    for trace, game in zip(traces, games, strict=True):
        runs: list[tuple[int, list[int]]] = []
        for token, flag in zip(trace.completion_ids, trace.policy_mask, strict=True):
            if runs and runs[-1][0] == flag:
                runs[-1][1].append(token)
            else:
                runs.append((flag, [token]))
        actions = [tokens for flag, tokens in runs if flag == 1]
        assert len(actions) == len(trace.action_texts)
        assert all(tokens[-1] == eos for tokens in actions)
        # Every action closes its own turn, so the environment adds exactly the feedback
        # user turns and never a closing <|im_end|> of its own.
        expected = [
            tokenizer.encode(
                feedback_text(t.feedback, game.max_moves - i - 1, chat=True),
                add_special_tokens=False,
            )
            for i, t in enumerate(trace.transitions[:-1])
        ]
        assert [tokens for flag, tokens in runs if flag == 0] == expected


def test_action_text_round_trips_through_the_id_parser(game: GameSpec) -> None:
    catalog = catalog_from_candidates(game.candidates)
    observation = TableGameEnvironment().reset(game)
    actions = [Action(predicate=p) for p in catalog]
    actions += [Action(guess_id=c) for c in game.candidates]
    for action in actions:
        parsed = parse_id(action_text(action, game, catalog), observation, catalog)
        assert parsed is not None and parsed.action == action


def test_replay_fails_fast_when_an_action_does_not_fit(tokenizer: Any) -> None:
    policy = ReplayPolicy(tokenizer, ["Q1"])
    with pytest.raises(AssertionError, match="max_new_tokens"):
        policy.generate_batch([[0]], max_new_tokens=1, rollout_ids=["r"])


def test_replay_fails_when_the_script_runs_out(tokenizer: Any) -> None:
    policy = ReplayPolicy(tokenizer, ["Q1"])
    policy.generate_batch([[0]], max_new_tokens=2, rollout_ids=["r"])
    with pytest.raises(AssertionError, match="script"):
        policy.generate_batch([[0]], max_new_tokens=2, rollout_ids=["r"])


def test_demonstrations_can_show_the_candidates_still_possible(
    tokenizer: Any, tmp_path: Path
) -> None:
    games = fixture_games(3)
    catalog = catalog_from_candidates(games[0].candidates)
    traces = controller_demonstrations(
        games, GreedyController(catalog, 0), catalog, tokenizer,
        turn_log=tmp_path / "turns.jsonl", label="demo", show_remaining=True, **LIMITS,
    )  # fmt: skip
    for trace, game in zip(traces, games, strict=True):
        # Survivors derived here from the table: rows that agree with the target on every
        # question asked so far.
        target = game.candidates[game.target_id]
        asked = []
        expected = []
        for i, (text, transition) in enumerate(
            zip(trace.action_texts[:-1], trace.transitions[:-1], strict=True)
        ):
            if text.startswith("Q"):
                asked.append(catalog[int(text[1:])])
            labels = [
                f"G{j}"
                for j, row in enumerate(game.candidates.values())
                if all(predicate_answer(q, row) == predicate_answer(q, target) for q in asked)
            ]
            text_turn = feedback_text(
                transition.feedback, game.max_moves - i - 1, chat=True, still_possible=labels
            )
            expected.append(tokenizer.encode(text_turn, add_special_tokens=False))
        runs: list[tuple[int, list[int]]] = []
        for token, flag in zip(trace.completion_ids, trace.policy_mask, strict=True):
            if runs and runs[-1][0] == flag:
                runs[-1][1].append(token)
            else:
                runs.append((flag, [token]))
        assert [tokens for flag, tokens in runs if flag == 0] == expected
