"""The token transcript a game produces, checked against the chat template's own rendering."""

from pathlib import Path
from typing import Any

import pytest

from contracts import GameSpec, GeneratedTurn
from parser.deterministic import QuestionIDParser
from rl_pipeline.models import PolicyBackend
from rl_pipeline.rollout import (
    SYSTEM_MESSAGE,
    check_token_limits,
    feedback_text,
    play_games,
    public_prompt,
)


class TokenScript(PolicyBackend):
    """Returns the given token-ID lists, one per call, in order, for every game in the batch."""

    def __init__(self, tokenizer: Any, actions: list[list[int]]) -> None:
        self.tokenizer = tokenizer
        self.actions = list(actions)

    def generate_batch(
        self, prefixes: list[list[int]], *, max_new_tokens: int, rollout_ids: list[str]
    ) -> list[GeneratedTurn]:
        ids = self.actions.pop(0)
        assert len(ids) <= max_new_tokens
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return [GeneratedTurn(text, list(ids), [-0.5] * len(ids)) for _ in prefixes]


def test_transcript_is_the_chat_template_rendering(
    tmp_path: Path, tokenizer: Any, game: GameSpec
) -> None:
    short = GameSpec(game.game_id, game.candidates, game.target_id, 3)
    q0, q1 = (tokenizer.convert_tokens_to_ids(token) for token in ("Q0", "Q1"))
    eos = tokenizer.eos_token_id
    # Move 1 does not end its turn, move 2 does, move 3 is the final move (a repeat of Q0).
    script = TokenScript(tokenizer, [[q0], [q1, eos], [q0]])
    trace = play_games(
        [short],
        script,
        QuestionIDParser(),
        tokenizer,
        group_ids=["g"],
        rollout_ids=["r"],
        max_action_tokens=2,
        max_context_tokens=2048,
        max_completion_tokens=256,
        turn_log=tmp_path / "turns.jsonl",
    )[0]
    feedback = [transition.feedback for transition in trace.transitions]
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": public_prompt(short)},
        {"role": "assistant", "content": "Q0"},
        {
            "role": "user",
            "content": f"Environment: {feedback[0]}. Moves remaining: 2.\nNext action:",
        },
        {"role": "assistant", "content": "Q1"},
        {
            "role": "user",
            "content": f"Environment: {feedback[1]}. Moves remaining: 1.\nNext action:",
        },
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    expected = tokenizer.encode(rendered, add_special_tokens=False)
    # Nothing is appended after the final move: no <|im_end|>, no feedback.
    assert trace.prompt_ids + trace.completion_ids == expected + [q0]
    first = len(
        tokenizer.encode(feedback_text(feedback[0], 2, chat=True), add_special_tokens=False)
    )
    second = len(
        tokenizer.encode(feedback_text(feedback[1], 1, chat=True), add_special_tokens=False)
    )
    # Move 1: Q0 (policy), then <|im_end|> and feedback (environment).
    # Move 2: Q1 <|im_end|> (policy), then feedback (environment). Move 3: Q0 (policy).
    assert trace.policy_mask == [1] + [0] + [0] * first + [1, 1] + [0] * second + [1]
    assert trace.logprobs == [-0.5 if mask else 0.0 for mask in trace.policy_mask]
    assert trace.end_reason == "move_limit"


def test_worst_case_game_fits_exactly(tmp_path: Path, tokenizer: Any, game: GameSpec) -> None:
    short = GameSpec(game.game_id, game.candidates, game.target_id, 3)
    g31 = tokenizer.convert_tokens_to_ids("G31")
    completion, context = check_token_limits(
        [short],
        tokenizer,
        max_action_tokens=2,
        max_context_tokens=10_000,
        max_completion_tokens=10_000,
    )
    # "G31 G31" is invalid, so the game runs to the move limit and never ends a turn itself.
    trace = play_games(
        [short],
        TokenScript(tokenizer, [[g31, g31]] * 3),
        QuestionIDParser(),
        tokenizer,
        group_ids=["g"],
        rollout_ids=["r"],
        max_action_tokens=2,
        max_context_tokens=context,
        max_completion_tokens=completion,
        turn_log=tmp_path / "turns.jsonl",
    )[0]
    assert trace.end_reason == "move_limit"
    assert len(trace.completion_ids) == completion
    assert len(trace.prompt_ids) + len(trace.completion_ids) == context
    with pytest.raises(ValueError, match="completion limit"):
        check_token_limits(
            [short],
            tokenizer,
            max_action_tokens=2,
            max_context_tokens=context,
            max_completion_tokens=completion - 1,
        )
    with pytest.raises(ValueError, match="context limit"):
        check_token_limits(
            [short],
            tokenizer,
            max_action_tokens=2,
            max_context_tokens=context - 1,
            max_completion_tokens=completion,
        )
