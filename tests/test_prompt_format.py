"""The Q-ID prompt is rendered in the model's chat format; free-form mode keeps the plain text."""

from typing import Any

import pytest

from contracts import GameSpec
from rl_pipeline.rollout import (
    SYSTEM_MESSAGE,
    check_chat_template,
    feedback_text,
    public_prompt,
    render_prompt,
)


def test_qid_prompt_has_headers_lines_and_closing_instruction(game: GameSpec) -> None:
    text = public_prompt(game)
    columns = list(next(iter(game.candidates.values())))
    assert text.startswith(
        f"## Game\nAnimal deduction game {game.game_id}. You have {game.max_moves} moves.\n\n"
        "## Rules\n"
    )
    assert f"## Questions\nQ0: is {columns[0]} true?\nQ1: is {columns[1]} true?\n" in text
    first_name, first_row = next(iter(game.candidates.items()))
    cells = " ".join(f"{key}={value}" for key, value in first_row.items())
    assert f"## Candidates\nG0: name={first_name} {cells}\n" in text
    assert text.endswith(
        "## Your action\nReply with one action ID only: Q followed by a question number, "
        "or G followed by a candidate number.\n"
    )


def test_render_prompt_wraps_system_and_user_messages(game: GameSpec, tokenizer: Any) -> None:
    rendered = render_prompt(game, tokenizer)
    assert rendered == (
        f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
        f"<|im_start|>user\n{public_prompt(game)}<|im_end|>\n<|im_start|>assistant\n"
    )


def test_free_form_prompt_and_feedback_are_unchanged(game: GameSpec, tokenizer: Any) -> None:
    assert render_prompt(game, tokenizer, free_form=True) == public_prompt(game, free_form=True)
    assert (
        feedback_text("yes", 4, chat=False)
        == "\nEnvironment: yes. Moves remaining: 4.\nNext action:\n"
    )


def test_chat_feedback_turn_matches_the_chat_template(tokenizer: Any) -> None:
    body = "Environment: no. Moves remaining: 3.\nNext action:"
    start = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    whole = start + [
        {"role": "assistant", "content": "Q1"},
        {"role": "user", "content": body},
    ]
    expected = tokenizer.apply_chat_template(whole, tokenize=False, add_generation_prompt=True)
    built = (
        tokenizer.apply_chat_template(start, tokenize=False, add_generation_prompt=True)
        + "Q1"
        + tokenizer.eos_token
        + feedback_text("no", 3, chat=True)
    )
    assert built == expected


def test_non_chatml_template_is_rejected(tokenizer: Any) -> None:
    check_chat_template(tokenizer)  # the fixture's ChatML template passes
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    with pytest.raises(ValueError, match="ChatML"):
        check_chat_template(tokenizer)


def test_hidden_target_does_not_change_rendered_prompt(game: GameSpec, tokenizer: Any) -> None:
    other = GameSpec(game.game_id, game.candidates, "animal-00", game.max_moves)
    assert other.target_id != game.target_id
    assert render_prompt(game, tokenizer) == render_prompt(other, tokenizer)


def test_feedback_lists_the_candidates_still_possible(tokenizer: Any) -> None:
    assert (
        feedback_text("yes", 4, chat=False, still_possible=["G0", "G3"])
        == "\nEnvironment: yes. Moves remaining: 4.\nStill possible: G0 G3.\nNext action:\n"
    )
    body = "Environment: no. Moves remaining: 3.\nStill possible: G7.\nNext action:"
    start = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    whole = start + [
        {"role": "assistant", "content": "Q1"},
        {"role": "user", "content": body},
    ]
    expected = tokenizer.apply_chat_template(whole, tokenize=False, add_generation_prompt=True)
    built = (
        tokenizer.apply_chat_template(start, tokenize=False, add_generation_prompt=True)
        + "Q1"
        + tokenizer.eos_token
        + feedback_text("no", 3, chat=True, still_possible=["G7"])
    )
    assert built == expected
