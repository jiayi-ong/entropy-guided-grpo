"""Shared game-playing logic. No optimizer, GRPO grouping math, or evaluation metrics."""

import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from baselines_sft.catalog import catalog_from_candidates
from contracts import GameSpec, Observation, Predicate, Trajectory
from game_environment.environment import GameEnvironment, TableGameEnvironment
from integration.artifacts import append_json
from parser.base import QuestionParser
from rl_pipeline.models import PolicyBackend

# Q-ID mode renders the prompt and feedback with the model's chat template (v2).
# Free-form mode keeps the plain transcript of plain-transcript-v1.
TRANSCRIPT_VERSION = "chat-transcript-v2"
# The same transcript, except each feedback turn also lists the candidates still possible
# (the show_remaining option). Runs record it so the two protocols are never mixed up.
REMAINING_TRANSCRIPT_VERSION = "chat-transcript-v2-remaining"

# Measured as format C2 in docs/findings-2026-12-06-policy-context.md; do not reword
# without a new probe, because the wording changes how often the base model answers
# with a valid action.
SYSTEM_MESSAGE = (
    "You are playing an animal deduction game. Reply to every message with exactly one "
    "action ID and nothing else: Q followed by a question number asks that question; "
    "G followed by a candidate number is your one guess."
)


def _question_label(predicate: Predicate) -> str:
    """Short prompt wording for one catalog question, mirroring the table's key=value cells."""
    if type(predicate.value) is bool:
        return f"is {predicate.attribute} {str(predicate.value).lower()}?"
    return f"is {predicate.attribute} {predicate.value}?"


def public_prompt(
    game: GameSpec,
    *,
    free_form: bool = False,
    catalog: list[Predicate] | None = None,
    definitions: dict[str, str] | None = None,
) -> str:
    """Render the original table. The target and surviving set are never rendered.

    In Q-ID mode the question list is the question catalog, so Qi in the prompt is the
    same question the Q-ID parser reads for Qi. The text has one header per section and
    one line per question and candidate; it becomes the user message of the chat prompt
    (see render_prompt). In free-form mode no Q-IDs are listed and the text is the plain
    prompt of plain-transcript-v1.

    Args:
        game: The game to render.
        free_form: Ask for one free-text question instead of a Q-ID.
        catalog: Q-ID mode only. The parser's question catalog. None builds it from the
            table, which only works when every attribute is Boolean (the CI fixture).
        definitions: Free-form mode only. Attribute name to plain-English definition,
            shown so the model knows what each column means. None shows no definitions.

    Returns:
        The prompt text.

    Raises:
        ValueError: If catalog is None and the table has a non-Boolean attribute, or if
            definitions is given but misses one of the table's columns.
    """
    if not free_form:
        # Building the catalog from the table fails fast on numeric columns, so a Zoo
        # prompt can never silently list Q-numbers that the parser reads differently.
        listed = catalog if catalog is not None else catalog_from_candidates(game.candidates)
        question_lines = "\n".join(
            f"Q{i}: {_question_label(predicate)}" for i, predicate in enumerate(listed)
        )
        candidate_lines = "\n".join(
            f"G{i}: name={name} " + " ".join(f"{key}={value}" for key, value in attributes.items())
            for i, (name, attributes) in enumerate(game.candidates.items())
        )
        return (
            "## Game\n"
            f"Animal deduction game {game.game_id}. You have {game.max_moves} moves.\n\n"
            "## Rules\n"
            "Each question may be asked only once; a repeated question uses a move and gets "
            "no answer.\n"
            "You get one guess, using exactly G plus the listed number. A correct guess wins "
            "and a wrong guess loses; either ends the game.\n"
            "Output exactly one action, with no explanation. Feedback will follow between "
            "actions.\n\n"
            f"## Questions\n{question_lines}\n\n"
            f"## Candidates\n{candidate_lines}\n\n"
            "## Your action\nReply with one action ID only: Q followed by a question number, "
            "or G followed by a candidate number.\n"
        )
    columns = list(next(iter(game.candidates.values())))
    questions = "Ask one yes/no question."
    if definitions is not None:
        missing = [column for column in columns if column not in definitions]
        if missing:
            raise ValueError(f"No definition for attribute(s) {missing}")
        questions += "\nAttributes: " + "; ".join(
            f"{column}: {definitions[column]}" for column in columns
        )
    rows = "\n".join(
        f"G{i} {name} " + " ".join(f"{key}={value}" for key, value in attributes.items())
        for i, (name, attributes) in enumerate(game.candidates.items())
    )
    return (
        f"Animal deduction game {game.game_id}. You have {game.max_moves} moves.\n"
        f"{questions}\nEach question may be asked only once; a repeated question uses a move "
        "and gets no answer.\nYou get one guess, using exactly G plus the listed number. "
        "A correct guess wins and a wrong guess loses; either ends the game.\n"
        "Output exactly one action, with no explanation. Feedback will follow between actions.\n"
        f"Public candidate table:\n{rows}\nNext action:\n"
    )


def render_prompt(
    game: GameSpec,
    tokenizer: Any,
    *,
    free_form: bool = False,
    catalog: list[Predicate] | None = None,
    definitions: dict[str, str] | None = None,
) -> str:
    """Render the text the policy reads before its first action.

    In Q-ID mode the prompt is a chat: the system message, then public_prompt as the
    user message, then the opening of the assistant's turn, all through the tokenizer's
    chat template. The probes found that an instruct model given the plain text without
    its chat template mostly fails to answer with a valid action. Free-form mode keeps
    the plain text, so its runs stay comparable with earlier free-form runs.

    Args:
        game: The game to render.
        tokenizer: The policy's tokenizer; its chat template is used in Q-ID mode.
        free_form: Ask for one free-text question instead of a Q-ID.
        catalog: Q-ID mode only. Passed to public_prompt.
        definitions: Free-form mode only. Passed to public_prompt.

    Returns:
        The prompt text, ending where the policy's first action begins.
    """
    text = public_prompt(game, free_form=free_form, catalog=catalog, definitions=definitions)
    if free_form:
        return text
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": text},
    ]
    rendered: str = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return rendered


def _chat_user_turn(body: str) -> str:
    """A new user turn after a closed assistant turn, then the opening of the next one.

    This is the text ChatML puts after an assistant message's <|im_end|>.
    """
    return f"\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"


def feedback_text(
    feedback: str,
    moves_remaining: int,
    *,
    chat: bool,
    still_possible: list[str] | None = None,
) -> str:
    """The environment's text after a non-final move.

    The wording is the same in both modes. In chat mode it is a user turn that follows
    the assistant's closed action turn and opens the next assistant turn.

    Args:
        feedback: The environment's feedback word, such as "yes" or "repeated".
        moves_remaining: Moves left after this move.
        chat: Wrap the text as a chat turn (Q-ID mode).
        still_possible: The G labels of the candidates still consistent with the answers,
            in table order, shown on their own line. None shows no list (the default
            protocol).

    Returns:
        The text appended to the transcript, with mask 0.
    """
    body = f"Environment: {feedback}. Moves remaining: {moves_remaining}.\n"
    if still_possible is not None:
        body += f"Still possible: {' '.join(still_possible)}.\n"
    body += "Next action:"
    if chat:
        return _chat_user_turn(body)
    return f"\n{body}\n"


def check_chat_template(tokenizer: Any) -> None:
    """Stop if the tokenizer's chat template is not the ChatML layout feedback_text assumes.

    play_games builds the transcript piece by piece instead of re-rendering the whole
    conversation each move, so it relies on ChatML: an action ends with <|im_end|> and
    the feedback turn is exactly _chat_user_turn. This check renders a short conversation
    both ways and requires the same text.

    Args:
        tokenizer: The policy's tokenizer.

    Raises:
        ValueError: If the end-of-turn token or the template differs from ChatML.
    """
    if tokenizer.eos_token != "<|im_end|>":
        raise ValueError(
            f"Q-ID mode needs a ChatML tokenizer whose eos token is <|im_end|>, "
            f"got {tokenizer.eos_token!r}"
        )
    start = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    whole = start + [
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "f"},
    ]
    built = (
        tokenizer.apply_chat_template(start, tokenize=False, add_generation_prompt=True)
        + "A<|im_end|>"
        + _chat_user_turn("f")
    )
    expected = tokenizer.apply_chat_template(whole, tokenize=False, add_generation_prompt=True)
    if built != expected:
        raise ValueError(
            "Q-ID mode needs a ChatML chat template: rendering a conversation piece by "
            f"piece gave {built!r}, the template gave {expected!r}"
        )


# Every feedback word TableGameEnvironment gives without ending the game. A correct or
# incorrect guess ends the game, and nothing is appended after a game's final move.
NON_FINAL_FEEDBACK: tuple[str, ...] = ("yes", "no", "repeated", "invalid", "unknown", "rephrase")


def check_token_limits(
    games: list[GameSpec],
    tokenizer: Any,
    *,
    max_action_tokens: int,
    max_context_tokens: int,
    max_completion_tokens: int,
    free_form: bool = False,
    catalog: list[Predicate] | None = None,
    definitions: dict[str, str] | None = None,
    show_remaining: bool = False,
) -> tuple[int, int]:
    """Stop before playing if the longest possible game would hit a token limit.

    A game cut short by a token limit ends with "token_limit" instead of its real outcome,
    which would silently change rewards. The worst case of one game uses every move, each
    action uses the full action cap and never ends its own turn (so in chat mode the
    environment appends <|im_end|> after every non-final move), and each feedback turn has
    the longest feedback word for its "Moves remaining" number:

        completion = max_moves * max_action_tokens
                     + (max_moves - 1) * (1 in chat mode, else 0)
                     + sum over n = max_moves - 1, ..., 1 of the longest feedback turn
        context    = prompt tokens + completion

    The feedback words are those of TableGameEnvironment (NON_FINAL_FEEDBACK). The longest
    one, "rephrase", answers only an ambiguous action, which the Q-ID parser never reports,
    so in Q-ID mode the bound can be up to max_moves - 1 tokens larger than needed.

    With show_remaining, each feedback turn of the worst case lists every candidate of
    the game. That happens when no action filters anything (repeats, invalid actions, or
    questions every candidate answers the same way), and no list can be longer.

    Args:
        games: The games to be played.
        tokenizer: The policy's tokenizer.
        max_action_tokens: Token cap for each action.
        max_context_tokens: Token limit for the prompt plus the transcript.
        max_completion_tokens: Token limit for the transcript (actions and feedback).
        free_form: Free-form mode (plain prompt and feedback).
        catalog: Q-ID mode only. Passed to render_prompt.
        definitions: Free-form mode only. Passed to render_prompt.
        show_remaining: Feedback turns list the candidates still possible (as in
            play_games).

    Returns:
        The worst case over the games, as (completion tokens, context tokens).

    Raises:
        ValueError: If either limit is below the worst case.
    """
    chat = not free_form
    worst_completion = 0
    worst_context = 0
    for game in games:
        everyone = [f"G{i}" for i in range(len(game.candidates))] if show_remaining else None
        feedback_tokens = sum(
            max(
                len(
                    tokenizer.encode(
                        feedback_text(word, remaining, chat=chat, still_possible=everyone),
                        add_special_tokens=False,
                    )
                )
                for word in NON_FINAL_FEEDBACK
            )
            for remaining in range(game.max_moves - 1, 0, -1)
        )
        completion = (
            game.max_moves * max_action_tokens
            + (game.max_moves - 1) * (1 if chat else 0)
            + feedback_tokens
        )
        prompt = render_prompt(
            game, tokenizer, free_form=free_form, catalog=catalog, definitions=definitions
        )
        context = len(tokenizer.encode(prompt, add_special_tokens=False)) + completion
        worst_completion = max(worst_completion, completion)
        worst_context = max(worst_context, context)
    if max_completion_tokens < worst_completion:
        raise ValueError(
            f"completion limit {max_completion_tokens} is below the worst-case game, which "
            f"needs {worst_completion} tokens"
        )
    if max_context_tokens < worst_context:
        raise ValueError(
            f"context limit {max_context_tokens} is below the worst-case game, which "
            f"needs {worst_context} tokens"
        )
    return worst_completion, worst_context


def play_games(
    games: list[GameSpec],
    policy: PolicyBackend,
    parser: QuestionParser,
    tokenizer: Any,
    *,
    group_ids: list[str],
    rollout_ids: list[str],
    max_action_tokens: int,
    max_context_tokens: int,
    max_completion_tokens: int,
    turn_log: Path,
    free_form: bool = False,
    catalog: list[Predicate] | None = None,
    definitions: dict[str, str] | None = None,
    show_remaining: bool = False,
    environment_factory: Callable[[], GameEnvironment] | None = None,
) -> list[Trajectory]:
    """Play a batch of independent games; evaluation may pass one game per group.

    Exact token prefixes grow by appending generated IDs and encoded feedback.
    No text decoding/re-encoding can silently rewrite earlier policy tokens.
    Completed history is flushed to disk; only the current batch stays in RAM.
    catalog and definitions are passed to render_prompt; give the Q-ID parser the same
    catalog so the prompt's Q-numbers are the parser's.

    In Q-ID mode the transcript is the chat template's rendering of the conversation. The
    end-of-turn token <|im_end|> is part of the action: when the policy writes it, it is
    sampled and trained (mask 1). When the policy stops at the action-token cap without
    it, the environment closes the turn by appending <|im_end|> with mask 0 before the
    feedback turn. Nothing is appended after a game's final move.

    With show_remaining, every feedback turn also lists the G labels of the candidates
    still consistent with the answers (REMAINING_TRANSCRIPT_VERSION). The list comes from
    the environment's public observation. The default environment is
    TableGameEnvironment(show_remaining=show_remaining); a custom environment_factory must
    agree with show_remaining, which is checked at reset.
    """
    if not (len(games) == len(group_ids) == len(rollout_ids)):
        raise ValueError("Each game needs a group and rollout ID.")
    chat = not free_form
    if chat:
        check_chat_template(tokenizer)
    environments = [
        environment_factory()
        if environment_factory is not None
        else TableGameEnvironment(show_remaining=show_remaining)
        for _ in games
    ]
    observations: list[Observation] = [
        env.reset(game) for env, game in zip(environments, games, strict=True)
    ]
    if any((observation.remaining is not None) != show_remaining for observation in observations):
        raise ValueError("The environment and show_remaining disagree on showing survivors.")
    traces = [
        Trajectory(
            game.game_id,
            group,
            rollout,
            prompt_ids=tokenizer.encode(
                render_prompt(
                    game,
                    tokenizer,
                    free_form=free_form,
                    catalog=catalog,
                    definitions=definitions,
                ),
                add_special_tokens=False,
            ),
        )
        for game, group, rollout in zip(games, group_ids, rollout_ids, strict=True)
    ]
    if any(len(trace.prompt_ids) >= max_context_tokens for trace in traces):
        raise ValueError("The full initial table does not fit. Increase the context limit.")
    active = list(range(len(games)))
    try:
        while active:
            ready = []
            limits = []
            for index in active:
                trace = traces[index]
                available = min(
                    max_context_tokens - len(trace.prompt_ids) - len(trace.completion_ids),
                    max_completion_tokens - len(trace.completion_ids),
                )
                if available < 1:
                    trace.end_reason = "token_limit"
                else:
                    ready.append(index)
                    limits.append(available)
            if not ready:
                break
            started = time.perf_counter()
            generated = policy.generate_batch(
                [traces[i].prompt_ids + traces[i].completion_ids for i in ready],
                max_new_tokens=min(max_action_tokens, min(limits)),
                rollout_ids=[traces[i].rollout_id for i in ready],
            )
            generated_seconds = time.perf_counter() - started
            started = time.perf_counter()
            results = parser.parse_batch(
                [turn.text for turn in generated], [observations[i] for i in ready]
            )
            append_json(
                turn_log,
                {
                    "event": "rollout_wave",
                    "active_games": len(ready),
                    "generation_seconds": generated_seconds,
                    "parser_seconds": time.perf_counter() - started,
                    **policy.batch_stats(),
                },
            )
            next_active = []
            for index, turn, parsed in zip(ready, generated, results, strict=True):
                trace = traces[index]
                input_tokens = len(trace.prompt_ids) + len(trace.completion_ids)
                trace.action_texts.append(turn.text)
                trace.completion_ids.extend(turn.token_ids)
                trace.policy_mask.extend([1] * len(turn.token_ids))
                trace.logprobs.extend(turn.logprobs)
                record: dict[str, object] = {
                    "game_id": trace.game_id,
                    "group_id": trace.group_id,
                    "rollout_id": trace.rollout_id,
                    "turn_index": len(trace.action_texts),
                    "generated": asdict(turn),
                    "input_tokens": input_tokens,
                    "parse": asdict(parsed),
                }
                if parsed.status == "failed":
                    record["outcome_status"] = "incomplete_parser"
                    append_json(turn_log, record)
                    raise RuntimeError(parsed.message)
                step = environments[index].step(parsed)
                observations[index] = step.observation
                trace.transitions.append(step.transition)
                trace.end_reason = step.transition.end_reason
                record["transition"] = asdict(step.transition)
                append_json(turn_log, record)
                trace.turns.append(record)
                if not step.transition.done:
                    # Close the action turn if the policy did not, so the transcript stays
                    # exactly the chat template's rendering of the conversation.
                    closing = (
                        [tokenizer.eos_token_id]
                        if chat and turn.token_ids[-1] != tokenizer.eos_token_id
                        else []
                    )
                    shown = step.observation.remaining
                    # G labels number the candidates in table order, as in the prompt.
                    still_possible = (
                        None
                        if shown is None
                        else [
                            f"G{i}"
                            for i, candidate in enumerate(games[index].candidates)
                            if candidate in shown
                        ]
                    )
                    feedback = closing + tokenizer.encode(
                        feedback_text(
                            step.transition.feedback,
                            step.observation.moves_remaining,
                            chat=chat,
                            still_possible=still_possible,
                        ),
                        add_special_tokens=False,
                    )
                    room = min(
                        max_context_tokens - len(trace.prompt_ids) - len(trace.completion_ids),
                        max_completion_tokens - len(trace.completion_ids),
                    )
                    if len(feedback) >= room:
                        trace.end_reason = "token_limit"
                    else:
                        trace.completion_ids.extend(feedback)
                        trace.policy_mask.extend([0] * len(feedback))
                        trace.logprobs.extend([0.0] * len(feedback))
                        next_active.append(index)
            active = next_active
    finally:
        # The policy may keep a cache for these games; the next call starts clean.
        policy.release()
    return traces
