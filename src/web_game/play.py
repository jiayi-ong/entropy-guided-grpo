"""Apply a game's moves through the project's environment and describe each move for the logs.

Both sides of a web game go through play_actions: the player's clicks and an opponent's
recorded actions. So both logs use the environment's own rules (one move per action, a repeat
costs a move, one guess ends the game) and its own bit counts.

The statistics on each log row (design section 3):
- uncertainty before and after the move: log2 of the animals still possible;
- expected: the question's expected information gain (EIG) on the animals still possible
  before it, as the environment computes it (Transition.expected_information_gain);
- actual: entropy before minus entropy after;
- best: the largest EIG any catalog question had on the same animals.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from baselines_sft.controllers import predicate_answer
from contracts import Action, GameSpec, ParseResult, Predicate
from game_environment.beliefs import expected_information_gain_bits
from game_environment.environment import TableGameEnvironment

QUESTION_FEEDBACK = ("yes", "no", "repeated")
GUESS_FEEDBACK = ("correct", "incorrect")


@dataclass(frozen=True)
class PlayerMove:
    """One click of the player: a question (catalog index) or a guess (display index)."""

    ask: int | None = None
    guess: int | None = None

    def __post_init__(self) -> None:
        if (self.ask is None) == (self.guess is None):
            raise ValueError("A move is exactly one of a question or a guess.")


@dataclass(frozen=True)
class LogRow:
    """One move of a game, as the logs show it."""

    move: int  # 1-based.
    # "invalid": the move was neither an answered (or repeated) question nor a listed guess,
    # for example a model reply the parser could not read.
    kind: Literal["question", "guess", "invalid"]
    question: Predicate | None
    guess: str | None  # The guessed animal's display name.
    text: str | None  # The model's raw reply; None for the player and the greedy algorithm.
    feedback: str  # The environment's feedback word.
    before: int  # Animals still possible before the move.
    after: int
    expected_bits: float
    actual_bits: float
    best_bits: float | None  # None for guess and invalid rows.
    repeated: bool
    ruled_out_no_one: bool  # An answered question that left every animal possible.


@dataclass(frozen=True)
class PlayedGame:
    """A game after its moves, finished or not."""

    rows: list[LogRow]
    remaining: tuple[str, ...]  # Animals still possible, in display order.
    done: bool
    end_reason: str | None  # correct_guess, wrong_guess, move_limit, or None while playing.


def player_action(move: PlayerMove, game: GameSpec, catalog: list[Predicate]) -> ParseResult:
    """Turn a click into the environment's action, as a valid parse result.

    Args:
        move: The click.
        game: The game being played; its candidate order is the display order.
        catalog: The question catalog.

    Returns:
        A valid ParseResult carrying the question or the guess.

    Raises:
        ValueError: If the index is out of range.
    """
    if move.ask is not None:
        if not 0 <= move.ask < len(catalog):
            raise ValueError(f"Question index {move.ask} is out of range.")
        return ParseResult("valid", Action(predicate=catalog[move.ask]))
    assert move.guess is not None
    names = list(game.candidates)
    if not 0 <= move.guess < len(names):
        raise ValueError(f"Animal index {move.guess} is out of range.")
    return ParseResult("valid", Action(guess_id=names[move.guess]))


def best_bits(game: GameSpec, survivors: Sequence[str], catalog: list[Predicate]) -> float:
    """The largest expected information gain of any catalog question on the survivors.

    An answered question splits the survivors all one way, so its gain is 0: taking the
    maximum over the whole catalog equals taking it over the questions not yet answered.
    """
    return max(
        expected_information_gain_bits(
            [predicate_answer(question, game.candidates[name]) for name in survivors]
        )
        for question in catalog
    )


def play_actions(
    game: GameSpec,
    actions: Sequence[ParseResult],
    catalog: list[Predicate],
    texts: Sequence[str | None] | None = None,
) -> PlayedGame:
    """Play actions in a fresh environment and build one log row per action.

    Args:
        game: The game.
        actions: The moves in order, as parse results.
        catalog: The question catalog, for the best-question statistic.
        texts: The model's raw reply for each action, or None.

    Returns:
        The played game.

    Raises:
        ValueError: If there are more actions than moves, an action follows the end of the
            game, or texts has a different length.
    """
    if len(actions) > game.max_moves:
        raise ValueError(f"A game has at most {game.max_moves} moves, not {len(actions)}.")
    if texts is not None and len(texts) != len(actions):
        raise ValueError("texts needs one entry per action.")
    environment = TableGameEnvironment(show_remaining=True)
    observation = environment.reset(game)
    rows: list[LogRow] = []
    done = False
    end_reason: str | None = None
    for index, action in enumerate(actions):
        if done:
            raise ValueError(f"Move {index + 1} comes after the game ended.")
        survivors = observation.remaining
        assert survivors is not None, "show_remaining is on, so every observation lists them."
        step = environment.step(action)
        transition = step.transition
        feedback = transition.feedback
        kind: Literal["question", "guess", "invalid"] = (
            "question"
            if feedback in QUESTION_FEEDBACK
            else "guess"
            if feedback in GUESS_FEEDBACK
            else "invalid"
        )
        repeated = feedback == "repeated"
        rows.append(
            LogRow(
                move=transition.turn_index,
                kind=kind,
                question=action.action.predicate if action.action and kind == "question" else None,
                guess=action.action.guess_id if action.action and kind == "guess" else None,
                text=texts[index] if texts is not None else None,
                feedback=feedback,
                before=transition.surviving_before,
                after=transition.surviving_after,
                expected_bits=transition.expected_information_gain,
                actual_bits=transition.entropy_before - transition.entropy_after,
                best_bits=best_bits(game, survivors, catalog) if kind == "question" else None,
                repeated=repeated,
                ruled_out_no_one=(
                    kind == "question"
                    and not repeated
                    and transition.surviving_before == transition.surviving_after
                ),
            )
        )
        observation = step.observation
        done = transition.done
        end_reason = transition.end_reason
    remaining = observation.remaining
    assert remaining is not None
    return PlayedGame(rows, remaining, done, end_reason)


def outcome(played: PlayedGame) -> tuple[bool, int]:
    """Whether the game was won, and the moves it used."""
    return played.end_reason == "correct_guess", len(played.rows)


def verdict(
    player: tuple[bool, int], opponent: tuple[bool, int]
) -> Literal["player", "opponent", "tie"]:
    """Who did better: a win beats a loss; between two wins, fewer moves; else a tie.

    Args:
        player: (won, moves used) for the player.
        opponent: (won, moves used) for the opponent.
    """
    (player_won, player_moves), (opponent_won, opponent_moves) = player, opponent
    if player_won != opponent_won:
        return "player" if player_won else "opponent"
    if not player_won or player_moves == opponent_moves:
        return "tie"
    return "player" if player_moves < opponent_moves else "opponent"
