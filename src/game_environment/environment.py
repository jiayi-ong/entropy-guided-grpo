"""A deterministic table game behind the shared environment interface."""

from abc import ABC, abstractmethod

from contracts import GameSpec, Observation, ParseResult, StepResult, Transition
from game_environment.beliefs import belief_entropy_bits, expected_information_gain_bits


class GameEnvironment(ABC):
    """Own game state, answers, and candidate filtering. Do not score rewards."""

    @abstractmethod
    def reset(self, game: GameSpec) -> Observation:
        """Start one fixed game and return public information."""

    @abstractmethod
    def step(self, result: ParseResult) -> StepResult:
        """Apply one interpreted policy action, including invalid actions."""


class TableGameEnvironment(GameEnvironment):
    """Minimal fixture implementation. Extend predicate execution here for Zoo.

    Rules: every action costs one move. Each question may be asked once; a repeat gets
    the feedback "repeated", no answer, and no filtering. A game has one guess: a correct
    guess wins and a wrong guess loses, and either ends the game. Running out of moves
    without guessing is a loss.

    With show_remaining, each observation also lists the candidates still consistent with
    every answer. The list is computed from public answers only, so it is not leakage; it
    takes over the player's state tracking. It is off by default.
    """

    def __init__(self, show_remaining: bool = False) -> None:
        """Args: show_remaining: Put the surviving candidates in every observation."""
        self.show_remaining = show_remaining

    def reset(self, game: GameSpec) -> Observation:
        if game.target_id not in game.candidates or game.max_moves < 1:
            raise ValueError("The game needs a listed target and a positive move limit.")
        self.game = game
        self.remaining = set(game.candidates)
        self.history: list[str] = []
        self.asked: set[tuple[str, object, str]] = set()
        self.done = False
        return self._observation()

    def _observation(self) -> Observation:
        # Table order, not set order: set iteration order changes with PYTHONHASHSEED,
        # which would make transcripts irreproducible.
        remaining = (
            tuple(c for c in self.game.candidates if c in self.remaining)
            if self.show_remaining
            else None
        )
        return Observation(
            self.game.game_id,
            self.game.candidates,
            tuple(self.history),
            self.game.max_moves - len(self.history),
            remaining,
        )

    def step(self, result: ParseResult) -> StepResult:
        if self.done:
            raise RuntimeError("Reset before stepping a finished game.")
        if result.status == "failed":
            raise RuntimeError("A failed parser operation is not a game action.")
        before = len(self.remaining)
        expected_gain = 0.0
        eligible = False
        success = False
        guessed = False
        feedback = {"unsupported": "unknown", "ambiguous": "rephrase", "invalid": "invalid"}.get(
            result.status, "invalid"
        )
        if result.action is not None:
            action = result.action
            if action.guess_id is not None:
                # An unlisted ID is an invalid action, not a guess. A listed ID is the one
                # guess of the game: it ends the game whether it is right or wrong.
                if action.guess_id not in self.game.candidates:
                    feedback = "invalid"
                else:
                    success = action.guess_id == self.game.target_id
                    feedback = "correct" if success else "incorrect"
                    guessed = True
            else:
                predicate = action.predicate
                assert predicate is not None
                rows = self.game.candidates
                # A negated question reveals the same split, so it counts as the same question.
                key = (predicate.attribute, predicate.value, predicate.operator)
                if predicate.operator != "eq" or any(
                    predicate.attribute not in row for row in rows.values()
                ):
                    feedback = "unknown"
                elif key in self.asked:
                    # Each question may be asked once. A repeat costs a move and gets no answer.
                    feedback = "repeated"
                else:
                    self.asked.add(key)
                    eligible = True
                    answer = (rows[self.game.target_id][predicate.attribute] == predicate.value) ^ (
                        predicate.negated
                    )
                    feedback = "yes" if answer else "no"
                    # EIG uses the candidates left before this question is answered.
                    expected_gain = expected_information_gain_bits(
                        [
                            (rows[candidate][predicate.attribute] == predicate.value)
                            ^ predicate.negated
                            for candidate in sorted(self.remaining)
                        ]
                    )
                    self.remaining = {
                        candidate
                        for candidate in self.remaining
                        if (
                            (rows[candidate][predicate.attribute] == predicate.value)
                            ^ predicate.negated
                        )
                        == answer
                    }
        # The parser needs the meaning of earlier questions, not just yes/no answers.
        self.history.append(f"{result.action!r}: {feedback}")
        out_of_moves = len(self.history) == self.game.max_moves
        self.done = guessed or out_of_moves
        reason: str | None = None
        if guessed:
            reason = "correct_guess" if success else "wrong_guess"
        elif out_of_moves:
            reason = "move_limit"
        if self.game.target_id not in self.remaining:
            raise RuntimeError("Candidate filtering removed the true target.")
        transition = Transition(
            len(self.history),
            feedback,
            before,
            len(self.remaining),
            eligible,
            self.done,
            success,
            reason,
            belief_entropy_bits(before),
            belief_entropy_bits(len(self.remaining)),
            expected_gain,
        )
        return StepResult(self._observation(), transition)
