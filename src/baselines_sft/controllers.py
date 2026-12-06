"""Random and greedy-EIG baseline controllers that play over the fixed question catalog.

Both controllers share one guess rule (decision D4) and differ only in how they pick the
next question (decision D3 for random). Controllers see only the public `Observation`;
they never receive the target, the environment, entropy, or rewards. They track the
surviving candidates themselves from the yes/no feedback in the public history.
"""

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass

from contracts import Action, GameSpec, Observation, ParseResult, Predicate, Scalar, Transition
from game_environment.beliefs import expected_information_gain_bits
from game_environment.environment import TableGameEnvironment

# Feedback strings written by TableGameEnvironment into the public history.
QUESTION_FEEDBACK = {"yes": True, "no": False}
INCORRECT_GUESS_FEEDBACK = "incorrect"


def predicate_answer(predicate: Predicate, row: dict[str, Scalar]) -> bool:
    """Answer one equality question for one candidate row.

    Args:
        predicate: The question. Only operator `eq` is used by the catalog.
        row: Attribute name to value for one candidate.

    Returns:
        True if the candidate answers "yes". This mirrors the environment's rule
        `(row[attribute] == value) XOR negated`.
    """
    assert predicate.operator == "eq", f"Unsupported operator {predicate.operator!r}"
    return (row[predicate.attribute] == predicate.value) ^ predicate.negated


class _CatalogController(ABC):
    """Shared state tracking and guess rule; subclasses choose the next question."""

    def __init__(self, catalog: list[Predicate], seed: int, *, guess_at: int = 1) -> None:
        """Store the question list, seed and guess threshold.

        Args:
            catalog: Ordered questions the controller may ask. The order is used to
                break ties and to define "earliest".
            seed: Base seed. The per-game RNG is built from it in `reset`.
            guess_at: Guess a random survivor once at most this many survive. The default
                1 is decision D4 (guess only when one survives); larger values make
                early, sometimes wrong guesses (graded players in E2).

        Raises:
            ValueError: If the catalog is empty or guess_at is below 1.
        """
        if not catalog:
            raise ValueError("The controller needs at least one catalog question")
        if guess_at < 1:
            raise ValueError("guess_at must be at least 1")
        self.catalog = catalog
        self.seed = seed
        self.guess_at = guess_at

    def reset(self, observation: Observation) -> None:
        """Start a new game from its first observation.

        The RNG depends on the seed and the game ID only, so results do not depend on
        the order in which games are played.

        Args:
            observation: The first public observation of the game (empty history).

        Raises:
            AssertionError: If the history is not empty.
        """
        assert not observation.history, "reset needs the first observation of a game"
        self.rng = random.Random(f"{self.seed}:{observation.game_id}")
        # Candidate order is the display order given to the player.
        self._survivors: list[str] = list(observation.candidates)
        self.asked: set[Predicate] = set()
        self.pending: Action | None = None

    @property
    def survivors(self) -> tuple[str, ...]:
        """Candidate IDs the controller still considers possible, in display order.

        Returns:
            A read-only tuple copy of the controller's surviving set.
        """
        return tuple(self._survivors)

    def act(self, observation: Observation) -> ParseResult:
        """Choose the next action.

        Args:
            observation: The current public observation. Its newest history entry is
                the feedback for the action returned by the previous call.

        Returns:
            A `valid` parse result holding either a question or a guess.

        Raises:
            AssertionError: If the feedback is not one the environment writes for the
                previous action, or if no candidate survives.
        """
        self._apply_feedback(observation)
        assert self._survivors, "No candidate survives; the feedback history is inconsistent"
        action = self._choose_action(observation)
        self.pending = action
        return ParseResult("valid", action)

    def _apply_feedback(self, observation: Observation) -> None:
        """Update the surviving set from the newest history entry, if an action is pending.

        Args:
            observation: The current public observation. Its newest history entry is
                the feedback for the pending action.

        Raises:
            AssertionError: If the history is empty, or the feedback is not "yes" or
                "no" after a question, or not "incorrect" after a guess.
        """
        if self.pending is None:
            return
        assert observation.history, "An action was taken but the history is empty"
        # History entries look like "<action repr>: <feedback>"; the feedback is last.
        feedback = observation.history[-1].rsplit(": ", 1)[-1]
        if self.pending.predicate is not None:
            assert feedback in QUESTION_FEEDBACK, f"Unexpected question feedback {feedback!r}"
            predicate = self.pending.predicate
            answer = QUESTION_FEEDBACK[feedback]
            self._survivors = [
                candidate
                for candidate in self._survivors
                if predicate_answer(predicate, observation.candidates[candidate]) == answer
            ]
        else:
            # The shared environment ends the game on any guess, so this branch is not
            # reached there; it keeps the survivor set right for an environment that
            # lets play continue after an "incorrect" guess.
            assert feedback == INCORRECT_GUESS_FEEDBACK, f"Unexpected guess feedback {feedback!r}"
            guess_id = self.pending.guess_id
            assert guess_id is not None, "A pending action without a predicate must be a guess"
            self._survivors.remove(guess_id)

    def _splitting_questions(self, observation: Observation) -> list[Predicate]:
        """List the unasked questions that can still narrow the surviving set.

        A question splits the survivors if some answer "yes" and some answer "no".

        Args:
            observation: The current public observation, used for candidate rows.

        Returns:
            The splitting, unasked catalog questions in catalog order.
        """
        splitting = []
        for predicate in self.catalog:
            if predicate in self.asked:
                continue
            yes_count = sum(
                predicate_answer(predicate, observation.candidates[candidate])
                for candidate in self._survivors
            )
            if 0 < yes_count < len(self._survivors):
                splitting.append(predicate)
        return splitting

    def _choose_action(self, observation: Observation) -> Action:
        """Apply the shared guess rule (D4); otherwise ask a question.

        Args:
            observation: The current public observation.

        Returns:
            A guess if one survivor remains, one move is left, or no unasked question
            splits the survivors; otherwise a question chosen by the subclass.
        """
        if len(self._survivors) == 1:
            return Action(guess_id=self._survivors[0])
        # Checked after the one-survivor case so the default never draws from the RNG here,
        # which keeps every recorded controller result unchanged.
        if len(self._survivors) <= self.guess_at:
            return Action(guess_id=self.rng.choice(self._survivors))
        # The last move must be a guess; a question could not be followed by anything.
        if observation.moves_remaining == 1:
            return Action(guess_id=self.rng.choice(self._survivors))
        splitting = self._splitting_questions(observation)
        # Nothing left can narrow the survivors, so asking would waste moves.
        if not splitting:
            return Action(guess_id=self.rng.choice(self._survivors))
        predicate = self._choose_question(observation, splitting)
        self.asked.add(predicate)
        return Action(predicate=predicate)

    @abstractmethod
    def _choose_question(self, observation: Observation, splitting: list[Predicate]) -> Predicate:
        """Pick the next question; each controller defines its own strategy.

        Args:
            observation: The current public observation.
            splitting: Unasked questions that split the survivors, in catalog order.
                It is never empty.

        Returns:
            The question to ask next.
        """


class RandomController(_CatalogController):
    """Asks a uniformly random unasked catalog question (decision D3)."""

    def _choose_question(self, observation: Observation, splitting: list[Predicate]) -> Predicate:
        """Pick any unasked catalog question, even one that cannot split the survivors.

        Args:
            observation: The current public observation (unused).
            splitting: Unasked questions that split the survivors (unused; D3 allows
                questions that do not split).

        Returns:
            A random unasked catalog question.
        """
        unasked = [predicate for predicate in self.catalog if predicate not in self.asked]
        return self.rng.choice(unasked)


class GreedyController(_CatalogController):
    """Asks the unasked question with the highest expected information gain."""

    def _choose_question(self, observation: Observation, splitting: list[Predicate]) -> Predicate:
        """Pick the question maximising EIG over the current survivors.

        EIG = H(before) - sum_a p(a) H(after | a), computed by
        `expected_information_gain_bits` under the uniform belief over survivors.

        Args:
            observation: The current public observation, used for candidate rows.
            splitting: Unasked questions that split the survivors, in catalog order.

        Returns:
            The question with the highest EIG; the earliest in catalog order on ties.
        """
        best = splitting[0]
        best_gain = -1.0
        for predicate in splitting:
            gain = expected_information_gain_bits(
                [
                    predicate_answer(predicate, observation.candidates[candidate])
                    for candidate in self._survivors
                ]
            )
            # Strict ">" keeps the earliest question on ties.
            if gain > best_gain:
                best, best_gain = predicate, gain
        return best


class EpsilonGreedyController(GreedyController):
    """With probability epsilon ask a random splitting question; otherwise ask greedily.

    The random branch draws only from questions that split the current survivors, so a
    random move still removes at least one candidate but usually less information than
    the greedy one. Epsilon therefore grades the player's question quality from greedy (0)
    to uniformly random among useful questions (1), without the wasted moves of
    `RandomController`. E2 uses these graded players to see how each arm's reward spreads
    within groups.
    """

    def __init__(
        self, catalog: list[Predicate], seed: int, *, epsilon: float, guess_at: int = 1
    ) -> None:
        """Store the settings.

        Args:
            catalog: Ordered questions the controller may ask.
            seed: Base seed for the per-game RNG.
            epsilon: Probability of a random question at each question move.
            guess_at: See `_CatalogController`.

        Raises:
            ValueError: If epsilon is not in [0, 1].
        """
        if not 0 <= epsilon <= 1:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        super().__init__(catalog, seed, guess_at=guess_at)
        self.epsilon = epsilon

    def _choose_question(self, observation: Observation, splitting: list[Predicate]) -> Predicate:
        """Pick a random splitting question with probability epsilon, else the greedy one."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(splitting)
        return super()._choose_question(observation, splitting)


@dataclass
class ControllerGame:
    """The record of one finished controller game.

    Attributes:
        game_id: The game's ID.
        actions: The actions taken, in order.
        transitions: The environment transitions, one per action.
        max_moves: The game's move limit, from its `GameSpec`. A failed game is charged
            one more than this.
    """

    game_id: str
    actions: list[Action]
    transitions: list[Transition]
    max_moves: int

    @property
    def success(self) -> bool:
        """Whether the game was won.

        Returns:
            True if the final transition was a correct guess, otherwise False.
        """
        return bool(self.transitions and self.transitions[-1].success)

    @property
    def actual_moves(self) -> int:
        """Count the actions taken.

        Returns:
            The number of actions in the game.
        """
        return len(self.actions)

    @property
    def failure_penalized_moves(self) -> int:
        """Count moves, charging a failed game one more than the move limit.

        The charge makes a failure rank worse than any success (work plan: with a
        20-move limit the worst success costs 20 and a failure costs M = 21).

        Returns:
            The actual number of moves on success, `max_moves + 1` on failure.
        """
        return self.actual_moves if self.success else self.max_moves + 1


def play_controller_game(controller: _CatalogController, game: GameSpec) -> ControllerGame:
    """Play one full game between a controller and a fresh table environment.

    Args:
        controller: The controller to play. It is reset at the start of the game.
        game: The game. The target is read only by the environment.

    Returns:
        The actions taken and the environment transitions, one per action.
    """
    environment = TableGameEnvironment()
    observation = environment.reset(game)
    controller.reset(observation)
    actions: list[Action] = []
    transitions: list[Transition] = []
    while True:
        result = controller.act(observation)
        assert result.action is not None, "A controller must always return a valid action"
        step = environment.step(result)
        actions.append(result.action)
        transitions.append(step.transition)
        observation = step.observation
        if step.transition.done:
            return ControllerGame(game.game_id, actions, transitions, game.max_moves)
