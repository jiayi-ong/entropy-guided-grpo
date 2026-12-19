"""Complete-game scorers.

TaskReward and EIGReward are the original starter scorers. SuccessReward, SpeedReward and
InformationReward implement the main-run arms of the exploratory-notebook design (spec
§5.1): T = 1[success]; B = 1[success] - c*M; I = B + lambda * sum_t delta^(t-1) dH_t / H0;
U = I with delta = 1; S = I with its information term shuffled within each group
(shuffle_information). All arm scorers return the same three components, so their
metrics line up in tables.
"""

import math
import random
from abc import ABC, abstractmethod

from contracts import GameSpec, RewardBreakdown, Trajectory


class RewardCalculator(ABC):
    """Consume authoritative traces without changing environment state."""

    @abstractmethod
    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        """Return named components for one complete game."""


class TaskReward(RewardCalculator):
    """The shared success/move-cost objective with an empty information term.

    A lost game (wrong guess, move limit, or token limit) is charged max_moves, so an
    early wrong guess is never cheaper than using every move.
    """

    def __init__(self, *, move_cost: float = 0.02) -> None:
        self.move_cost = move_cost

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        charged = len(trajectory.transitions) if trajectory.success else game.max_moves
        return RewardBreakdown(
            {
                "success": float(trajectory.success),
                "move_cost": -self.move_cost * charged,
                "information": 0.0,
            }
        )


class EIGReward(RewardCalculator):
    """Task reward plus an expected-information-gain bonus for each new question.

    R = 1[success] - move_cost * charged_moves + weight * sum_t EIG_t,
    where EIG_t is the expected entropy reduction (bits) of question t, computed by the
    environment from the candidates left before it was asked. Only information-eligible
    questions count: a repeated question is rejected by the environment and earns
    nothing. The single guess has EIG 0. The move cost and failure charge are exactly
    TaskReward's, so arms differ only in this term.
    """

    def __init__(self, *, move_cost: float, weight: float) -> None:
        """Set the two reward coefficients. Their shared values live in RunConfig.

        Args:
            move_cost: Reward subtracted per charged move.
            weight: Reward per bit of expected information gain.
        """
        self.task = TaskReward(move_cost=move_cost)
        self.weight = weight

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        components = dict(self.task.score(trajectory, game).components)
        components["information"] = self.weight * sum(
            t.expected_information_gain for t in trajectory.transitions if t.information_eligible
        )
        return RewardBreakdown(components)


class FixtureReward(RewardCalculator):
    """Artificial action-dependent variation for testing an actual GRPO update.

    This rewards a reproducible property of generated text, including invalid
    actions. It has no scientific meaning and must not label a research arm.
    """

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        text = " ".join(trajectory.action_texts)
        return RewardBreakdown({"fixture_only": (sum(map(ord, text)) % 101) / 100.0})


def failure_penalized_moves(trajectory: Trajectory, max_moves: int) -> int:
    """M: the number of moves for a win, and max_moves + 1 for a loss.

    It is the primary metric of the project, so the speed term charges exactly it: a loss
    then always costs more than the slowest win.
    """
    return len(trajectory.transitions) if trajectory.success else max_moves + 1


class SuccessReward(RewardCalculator):
    """Arm T: 1[success] only. It never prefers 5 moves to 15; a reference arm."""

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        return RewardBreakdown(
            {"success": float(trajectory.success), "move_cost": 0.0, "information": 0.0}
        )

    def move_rewards(self, trajectory: Trajectory, game: GameSpec) -> list[float]:
        """Per-move rewards: +1 on the winning guess, 0 on every other move.

        The per-move form of every arm sums to its complete-game return
        (notebooks/experiments/README.md, section 4, "Per-move credit").
        """
        rewards = [0.0] * len(trajectory.transitions)
        if trajectory.success:
            rewards[-1] = 1.0
        return rewards


class SpeedReward(RewardCalculator):
    """Arm B: R = 1[success] - c * M, with M the failure-penalized moves."""

    def __init__(self, *, move_cost: float) -> None:
        """Args: move_cost: c, the reward subtracted per charged move."""
        self.move_cost = move_cost

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        charged = failure_penalized_moves(trajectory, game.max_moves)
        return RewardBreakdown(
            {
                "success": float(trajectory.success),
                "move_cost": -self.move_cost * charged,
                "information": 0.0,
            }
        )

    def move_rewards(self, trajectory: Trajectory, game: GameSpec) -> list[float]:
        """Per-move rewards: -c on every move, +1 on a winning guess.

        A loss is charged max_moves + 1 moves in total, so its last move also carries the
        moves it did not play: -c * (max_moves + 1 - m), with m the moves played. A game
        stopped by the token limit is a loss too (`trajectory.success` is False), so it is
        charged the same way. The sum equals `score().total`
        (notebooks/experiments/README.md, section 4, "Per-move credit").
        """
        played = len(trajectory.transitions)
        assert played >= 1, "A game has at least one move."
        rewards = [-self.move_cost] * played
        if trajectory.success:
            rewards[-1] += 1.0
        else:
            rewards[-1] -= self.move_cost * (game.max_moves + 1 - played)
        return rewards


class InformationReward(RewardCalculator):
    """Arms I (delta < 1) and U (delta = 1): B plus a discounted realized-information bonus.

    information = lambda * sum_t delta^(t-1) * dH_t / H0, where
    - t is the actual move index (1, 2, ...), so wasted moves still delay later bonuses;
    - dH_t = H_before - H_after in bits for an information-eligible question, else 0
      (guesses, repeats, invalid and unsupported actions earn nothing);
    - H0 = log2(candidate count), so the bonus is at most lambda for any game.
    Because sum_t dH_t <= H0, the bonus is bounded, unlike EIGReward's expected-gain sum.
    """

    def __init__(self, *, move_cost: float, weight: float, discount: float) -> None:
        """Set the coefficients.

        Args:
            move_cost: c, as in SpeedReward.
            weight: lambda, the largest possible bonus.
            discount: delta in (0, 1]; 1 gives arm U.

        Raises:
            ValueError: If discount is not in (0, 1].
        """
        if not 0 < discount <= 1:
            raise ValueError(f"The discount must be in (0, 1], got {discount}.")
        self.speed = SpeedReward(move_cost=move_cost)
        self.weight = weight
        self.discount = discount

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        start_entropy = math.log2(len(game.candidates))
        assert start_entropy >= 1, "A game needs at least two candidates."
        bonus = sum(
            self.discount ** (index - 1) * (move.entropy_before - move.entropy_after)
            for index, move in enumerate(trajectory.transitions, start=1)
            if move.information_eligible
        )
        components = dict(self.speed.score(trajectory, game).components)
        components["information"] = self.weight * bonus / start_entropy
        return RewardBreakdown(components)

    def move_rewards(self, trajectory: Trajectory, game: GameSpec) -> list[float]:
        """Per-move rewards: arm B's, plus lambda * delta^(t-1) * dH_t / H0 on move t.

        The bonus is paid on the move whose answer earned it; t is the actual move index,
        as in `score`. The sum equals `score().total` (notebooks/experiments/README.md,
        section 4, "Per-move credit").
        """
        start_entropy = math.log2(len(game.candidates))
        assert start_entropy >= 1, "A game needs at least two candidates."
        rewards = self.speed.move_rewards(trajectory, game)
        for index, move in enumerate(trajectory.transitions, start=1):
            if move.information_eligible:
                gained = move.entropy_before - move.entropy_after
                rewards[index - 1] += (
                    self.weight * self.discount ** (index - 1) * gained / start_entropy
                )
        return rewards


class ConstantReward(RewardCalculator):
    """The same return for every game. Only for E4's equal-return audit; not a research arm."""

    def __init__(self, value: float) -> None:
        """Args: value: The return given to every game."""
        self.value = value

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        return RewardBreakdown({"constant": self.value})

    def move_rewards(self, trajectory: Trajectory, game: GameSpec) -> list[float]:
        """Per-move rewards: the whole return on the last move, 0 on every other move.

        The trainer reads these for its credit log whenever the reward is per-move; they sum
        to the return, as every arm's do. E4 trains per game, so they change no advantage.
        """
        assert trajectory.transitions, "A game has at least one move."
        rewards = [0.0] * len(trajectory.transitions)
        rewards[-1] = self.value
        return rewards


def shuffle_information(
    breakdowns: list[RewardBreakdown], group_ids: list[str], seed: int
) -> list[RewardBreakdown]:
    """Arm S: permute the information term among the members of each group.

    The permutation is uniform, not a derangement. Under a uniform permutation each
    sibling's expected shuffled term equals the group mean, so after GRPO subtracts the
    group mean it carries no information about its own trajectory. A derangement would
    make it anti-correlated with its own trajectory instead. Each group's generator is
    seeded from (seed, group id), so results do not depend on the order of groups.

    Args:
        breakdowns: One complete-game breakdown per trajectory, with an "information" term.
        group_ids: The group of each trajectory; members need not be adjacent.
        seed: The recorded shuffle seed.

    Returns:
        New breakdowns in the input order; only "information" changes.

    Raises:
        ValueError: If the two lists differ in length.
    """
    if len(breakdowns) != len(group_ids):
        raise ValueError("Each breakdown needs a group id.")
    shuffled = [dict(breakdown.components) for breakdown in breakdowns]
    for group in dict.fromkeys(group_ids):
        members = [i for i, g in enumerate(group_ids) if g == group]
        values = [breakdowns[i].components["information"] for i in members]
        random.Random(f"{seed}:{group}").shuffle(values)
        for index, value in zip(members, values, strict=True):
            shuffled[index]["information"] = value
    return [RewardBreakdown(components) for components in shuffled]
