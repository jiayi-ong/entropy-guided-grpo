"""Complete-game scorers. TaskReward has no information term; EIGReward adds one."""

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
