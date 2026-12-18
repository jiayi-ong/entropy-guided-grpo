"""Scripted demonstrations: controller games written as chat-transcript-v2 trajectories.

A controller (greedy, epsilon-greedy, random) plays each game over the public observation.
Its actions are then turned into ID text ("Q3", "G7") and replayed through the same
`rollout.play_games` code that the model uses, so a demonstration has exactly the tokens,
feedback text and policy mask that a model rollout would have. The replay must reproduce
the controller's transitions; any mismatch fails loudly.
"""

from pathlib import Path
from typing import Any

from baselines_sft.controllers import _CatalogController, play_controller_game
from contracts import Action, GameSpec, GeneratedTurn, Predicate, Trajectory
from parser.deterministic import QuestionIDParser
from rl_pipeline.models import PolicyBackend
from rl_pipeline.rollout import play_games


def action_text(action: Action, game: GameSpec, catalog: list[Predicate]) -> str:
    """Write one action as the ID text the Q-ID parser reads.

    Q-numbers index the catalog and G-numbers index the game's candidates in table order,
    both from 0, as in `public_prompt`.
    """
    if action.predicate is not None:
        return f"Q{catalog.index(action.predicate)}"
    return f"G{list(game.candidates).index(str(action.guess_id))}"


class ReplayPolicy(PolicyBackend):
    """Replays one game's scripted action texts, each followed by the tokenizer's EOS.

    It serves one game at a time. Games with the same candidate table have the same
    prompt (the target is never in the prompt), so a policy serving several games at once
    could not tell from the token prefix which script to continue.
    """

    def __init__(self, tokenizer: Any, script: list[str]) -> None:
        """Args: tokenizer: The run's tokenizer. script: The action texts, in order."""
        self.tokenizer = tokenizer
        self.script = script
        self.position = 0

    def generate_batch(
        self, prefixes: list[list[int]], *, max_new_tokens: int, rollout_ids: list[str]
    ) -> list[GeneratedTurn]:
        """Return the next scripted action; rollout_ids is not needed for a single game."""
        assert len(prefixes) == 1, "ReplayPolicy serves exactly one game."
        assert self.position < len(self.script), "The script ran out before the game ended."
        text = self.script[self.position]
        self.position += 1
        tokens = [
            *self.tokenizer.encode(text, add_special_tokens=False),
            self.tokenizer.eos_token_id,
        ]
        assert len(tokens) <= max_new_tokens, (
            f"{text!r} needs {len(tokens)} tokens with EOS, more than max_new_tokens "
            f"{max_new_tokens}. Raise max_action_tokens."
        )
        return [GeneratedTurn(text, tokens, [0.0] * len(tokens))]


def controller_demonstrations(
    games: list[GameSpec],
    controller: _CatalogController,
    catalog: list[Predicate],
    tokenizer: Any,
    *,
    max_action_tokens: int,
    max_context_tokens: int,
    max_completion_tokens: int,
    turn_log: Path,
    label: str,
    show_remaining: bool = False,
) -> list[Trajectory]:
    """Play each game with the controller, then replay it through the rollout code.

    Args:
        games: The games to play.
        controller: The scripted player.
        catalog: The question catalog; it fixes the Q-numbers in prompts and parsing.
        tokenizer: The run's tokenizer.
        max_action_tokens: As in `play_games`; must fit the longest action plus EOS.
        max_context_tokens: As in `play_games`.
        max_completion_tokens: As in `play_games`.
        turn_log: Where `play_games` appends its turn records.
        label: Prefix of the group IDs (f"{label}-{game_id}").
        show_remaining: Feedback turns list the candidates still possible (as in
            `play_games`). Probe states cut from these demonstrations inherit the list.

    Returns:
        One trajectory per game, in order. Log probabilities are 0.0: a demonstration has
        no sampling probabilities.

    Raises:
        AssertionError: If a replay's transitions differ from the controller's game.
    """
    trajectories = []
    for game in games:
        played = play_controller_game(controller, game)
        script = [action_text(action, game, catalog) for action in played.actions]
        group = f"{label}-{game.game_id}"
        (trace,) = play_games(
            [game],
            ReplayPolicy(tokenizer, script),
            QuestionIDParser(catalog),
            tokenizer,
            group_ids=[group],
            rollout_ids=[f"{group}-0"],
            max_action_tokens=max_action_tokens,
            max_context_tokens=max_context_tokens,
            max_completion_tokens=max_completion_tokens,
            turn_log=turn_log,
            catalog=catalog,
            show_remaining=show_remaining,
        )
        assert trace.transitions == played.transitions, f"{game.game_id}: replay differs."
        trajectories.append(trace)
    return trajectories
