"""Choose games by a few plays of the start policy: E12's pre-screen of the reserve.

E10 (iteration 3, `results/explore/iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/`)
found that losses concentrate in some games. A game that lost at least once in 4 plays of
the start policy gave a group with a win and a loss in 0.475 of its next 4 plays, against
about 0.2 for all games. E12's mixed group filter refills updates from such games, so
fewer plays are thrown away per update.
"""

from typing import Any

from contracts import GameSpec, Trajectory


def select_games_with_a_loss(
    games: list[GameSpec], traces: list[Trajectory], plays: int
) -> tuple[list[GameSpec], list[dict[str, Any]]]:
    """Keep the games that lost at least once in their pre-screen plays (E10's rule).

    Args:
        games: The screened games, in their manifest order.
        traces: `plays` trajectories per game, game after game, in the order of games.
        plays: Plays per game.

    Returns:
        The kept games, in the order of games, and one row per screened game: game_id,
        wins, plays and selected.

    Raises:
        AssertionError: If the trajectories are not laid out game by game.
    """
    assert len(traces) == plays * len(games), "Every game needs all of its plays."
    kept, rows = [], []
    for index, game in enumerate(games):
        own = traces[index * plays : (index + 1) * plays]
        assert all(trace.game_id == game.game_id for trace in own), "Plays come game by game."
        wins = sum(trace.success for trace in own)
        selected = wins < plays
        rows.append({"game_id": game.game_id, "wins": wins, "plays": plays, "selected": selected})
        if selected:
            kept.append(game)
    return kept, rows
