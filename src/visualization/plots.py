"""Charts of finished games, drawn from the tables in `visualization.rollout_tables`.

Every chart has a table next to it in the notebooks, so no value is shown by color alone.
Colors come from the reference palette of the project's data-visualization guide. The
action-type colors were checked in stacking order (adjacent pairs) for color-vision
deficiency (worst OKLab delta E 18.1, target 8) and normal vision (worst 29.0, floor 15).
Six action types cannot all be told apart when any two may touch, so there is no
colored move-by-move grid; the game table's `actions` column shows each game as text.

Figures are created with `matplotlib.figure.Figure`, not `pyplot`, so they hold no global
state: a notebook shows a figure by returning it, and a widget by displaying it.
"""

from typing import Literal

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from visualization.rollout_tables import ACTION_TYPES, END_REASONS

ACTION_COLORS: dict[str, str] = {
    "question": "#00b894",
    "repeated question": "#6a4ce2",
    "unanswerable question": "#ee7fac",
    "correct guess": "#008a17",
    "wrong guess": "#257de0",
    "invalid": "#f2a600",
}
END_REASON_COLORS: dict[str, str] = {
    "correct_guess": "#008a17",
    "wrong_guess": "#257de0",
    "move_limit": "#f47230",
    "token_limit": "#9c9c9c",  # Neutral gray: rare, and not a series of its own.
}
# Two-series charts (for example greedy versus random). Checked for all pairs.
SERIES_COLORS: tuple[str, ...] = ("#257de0", "#f47230")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"


def _style(ax: Axes, value_axis: Literal["x", "y"] = "y") -> None:
    """Quiet axes: hairline grid on the value axis only, no top or right frame."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.grid(axis=value_axis, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT_PRIMARY)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def _label_color(fill: str) -> str:
    """Pick white or near-black text for a label drawn inside a colored fill."""
    red, green, blue = (int(fill.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return TEXT_PRIMARY if luminance > 0.45 else "#ffffff"


def _stacked_shares(
    ax: Axes, shares: pd.DataFrame, colors: dict[str, str], label_min: float = 0.08
) -> None:
    """Draw one horizontal 100% bar per row of `shares`, segments in column order.

    A 2-pixel white edge keeps neighbouring segments apart. A segment's share is written
    inside it only when the segment is wide enough for the text. The legend lists every
    column that occurs in any bar, in stacking order.
    """
    for row_index, (_, row) in enumerate(shares.iterrows()):
        left = 0.0
        for column in shares.columns:
            share = float(row[column])
            if share <= 0:
                continue
            ax.barh(
                row_index,
                share,
                left=left,
                height=0.5,
                color=colors[column],
                edgecolor=SURFACE,
                linewidth=2,
            )
            if share >= label_min:
                ax.text(
                    left + share / 2,
                    row_index,
                    f"{share:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=_label_color(colors[column]),
                )
            left += share
    ax.set_yticks(range(len(shares)), [str(index) for index in shares.index])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.invert_yaxis()
    present = [column for column in shares.columns if (shares[column] > 0).any()]
    ax.legend(
        handles=[Patch(color=colors[column], label=column) for column in present],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=len(present),
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
    )


def plot_action_mix(steps: pd.DataFrame) -> Figure:
    """Share of each action type among all actions, one bar per run.

    Args:
        steps: The move table from `inspect_games`.

    Returns:
        The figure.
    """
    counts = pd.crosstab(steps["run"], steps["action_type"]).reindex(
        columns=list(ACTION_TYPES), fill_value=0
    )
    shares = counts.div(counts.sum(axis=1), axis=0)
    figure = Figure(figsize=(9, 0.6 + 0.45 * len(shares)), layout="constrained")
    ax = figure.subplots()
    _style(ax, value_axis="x")
    _stacked_shares(ax, shares, ACTION_COLORS)
    ax.set_title("What the player did: share of all actions", fontsize=10, loc="left")
    return figure


def plot_end_reasons(games: pd.DataFrame) -> Figure:
    """Share of games ending each way, one bar per run.

    Args:
        games: The game table from `inspect_games`.

    Returns:
        The figure.
    """
    counts = pd.crosstab(games["run"], games["end_reason"]).reindex(
        columns=list(END_REASONS), fill_value=0
    )
    shares = counts.div(counts.sum(axis=1), axis=0)
    figure = Figure(figsize=(9, 0.6 + 0.45 * len(shares)), layout="constrained")
    ax = figure.subplots()
    _style(ax, value_axis="x")
    _stacked_shares(ax, shares, END_REASON_COLORS)
    ax.set_title("How games ended: share of games", fontsize=10, loc="left")
    return figure


def entropy_paths(steps: pd.DataFrame, games: pd.DataFrame, max_moves: int) -> pd.DataFrame:
    """Belief entropy after each move, padded to the move limit, one row per game.

    Column 0 is the entropy before the first move. After a game ends, a won game counts
    as 0 bits (the target is known) and a lost game keeps its final entropy (it never
    identified the target), so every game has a value at every move and they can be
    averaged.

    Args:
        steps: The move table from `inspect_games`.
        games: The game table from `inspect_games`.
        max_moves: The move limit; the paths have max_moves + 1 columns.

    Returns:
        One row per (run, game_id), columns 0..max_moves, values in bits.
    """
    rows = {}
    for (run, game_id), game_steps in steps.groupby(["run", "game_id"], sort=False):
        game_steps = game_steps.sort_values("move")
        path = [float(game_steps["entropy_before"].iloc[0])]
        path += [float(value) for value in game_steps["entropy_after"]]
        won = bool(games.loc[(games["run"] == run) & (games["game_id"] == game_id), "won"].iloc[0])
        if won:
            path[-1] = 0.0
        path += [path[-1]] * (max_moves + 1 - len(path))
        rows[(run, game_id)] = path
    return pd.DataFrame.from_dict(rows, orient="index")


def plot_entropy(steps: pd.DataFrame, games: pd.DataFrame, max_moves: int) -> Figure:
    """Belief entropy over the game: each game (thin) and the mean (thick), per run.

    The gray line is ideal halving: every question splits the survivors evenly, so the
    entropy drops by one bit per move until one candidate is left.

    Args:
        steps: The move table from `inspect_games`.
        games: The game table from `inspect_games`.
        max_moves: The move limit.

    Returns:
        The figure, one panel per run.
    """
    paths = entropy_paths(steps, games, max_moves)
    runs = list(dict.fromkeys(steps["run"]))
    figure = Figure(figsize=(4.2 * len(runs), 3.2), layout="constrained")
    axes = figure.subplots(1, len(runs), sharey=True, squeeze=False)[0]
    moves = list(range(max_moves + 1))
    start = float(paths.iloc[0, 0])
    for ax, run in zip(axes, runs, strict=True):
        _style(ax)
        run_paths = paths.loc[[key for key in paths.index if key[0] == run]]
        for number, (_, path) in enumerate(run_paths.iterrows()):
            ax.plot(
                moves,
                path.to_numpy(),
                color=SERIES_COLORS[0],
                alpha=0.2,
                linewidth=1,
                label="one game" if number == 0 else None,
            )
        mean = run_paths.mean(axis=0).to_numpy()
        ax.plot(
            moves,
            mean,
            color=SERIES_COLORS[0],
            linewidth=2,
            solid_capstyle="round",
            label="mean of all games",
        )
        halving = [max(start - move, 0.0) for move in moves]
        ax.plot(
            moves,
            halving,
            color="#9c9c9c",
            linewidth=1,
            linestyle="--",
            label="ideal halving (1 bit per move)",
        )
        ax.set_title(f"{run} ({len(run_paths)} games)", fontsize=10, loc="left")
        ax.set_xlabel("move")
        ax.set_xlim(0, max_moves + 2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("entropy (bits)")
    axes[-1].legend(
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        loc="upper right",
        facecolor=SURFACE,
        edgecolor="none",
        framealpha=0.9,
    )
    return figure


def plot_moves_used(games: pd.DataFrame, group_column: str, title: str = "Moves used") -> Figure:
    """Share of games won after each number of moves, with lost games at the right.

    Args:
        games: A game table with a `won` and a `moves` column.
        group_column: Column that names the groups to compare (at most two), such as
            "controller". Shares are within each group, so groups of different sizes
            compare fairly.
        title: The chart title.

    Returns:
        The figure.
    """
    groups = list(dict.fromkeys(games[group_column]))
    assert len(groups) <= len(SERIES_COLORS), "Compare at most two groups in one chart."
    labels = [str(m) for m in range(1, int(games["moves"].max()) + 1)] + ["lost"]
    figure = Figure(figsize=(9, 3), layout="constrained")
    ax = figure.subplots()
    _style(ax)
    width = 0.8 / len(groups)
    for offset, (group, color) in enumerate(zip(groups, SERIES_COLORS, strict=False)):
        frame = games[games[group_column] == group]
        won = frame[frame["won"]]
        counts = [int((won["moves"] == m).sum()) for m in range(1, len(labels))]
        counts.append(int((~frame["won"]).sum()))
        shares = [count / len(frame) for count in counts]
        positions = [i + (offset - (len(groups) - 1) / 2) * width for i in range(len(labels))]
        ax.bar(
            positions,
            shares,
            width=width,
            color=color,
            edgecolor=SURFACE,
            linewidth=2,
            label=f"{group} ({len(frame)} games)",
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.set_xlabel("moves used by a won game")
    ax.set_ylabel("share of games")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY)
    return figure


def plot_game_entropy(game_steps: pd.DataFrame, max_moves: int, selected_move: int) -> Figure:
    """Entropy before and after each move of one game, with one move marked.

    Args:
        game_steps: The move-table rows of one game.
        max_moves: The move limit, used as the x-axis range.
        selected_move: The move to mark.

    Returns:
        The figure.
    """
    game_steps = game_steps.sort_values("move")
    moves = [0, *game_steps["move"].tolist()]
    entropy = [float(game_steps["entropy_before"].iloc[0]), *game_steps["entropy_after"]]
    figure = Figure(figsize=(6, 2.4), layout="constrained")
    ax = figure.subplots()
    _style(ax)
    ax.plot(
        moves,
        entropy,
        color=SERIES_COLORS[0],
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        solid_capstyle="round",
    )
    selected = game_steps[game_steps["move"] == selected_move]
    if not selected.empty:
        ax.axvline(selected_move, color="#9c9c9c", linewidth=1)
        ax.plot(
            [selected_move],
            [float(selected["entropy_after"].iloc[0])],
            marker="o",
            markersize=9,
            color=SERIES_COLORS[0],
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
    ax.set_xlim(-0.5, max_moves + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(-0.2, max(entropy) + 0.5)
    ax.set_xlabel("move")
    ax.set_ylabel("entropy (bits)")
    ax.set_title("Belief entropy in this game", fontsize=10, loc="left")
    return figure
