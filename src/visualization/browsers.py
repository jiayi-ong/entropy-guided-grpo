"""Interactive browsers for notebooks: pick a game and a move, or an audit question.

They only display tables already built by `visualization.rollout_tables` and
`visualization.parser_audit_tables`; they compute nothing new. Widget output is not
saved in the notebook file, so every browser has static tables next to it.

Each browser is a small class: it builds its widgets, and its `render` method draws the
current selection into an output area. `render` is a plain method so tests can call it
without a display.
"""

import html
from io import BytesIO
from typing import Any

import ipywidgets as widgets
import pandas as pd
from IPython.display import HTML, Image, display
from matplotlib.figure import Figure

from contracts import Predicate
from visualization.parser_audit_tables import question_detail
from visualization.plots import plot_game_entropy

# Move-table columns shown for the whole game; the zoom-in shows every column.
MOVE_COLUMNS: tuple[str, ...] = (
    "move",
    "text",
    "parse_status",
    "parsed_action",
    "feedback",
    "survivors_before",
    "survivors_after",
    "eig",
    "r_total",
)


def show_figure(figure: Figure) -> None:
    """Display a figure as a PNG image.

    The figures are made without `pyplot`, so they are turned into an image explicitly
    instead of relying on the notebook's plotting backend.
    """
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=100)
    display(Image(data=buffer.getvalue()))


def _show_table(frame: pd.DataFrame) -> None:
    """Display a table without cutting long text or hiding rows."""
    with pd.option_context(
        "display.max_colwidth", None, "display.max_rows", None, "display.max_columns", None
    ):
        display(frame)


def move_zoom(step: pd.Series) -> pd.DataFrame:
    """Lay out every field of one move as a two-column table, grouped for reading.

    Args:
        step: One row of the move table.

    Returns:
        A table with a "field" index and one "value" column.
    """
    eliminated = sorted(
        set(filter(None, str(step["remaining_before"]).split(", ")))
        - set(filter(None, str(step["remaining_after"]).split(", ")))
    )
    fields = {
        "player text (exact)": repr(step["text"]),
        "parse status": step["parse_status"],
        "parse message": step["parse_message"],
        "parsed action": step["parsed_action"],
        "environment feedback": step["feedback"],
        "action type": step["action_type"],
        "survivors before → after": f"{step['survivors_before']} → {step['survivors_after']}",
        "eliminated by this move": ", ".join(eliminated),
        "survivors after": step["remaining_after"],
        "entropy before → after (bits)": (
            f"{step['entropy_before']:.3f} → {step['entropy_after']:.3f}"
        ),
        "expected information gain (bits)": f"{step['eig']:.3f}",
        "counts for the information term": step["information_eligible"],
        "reward: move cost": f"{step['r_move_cost']:+.4f}",
        "reward: information": f"{step['r_information']:+.4f}",
        "reward: outcome (last move only)": f"{step['r_outcome']:+.4f}",
        "reward: this move in total": f"{step['r_total']:+.4f}",
        "moves left after this move": step["moves_left"],
    }
    if pd.notna(step["input_tokens"]):
        fields["prompt tokens"] = int(step["input_tokens"])
        fields["log probability of the text"] = f"{step['logprob']:.3f}"
    return pd.DataFrame({"value": fields}).rename_axis("field")


def show_game_move(
    steps: pd.DataFrame,
    games: pd.DataFrame,
    *,
    run: str,
    game_id: str,
    move: int,
    max_moves: int,
) -> None:
    """Show one game and one of its moves as static tables and a chart, without widgets.

    This is what the game browser draws for a selection. Calling it directly works in
    any notebook front end, including ones that cannot draw widgets, and its output is
    saved with the notebook.

    Args:
        steps: The move table from `inspect_games`.
        games: The game table from `inspect_games`.
        run: The run label, as in the tables' `run` column.
        game_id: The game to show.
        move: The move to show in detail (1 for the first move).
        max_moves: The move limit, for the entropy chart.

    Raises:
        ValueError: If the run and game are not in the tables, or the game has no such
            move. The message lists what is available.
    """
    chosen = games[(games["run"] == run) & (games["game_id"] == game_id)]
    if len(chosen) != 1:
        runs = sorted(set(games["run"]))
        raise ValueError(f"No game {game_id!r} in run {run!r}. Runs: {runs}")
    game_steps = steps[(steps["run"] == run) & (steps["game_id"] == game_id)].sort_values("move")
    if move not in set(game_steps["move"]):
        raise ValueError(f"Game {game_id!r} has moves 1 to {len(game_steps)}, not {move}.")
    step = game_steps[game_steps["move"] == move].iloc[0]
    display(HTML("<b>Game summary</b>"))
    _show_table(chosen.iloc[0].drop("actions").to_frame().T)
    display(HTML("<b>All moves</b> (▶ marks the move shown below)"))
    moves = game_steps[list(MOVE_COLUMNS)].copy()
    moves.insert(0, "", ["▶" if number == move else "" for number in moves["move"]])
    _show_table(moves.set_index("move"))
    display(HTML(f"<b>Move {move} in detail</b>"))
    _show_table(move_zoom(step))
    show_figure(plot_game_entropy(game_steps, max_moves, move))


class GameBrowser:
    """Pick a run, a game and a move, and see the game summary and the move in detail."""

    def __init__(self, steps: pd.DataFrame, games: pd.DataFrame, max_moves: int) -> None:
        """Build the widgets.

        Args:
            steps: The move table from `inspect_games`.
            games: The game table from `inspect_games`.
            max_moves: The move limit, for the entropy chart.
        """
        self.steps = steps
        self.games = games
        self.max_moves = max_moves
        self.run = widgets.Dropdown(description="run", options=list(dict.fromkeys(games["run"])))
        self.outcome = widgets.ToggleButtons(
            description="games", options=["all", "won", "lost"], value="all"
        )
        self.game = widgets.Dropdown(description="game", layout=widgets.Layout(width="70%"))
        self.move = widgets.IntSlider(description="move", min=1, max=1, value=1)
        self.output = widgets.Output()
        # True while the slider is being reset for a new game, so the reset itself does
        # not draw a half-updated selection.
        self._resetting_slider = False
        self.run.observe(self._refresh_games, names="value")
        self.outcome.observe(self._refresh_games, names="value")
        self.game.observe(self._refresh_moves, names="value")
        self.move.observe(self._on_move, names="value")
        self._refresh_games()

    def _refresh_games(self, _: Any = None) -> None:
        """Fill the game list for the chosen run and outcome filter."""
        frame = self.games[self.games["run"] == self.run.value]
        if self.outcome.value != "all":
            frame = frame[frame["won"] == (self.outcome.value == "won")]
        self.game.options = [
            (
                f"{row.game_id} · {'won' if row.won else 'lost'} ({row.end_reason}) · "
                f"{row.moves} moves · target {row.target_row} {row.target}",
                row.game_id,
            )
            for row in frame.itertuples()
        ]
        if not self.game.options:
            self.output.clear_output()
            with self.output:
                print("No games match this filter.")

    def _refresh_moves(self, _: Any = None) -> None:
        """Reset the move slider to the chosen game's length."""
        if self.game.value is None:
            return
        self._resetting_slider = True
        self.move.value = 1
        self.move.max = int(self._game_row()["moves"])
        self._resetting_slider = False
        self.render()

    def _on_move(self, _: Any = None) -> None:
        """Draw the newly chosen move, unless the slider is being reset."""
        if not self._resetting_slider:
            self.render()

    def _game_row(self) -> pd.Series:
        """Return the game-table row of the chosen game."""
        chosen = self.games[
            (self.games["run"] == self.run.value) & (self.games["game_id"] == self.game.value)
        ]
        assert len(chosen) == 1, (self.run.value, self.game.value)
        return chosen.iloc[0]

    def render(self) -> None:
        """Draw the chosen game and move into the output area."""
        self.output.clear_output(wait=True)
        with self.output:
            show_game_move(
                self.steps,
                self.games,
                run=self.run.value,
                game_id=self.game.value,
                move=self.move.value,
                max_moves=self.max_moves,
            )

    def widget(self) -> widgets.VBox:
        """Return the browser, ready to display as a notebook cell's last line."""
        return widgets.VBox(
            [widgets.HBox([self.run, self.outcome]), self.game, self.move, self.output]
        )


def show_question(
    records: list[dict[str, Any]],
    table: pd.DataFrame,
    *,
    question_id: str,
    catalog: list[Predicate],
    definitions: dict[str, str],
    repeats: pd.DataFrame | None = None,
) -> None:
    """Show how the parser read one audit question, as static tables, without widgets.

    This is what the question browser draws for a selection. Calling it directly works
    in any notebook front end, and its output is saved with the notebook.

    Args:
        records: The audit records.
        table: The output of `audit_table` for the same records.
        question_id: The audit question to show, such as "dev-001".
        catalog: The question catalog, for the Q-numbers.
        definitions: Attribute definitions, for the catalog wording.
        repeats: The output of `repeat_table`, or None before the repeat runs.

    Raises:
        ValueError: If no record has this ID. The message gives the first and last IDs.
    """
    matches = [record for record in records if record["id"] == question_id]
    if len(matches) != 1:
        raise ValueError(
            f"No audit question {question_id!r}. IDs run from {records[0]['id']!r} "
            f"to {records[-1]['id']!r}."
        )
    record = matches[0]
    row = table[table["id"] == question_id].iloc[0]
    display(HTML(f"<b>Question:</b> {html.escape(repr(record['question']))}"))
    print(
        f"category: {record['category']} | author: {record['author']} | "
        f"reviewer: {record['reviewer']}"
    )
    print(
        f"result: {row['mismatch']} | error cause: {record['error_cause']} | "
        f"cache hit: {record['cache_hit']}"
    )
    print(f"parser message: {record['message']!r}")
    _show_table(question_detail(record, catalog, definitions))
    display(HTML("<b>API attempts</b> (the last one produced the answer)"))
    if record["attempts"]:
        _show_table(pd.DataFrame(record["attempts"]).set_index("number"))
    else:
        print("No attempts were recorded (for example, the reply came from the cache).")
    if repeats is not None:
        display(HTML("<b>Interpretation in each repeat run</b>"))
        _show_table(repeats[repeats["id"] == question_id].set_index("id"))


class QuestionBrowser:
    """Pick an audit question and see how the parser read it, attempt by attempt."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        table: pd.DataFrame,
        catalog: list[Predicate],
        definitions: dict[str, str],
        repeats: pd.DataFrame | None = None,
    ) -> None:
        """Build the widgets.

        Args:
            records: The audit records.
            table: The output of `audit_table` for the same records.
            catalog: The question catalog, for the Q-numbers.
            definitions: Attribute definitions, for the catalog wording.
            repeats: The output of `repeat_table`, or None before the repeat runs.
        """
        self.records = records
        self.table = table
        self.catalog = catalog
        self.definitions = definitions
        self.repeats = repeats
        self.category = widgets.Dropdown(
            description="category", options=["all", *sorted(table["category"].unique())]
        )
        self.result = widgets.ToggleButtons(
            description="answers", options=["all", "correct", "wrong"], value="all"
        )
        self.question = widgets.Dropdown(description="question", layout=widgets.Layout(width="90%"))
        self.output = widgets.Output()
        self.category.observe(self._refresh_questions, names="value")
        self.result.observe(self._refresh_questions, names="value")
        self.question.observe(lambda _: self.render(), names="value")
        self._refresh_questions()

    def _refresh_questions(self, _: Any = None) -> None:
        """Fill the question list for the chosen category and result filter."""
        frame = self.table
        if self.category.value != "all":
            frame = frame[frame["category"] == self.category.value]
        if self.result.value != "all":
            frame = frame[frame["correct"] == (self.result.value == "correct")]
        self.question.options = [
            (f"{'✓' if row.correct else '✗'} {row.id} [{row.category}] {row.question}", row.id)
            for row in frame.itertuples()
        ]
        if not self.question.options:
            self.output.clear_output()
            with self.output:
                print("No questions match this filter.")

    def render(self) -> None:
        """Draw the chosen question into the output area."""
        if self.question.value is None:
            return
        self.output.clear_output(wait=True)
        with self.output:
            show_question(
                self.records,
                self.table,
                question_id=self.question.value,
                catalog=self.catalog,
                definitions=self.definitions,
                repeats=self.repeats,
            )

    def widget(self) -> widgets.VBox:
        """Return the browser, ready to display as a notebook cell's last line."""
        return widgets.VBox(
            [widgets.HBox([self.category, self.result]), self.question, self.output]
        )
