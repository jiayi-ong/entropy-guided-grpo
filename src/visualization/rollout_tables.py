"""Tables of finished games, built from saved records, for inspection in notebooks.

A "move" is one action in a finished game, stored as a plain dict with these keys:
`game_id`, `rollout_id`, `move` (1, 2, ...), `text` (what the player produced), `parse`
(the parse result as a dict), `transition` (the environment transition as a dict),
`input_tokens` and `logprob` (None for scripted controllers). Model games are read from
the turn logs that `rl_pipeline.rollout.play_games` writes (`model_moves`); controller
games are converted to the same shape (`controller_moves`). Both are then inspected with
the same code, so the tables always mean the same thing.

Nothing here calls a model. The state after each move (which candidates survive) is not
in the logs, only its size, so it is rebuilt by replaying the logged parse results through
the real `TableGameEnvironment`; every replayed transition must equal the logged one.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from baselines_sft.controllers import ControllerGame
from contracts import Action, GameSpec, ParseResult, Predicate, Trajectory, Transition
from game_environment.environment import TableGameEnvironment
from game_environment.profiles import name_for
from reward_design.rewards import EIGReward, InformationReward, SpeedReward, TaskReward

# Action types, in the order charts stack them. They group the environment's feedback:
# a question the parser could not map to one supported, unambiguous question gets no
# answer ("unknown" or "rephrase"), so both are one "unanswerable question" type here.
# The exact feedback is kept in the tables' `feedback` column.
ACTION_TYPES: tuple[str, ...] = (
    "question",
    "repeated question",
    "unanswerable question",
    "correct guess",
    "wrong guess",
    "invalid",
)
ACTION_TYPE_BY_FEEDBACK: dict[str, str] = {
    "yes": "question",
    "no": "question",
    "repeated": "repeated question",
    "unknown": "unanswerable question",
    "rephrase": "unanswerable question",
    "correct": "correct guess",
    "incorrect": "wrong guess",
    "invalid": "invalid",
}
# One character after each action in the compact `actions` column of the game table.
ACTION_MARKS: dict[str, str] = {
    "question": "",
    "repeated question": "↺",
    "unanswerable question": "?",
    "correct guess": "✓",
    "wrong guess": "✗",
    "invalid": "!",
}
END_REASONS: tuple[str, ...] = ("correct_guess", "wrong_guess", "move_limit", "token_limit")


@dataclass(frozen=True)
class PlayedGame:
    """One finished game, ready to be inspected.

    Attributes:
        run: Label of the run the game belongs to, such as "named" or "greedy-seed0-c16".
        spec: The game that was played, including its private target.
        moves: The game's moves in order (see the module docstring for their keys).
        end_reason: Why the game ended. Usually the last transition's end reason; for
            "token_limit" the game ended without a final environment transition.
    """

    run: str
    spec: GameSpec
    moves: list[dict[str, Any]]
    end_reason: str | None

    def transitions(self) -> list[Transition]:
        """Return the logged environment transitions as `Transition` records."""
        return [Transition(**move["transition"]) for move in self.moves]

    def trajectory(self) -> Trajectory:
        """Return the game as a `Trajectory`, the record the reward classes score."""
        return Trajectory(
            self.spec.game_id,
            self.run,
            self.moves[0]["rollout_id"] if self.moves else self.spec.game_id,
            transitions=self.transitions(),
            action_texts=[move["text"] for move in self.moves],
            end_reason=self.end_reason,
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per non-empty line.

    Args:
        path: The JSONL file.

    Returns:
        The objects in file order.
    """
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def model_moves(turn_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert turn-log records of one game into moves.

    Args:
        turn_records: The game's records from a `*-turns.jsonl` file, in move order.
            Timing records (`"event": "rollout_wave"`) must already be removed.

    Returns:
        One move per record. `logprob` is the sum of the generated tokens' log
        probabilities, so it is the log probability of the whole action text.

    Raises:
        AssertionError: If a record has no transition (the parser itself failed) or the
            moves are not numbered 1, 2, 3, ...
    """
    moves = []
    for expected_index, record in enumerate(turn_records, start=1):
        assert record["turn_index"] == expected_index, (
            f"{record['rollout_id']}: move {record['turn_index']} is out of order."
        )
        assert "transition" in record, (
            f"{record['rollout_id']} move {expected_index} has no transition: "
            "the parser failed, so the game is incomplete."
        )
        moves.append(
            {
                "game_id": record["game_id"],
                "rollout_id": record["rollout_id"],
                "move": record["turn_index"],
                "text": record["generated"]["text"],
                "parse": record["parse"],
                "transition": record["transition"],
                "input_tokens": record["input_tokens"],
                "logprob": sum(record["generated"]["logprobs"]),
            }
        )
    return moves


def controller_moves(
    game: ControllerGame, spec: GameSpec, catalog: list[Predicate], rollout_id: str
) -> list[dict[str, Any]]:
    """Convert one scripted controller game into moves.

    A controller acts with catalog questions and candidate guesses directly, with no
    text and no parser. Its `text` is written as the ID a model would have used
    ("Q7" for catalog question 7, "G3" for the fourth candidate row), and its parse
    result is always valid.

    Args:
        game: The finished controller game.
        spec: The game that was played.
        catalog: The question catalog that defines the Q-numbers.
        rollout_id: A unique ID for this game within its run.

    Returns:
        One move per action, in order.
    """
    rows = list(spec.candidates)
    moves = []
    for index, (action, transition) in enumerate(
        zip(game.actions, game.transitions, strict=True), start=1
    ):
        if action.predicate is not None:
            text = f"Q{catalog.index(action.predicate)}"
        else:
            assert action.guess_id is not None
            text = f"G{rows.index(action.guess_id)}"
        moves.append(
            {
                "game_id": game.game_id,
                "rollout_id": rollout_id,
                "move": index,
                "text": text,
                "parse": asdict(ParseResult("valid", action)),
                "transition": asdict(transition),
                "input_tokens": None,
                "logprob": None,
            }
        )
    return moves


def parse_result_from_dict(parse: dict[str, Any]) -> ParseResult:
    """Rebuild the parse result the environment received from its saved dict.

    Only the fields the environment reads (status and action) and the message are
    rebuilt; API attempts do not affect the game.

    Args:
        parse: A saved `ParseResult` as written by `dataclasses.asdict`.

    Returns:
        The parse result.
    """
    saved_action = parse["action"]
    if saved_action is None:
        return ParseResult(parse["status"], None, parse["message"])
    saved_predicate = saved_action["predicate"]
    predicate = None if saved_predicate is None else Predicate(**saved_predicate)
    action = Action(predicate=predicate, guess_id=saved_action["guess_id"])
    return ParseResult(parse["status"], action, parse["message"])


def replay_survivors(spec: GameSpec, moves: list[dict[str, Any]]) -> list[tuple[str, ...]]:
    """Rebuild which candidates survive after each move by replaying the game.

    The saved parse results are stepped through a fresh `TableGameEnvironment`, the same
    environment that produced the logs, so the survivor sets come from the real game
    rules rather than a second implementation of them.

    Args:
        spec: The game that was played.
        moves: The game's moves in order.

    Returns:
        For each move, the surviving candidates after it, in table (G-number) order.

    Raises:
        AssertionError: If a replayed transition differs from the logged one. That means
            the game, the rules, or the log changed since the run was made.
    """
    environment = TableGameEnvironment()
    environment.reset(spec)
    order = list(spec.candidates)
    survivors = []
    for move in moves:
        step = environment.step(parse_result_from_dict(move["parse"]))
        replayed = asdict(step.transition)
        assert replayed == move["transition"], (
            f"{move['rollout_id']} move {move['move']}: the replayed transition {replayed} "
            f"differs from the logged one {move['transition']}."
        )
        survivors.append(tuple(sorted(environment.remaining, key=order.index)))
    return survivors


def reward_terms(
    transitions: Sequence[Transition],
    *,
    max_moves: int,
    move_cost: float,
    information_weight: float,
) -> list[dict[str, float]]:
    """Split one complete game's EIG reward into per-move bookkeeping terms.

    The reward (`reward_design.rewards.EIGReward`) is defined for a complete game:

        R = 1[success] - move_cost * charged_moves + weight * sum_t EIG_t,

    where charged_moves is the number of moves used when the game is won and max_moves
    when it is lost, and the sum runs over information-eligible questions only. This
    function charges move_cost on every move, adds weight * EIG_t on each eligible
    question, and puts the rest on the last move: +1 for a win, or the failure surcharge
    -move_cost * (max_moves - moves) for a loss. The terms add up exactly to R. They are
    a display aid; the method itself has no per-move reward.

    Args:
        transitions: The game's transitions, in order. Must not be empty.
        max_moves: The game's move limit.
        move_cost: Reward subtracted per charged move.
        information_weight: Reward per bit of expected information gain.

    Returns:
        One dict per move with the terms "move_cost", "information" and "outcome".
    """
    assert transitions, "A game with no moves has no per-move terms."
    success = transitions[-1].success
    moves = len(transitions)
    terms = []
    for index, transition in enumerate(transitions):
        is_last = index == moves - 1
        outcome = 0.0
        if is_last:
            outcome = 1.0 if success else -move_cost * (max_moves - moves)
        terms.append(
            {
                "move_cost": -move_cost,
                "information": (
                    information_weight * transition.expected_information_gain
                    if transition.information_eligible
                    else 0.0
                ),
                "outcome": outcome,
            }
        )
    return terms


def arm_reward_terms(
    transitions: Sequence[Transition],
    *,
    max_moves: int,
    move_cost: float,
    information_weight: float,
    discount: float,
    candidate_count: int,
) -> list[dict[str, float]]:
    """Split one complete game's arm return (B, I or U) into per-move bookkeeping terms.

    The return (`InformationReward`; `SpeedReward` when information_weight is 0) is

        R = 1[success] - c * M + lambda * sum_t delta^(t-1) * dH_t / H0,

    with M = moves for a win and max_moves + 1 for a loss. Each move is charged c, each
    information-eligible question gets its discounted bonus, and the last move carries the
    rest: +1 for a win, or the failure surcharge -c * (max_moves + 1 - moves) for a loss.
    The terms add up exactly to R. They are a display aid; the method has no per-move reward.

    Args:
        transitions: The game's transitions, in order. Must not be empty.
        max_moves: The game's move limit.
        move_cost: c, the reward per charged move.
        information_weight: lambda.
        discount: delta.
        candidate_count: The number of candidates at the start (H0 = log2 of it).

    Returns:
        One dict per move with the terms "move_cost", "information" and "outcome".
    """
    assert transitions, "A game with no moves has no per-move terms."
    success = transitions[-1].success
    moves = len(transitions)
    start_entropy = math.log2(candidate_count)
    terms = []
    for index, transition in enumerate(transitions, start=1):
        outcome = 0.0
        if index == moves:
            outcome = 1.0 if success else -move_cost * (max_moves + 1 - moves)
        drop = transition.entropy_before - transition.entropy_after
        terms.append(
            {
                "move_cost": -move_cost,
                "information": (
                    information_weight * discount ** (index - 1) * drop / start_entropy
                    if transition.information_eligible
                    else 0.0
                ),
                "outcome": outcome,
            }
        )
    return terms


def real_name_map(profiles: dict[str, dict[str, Any]], variant: str) -> dict[str, str]:
    """Map the names a variant shows to the profiles' real names.

    Args:
        profiles: Audited profiles by ID, from `game_environment.profiles.load_audit`.
        variant: "named" or "anonymous".

    Returns:
        Shown name to real display name. For "named" every name maps to itself.
    """
    return {name_for(profile, variant): profile["display_name"] for profile in profiles.values()}


def _candidate_label(name: str, real_names: dict[str, str]) -> str:
    """Show a candidate's shown name, with its real name when the two differ."""
    real = real_names.get(name, name)
    return name if real == name else f"{name} ({real})"


def predicate_label(predicate: Predicate, catalog: list[Predicate]) -> str:
    """Write a question predicate compactly, with its catalog Q-number when it has one.

    Args:
        predicate: The predicate.
        catalog: The question catalog, whose order defines the Q-numbers. The catalog
            holds positive questions only, so a negated predicate is shown as "not" in
            front of the Q-number of its positive form.

    Returns:
        For example "Q7: legs = 0", "not Q7: legs = 0", or "legs = 3 (not in catalog)".
    """
    positive = replace(predicate, negated=False)
    operator = "=" if predicate.operator == "eq" else predicate.operator
    wording = f"{predicate.attribute} {operator} {predicate.value}"
    negation = "not " if predicate.negated else ""
    if positive in catalog:
        return f"{negation}Q{catalog.index(positive)}: {wording}"
    return f"{negation}{wording} (not in catalog)"


def action_label(
    parse: dict[str, Any], spec: GameSpec, catalog: list[Predicate], real_names: dict[str, str]
) -> str:
    """Describe the action a parse result asks the environment to take.

    Args:
        parse: The saved parse result.
        spec: The game, whose table order defines the G-numbers.
        catalog: The question catalog, whose order defines the Q-numbers.
        real_names: Shown candidate name to real name.

    Returns:
        For a question, its `predicate_label`. For a guess, "G<i> = <candidate>". An
        empty string when the parse produced no action.
    """
    action = parse_result_from_dict(parse).action
    if action is None:
        return ""
    if action.guess_id is not None:
        rows = list(spec.candidates)
        if action.guess_id not in rows:
            return f"guess {action.guess_id} (not listed)"
        return f"G{rows.index(action.guess_id)} = {_candidate_label(action.guess_id, real_names)}"
    assert action.predicate is not None
    return predicate_label(action.predicate, catalog)


def _short_text(text: str, limit: int = 12) -> str:
    """Make raw action text fit in one table cell: show newlines and cut long text."""
    shown = text.strip().replace("\n", "⏎") or repr(text)
    return shown if len(shown) <= limit else shown[: limit - 1] + "…"


def inspect_games(
    games: list[PlayedGame],
    *,
    catalog: list[Predicate],
    move_cost: float,
    information_weight: float,
    real_names: dict[str, str] | None = None,
    discount: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the move table and the game table for finished games.

    Each game is replayed (`replay_survivors`) and its reward terms are checked against
    the reward classes, so every number in the tables comes from the shared environment
    and reward code. With discount None the classes are `TaskReward` and `EIGReward`. With
    a discount they are the main-run arms: `SpeedReward` (B) in the "task_reward" column
    and `InformationReward` (I, or U when discount is 1) in the "eig_reward" column.

    Args:
        games: The games to inspect.
        catalog: The question catalog that defines the Q-numbers.
        move_cost: Reward subtracted per charged move.
        information_weight: Reward per bit of expected information gain, or lambda for
            the arm rewards.
        real_names: Shown candidate name to real name, for anonymous games. None shows
            names as they appear in the game.
        discount: None for the starter rewards; delta to show the arm rewards instead.

    Returns:
        `(steps, games)`: one row per move and one row per game. Column meanings are
        given in the notebooks next to the tables.

    Raises:
        AssertionError: If a replay differs from its log, or if the reward terms of a
            game do not add up to the reward classes' totals.
    """
    names = real_names or {}
    task_reward: TaskReward | SpeedReward = TaskReward(move_cost=move_cost)
    eig_reward: EIGReward | InformationReward = EIGReward(
        move_cost=move_cost, weight=information_weight
    )
    if discount is not None:
        task_reward = SpeedReward(move_cost=move_cost)
        eig_reward = InformationReward(
            move_cost=move_cost, weight=information_weight, discount=discount
        )
    step_rows: list[dict[str, Any]] = []
    game_rows: list[dict[str, Any]] = []
    for game in games:
        spec = game.spec
        transitions = game.transitions()
        if discount is None:
            terms = reward_terms(
                transitions,
                max_moves=spec.max_moves,
                move_cost=move_cost,
                information_weight=information_weight,
            )
        else:
            terms = arm_reward_terms(
                transitions,
                max_moves=spec.max_moves,
                move_cost=move_cost,
                information_weight=information_weight,
                discount=discount,
                candidate_count=len(spec.candidates),
            )
        task_total = task_reward.score(game.trajectory(), spec).total
        eig_total = eig_reward.score(game.trajectory(), spec).total
        task_from_terms = sum(t["move_cost"] + t["outcome"] for t in terms)
        eig_from_terms = sum(sum(t.values()) for t in terms)
        assert abs(task_from_terms - task_total) < 1e-9, f"{spec.game_id}: task terms differ."
        assert abs(eig_from_terms - eig_total) < 1e-9, f"{spec.game_id}: EIG terms differ."
        survivors_after = replay_survivors(spec, game.moves)
        survivors_before = [tuple(spec.candidates), *survivors_after[:-1]]
        types = []
        compact = []
        for move, transition, term, before, after in zip(
            game.moves, transitions, terms, survivors_before, survivors_after, strict=True
        ):
            kind = ACTION_TYPE_BY_FEEDBACK[transition.feedback]
            types.append(kind)
            compact.append(_short_text(move["text"]) + ACTION_MARKS[kind])
            step_rows.append(
                {
                    "run": game.run,
                    "game_id": spec.game_id,
                    "move": move["move"],
                    "text": move["text"],
                    "parse_status": move["parse"]["status"],
                    "parse_message": move["parse"]["message"],
                    "parsed_action": action_label(move["parse"], spec, catalog, names),
                    "feedback": transition.feedback,
                    "action_type": kind,
                    "survivors_before": transition.surviving_before,
                    "survivors_after": transition.surviving_after,
                    "entropy_before": transition.entropy_before,
                    "entropy_after": transition.entropy_after,
                    "eig": transition.expected_information_gain,
                    "information_eligible": transition.information_eligible,
                    "r_move_cost": term["move_cost"],
                    "r_information": term["information"],
                    "r_outcome": term["outcome"],
                    "r_total": sum(term.values()),
                    "remaining_before": ", ".join(_candidate_label(c, names) for c in before),
                    "remaining_after": ", ".join(_candidate_label(c, names) for c in after),
                    "moves_left": spec.max_moves - move["move"],
                    "input_tokens": move["input_tokens"],
                    "logprob": move["logprob"],
                }
            )
        won = bool(transitions and transitions[-1].success)
        game_rows.append(
            {
                "run": game.run,
                "game_id": spec.game_id,
                "target": _candidate_label(spec.target_id, names),
                "target_row": f"G{list(spec.candidates).index(spec.target_id)}",
                "won": won,
                "end_reason": game.end_reason,
                "moves": len(game.moves),
                "charged_moves": len(game.moves) if won else spec.max_moves,
                **{f"n_{kind.replace(' ', '_')}": types.count(kind) for kind in ACTION_TYPES},
                "final_entropy": transitions[-1].entropy_after,
                "task_reward": task_total,
                "eig_reward": eig_total,
                "actions": " ".join(compact),
            }
        )
    return pd.DataFrame(step_rows), pd.DataFrame(game_rows)


def load_rollout_run(
    run_dir: Path,
    specs_by_variant: dict[str, list[GameSpec]],
    expected_settings: dict[str, object],
) -> tuple[dict[str, Any], list[PlayedGame]]:
    """Load a saved rollout run (as written by the baseline notebook) and check it.

    Args:
        run_dir: Folder with `summary.json`, `<variant>-turns.jsonl` and
            `<variant>-games.jsonl`.
        specs_by_variant: The games of each variant, in the run's game order. They are
            rebuilt from the manifest, so they must match the saved game IDs.
        expected_settings: Settings that must equal the saved ones (compared as text,
            because the summary stores settings as text).

    Returns:
        `(summary, games)`: the saved summary and every game of every variant.

    Raises:
        AssertionError: If a setting, the game IDs, or the turn records disagree with the
            saved run.
    """
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    saved = summary["settings"]
    different = {
        name: (saved.get(name), str(value))
        for name, value in expected_settings.items()
        if saved.get(name) != str(value)
    }
    assert not different, f"Settings differ from the saved run (saved, notebook): {different}"
    played: list[PlayedGame] = []
    for variant, specs in specs_by_variant.items():
        assert [spec.game_id for spec in specs] == summary["game_ids"], (
            f"{variant}: the rebuilt games are not the saved run's games."
        )
        turns = [
            record
            for record in read_jsonl(run_dir / f"{variant}-turns.jsonl")
            if "turn_index" in record
        ]
        by_rollout: dict[str, list[dict[str, Any]]] = {}
        for record in turns:
            by_rollout.setdefault(record["rollout_id"], []).append(record)
        game_records = read_jsonl(run_dir / f"{variant}-games.jsonl")
        assert [g["game_id"] for g in game_records] == summary["game_ids"], (
            f"{variant}: {variant}-games.jsonl does not list the saved game IDs in order."
        )
        for spec, record in zip(specs, game_records, strict=True):
            records = sorted(by_rollout.pop(record["rollout_id"]), key=lambda r: r["turn_index"])
            moves = model_moves(records)
            assert [m["transition"] for m in moves] == record["transitions"], (
                f"{record['rollout_id']}: the turn log and the game log disagree."
            )
            assert [m["text"] for m in moves] == record["action_texts"], (
                f"{record['rollout_id']}: action texts differ between the two logs."
            )
            played.append(PlayedGame(variant, spec, moves, record["end_reason"]))
        assert not by_rollout, f"{variant}: turn records for unknown games: {sorted(by_rollout)}"
    return summary, played


def text_parse_table(steps: pd.DataFrame) -> pd.DataFrame:
    """Count each distinct action text with the parse status and message it received.

    The parsed action is left out on purpose: a G-number names a different candidate in
    each game, so one text can stand for many guesses. The move table has it per move.

    Args:
        steps: The move table from `inspect_games`.

    Returns:
        One row per (run, text, parse status, message), with the number of times it
        occurred, most frequent first within each run.
    """
    columns = ["run", "text", "parse_status", "parse_message"]
    counts = steps.groupby(columns, dropna=False).size().reset_index(name="count")
    return counts.sort_values(["run", "count"], ascending=[True, False]).reset_index(drop=True)
