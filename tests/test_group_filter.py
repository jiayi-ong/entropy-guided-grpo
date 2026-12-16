"""The mixed group filter (E12): keep groups with a win and a loss, refill from reserve games.

A scripted parser decides each sample's outcome by its game, so a test knows which groups
are mixed before the trainer plays them.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from trl import GRPOConfig

from contracts import Action, GameSpec, Observation, ParseResult
from parser.base import QuestionParser
from rl_pipeline.config import RunConfig
from rl_pipeline.models import load_training_policy
from rl_pipeline.train import (
    build_scorer,
    build_trainer,
    default_trainer_options,
    load_training_games,
)

FIXTURE = str(Path(__file__).parent / "fixtures/animals.json")


class ScriptedParser(QuestionParser):
    """Guess on the first move: the target, except the first of every 4 samples of a game
    listed in lose_first, which names another candidate and loses.

    Every game ends after one move, so each sample is parsed exactly once, and the samples
    of a game are parsed in group order.
    """

    def __init__(self, games: list[GameSpec], lose_first: set[str]) -> None:
        self.targets = {game.game_id: game.target_id for game in games}
        self.lose_first = lose_first
        self.seen: dict[str, int] = {}

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        results = []
        for context in contexts:
            count = self.seen.get(context.game_id, 0)
            self.seen[context.game_id] = count + 1
            target = self.targets[context.game_id]
            lose = context.game_id in self.lose_first and count % 4 == 0
            wrong = next(key for key in context.candidates if key != target)
            results.append(ParseResult("valid", Action(guess_id=wrong if lose else target)))
        return results


def run_filter(
    tmp_path: Path,
    assets: Path,
    *,
    group_filter: str,
    reserve_count: int,
    lose_first: set[str],
    cap: int = 64,
    steps: int = 1,
) -> tuple[Any, list[GameSpec], list[GameSpec], list[dict[str, Any]]]:
    """Train `steps` updates of one group each on 2 games, with the next games as reserve.

    Returns:
        The trainer, the training games, the reserve games, and every saved batch record.
    """
    torch.set_num_threads(1)
    torch.manual_seed(0)
    run = RunConfig(
        dataset_path=FIXTURE,
        game_count=2 + reserve_count,
        max_moves=3,
        reward="speed",
        group_filter=group_filter,
        filter_cap_groups=cap,
    )
    options = {
        **default_trainer_options(str(tmp_path)),
        "max_steps": steps,
        "save_strategy": "no",
        "report_to": [],
    }
    model, tokenizer = load_training_policy(run, assets, dtype=torch.float32)
    all_games, catalog, definitions = load_training_games(run)
    games, reserve = all_games[:2], all_games[2:]
    trainer = build_trainer(
        run, GRPOConfig(**options), model=model, tokenizer=tokenizer, games=games,
        catalog=catalog, definitions=definitions, parser=ScriptedParser(all_games, lose_first),
        scorer=build_scorer(run), reserve_games=reserve or None,
    )  # fmt: skip
    trainer.train()
    records = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("batches/**/*sample*.json"))]
    return trainer, games, reserve, records


def logged(trainer: Any, key: str) -> list[float]:
    return [entry[key] for entry in trainer.state.log_history if key in entry]


def test_no_filter_trains_on_every_played_game(tmp_path: Path, assets: Path) -> None:
    trainer, _, _, records = run_filter(
        tmp_path, assets, group_filter="none", reserve_count=0, lose_first=set()
    )
    assert len(records) == 4
    assert {record["filter_role"] for record in records} == {"trained"}
    assert not logged(trainer, "filter/groups_played")


def test_mixed_filter_drops_an_all_won_group_and_refills_from_the_reserve(
    tmp_path: Path, assets: Path
) -> None:
    # The training games always win; the first reserve game loses its first sample.
    trainer, games, reserve, records = run_filter(
        tmp_path, assets, group_filter="mixed", reserve_count=2, lose_first={"game-0002"}
    )
    roles = {record["trajectory"]["rollout_id"]: record["filter_role"] for record in records}
    trained = [record for record in records if record["filter_role"] != "dropped"]
    assert len(records) == 8 and len(trained) == 4
    assert {record["trajectory"]["game_id"] for record in trained} == {reserve[0].game_id}
    assert {record["filter_role"] for record in trained} == {"mixed"}
    assert sorted(record["success"] for record in trained) == [False, True, True, True]
    dropped = [rollout for rollout, role in roles.items() if role == "dropped"]
    assert len(dropped) == 4 and all("group-0" in rollout for rollout in dropped)
    assert logged(trainer, "filter/groups_played") == [2.0]
    assert logged(trainer, "filter/groups_mixed") == [1.0]
    assert logged(trainer, "filter/groups_filled") == [0.0]
    assert logged(trainer, "filter/reserve_groups") == [1.0]
    assert trainer.reserve_cursor == 1 and trainer.reserve_passes == 0
    # TRL trains on the games the trainer returned, not on the games it handed out: its
    # logged mean reward is the mean of the trained (reserve) games' returns.
    mean = sum(record["reward"]["components"]["success"] for record in trained) / 4
    mean += sum(record["reward"]["components"]["move_cost"] for record in trained) / 4
    assert logged(trainer, "reward") == [pytest.approx(mean)]
    assert all(game.game_id not in {g.game_id for g in reserve} for game in games)


def test_mixed_filter_fills_with_the_earliest_unmixed_group_at_the_cap(
    tmp_path: Path, assets: Path
) -> None:
    trainer, games, _, records = run_filter(
        tmp_path, assets, group_filter="mixed", reserve_count=2, lose_first=set(), cap=2
    )
    trained = [record for record in records if record["filter_role"] != "dropped"]
    assert len(records) == 8
    assert {record["filter_role"] for record in trained} == {"filled"}
    assert all("group-0" in record["trajectory"]["rollout_id"] for record in trained)
    assert logged(trainer, "filter/groups_played") == [2.0]
    assert logged(trainer, "filter/groups_filled") == [1.0]


def test_mixed_filter_cycles_through_the_reserve(tmp_path: Path, assets: Path) -> None:
    # One reserve game that never mixes: each update plays it twice before the cap of 3.
    trainer, _, reserve, records = run_filter(
        tmp_path, assets, group_filter="mixed", reserve_count=1, lose_first=set(), cap=3, steps=2
    )
    assert len(reserve) == 1
    assert logged(trainer, "filter/reserve_groups") == [2.0, 2.0]
    assert logged(trainer, "filter/reserve_passes") == [2.0, 4.0]
    assert trainer.reserve_passes == 4 and trainer.reserve_cursor == 0
    assert len(records) == 2 * 12


def test_group_filter_settings_are_checked(tmp_path: Path, assets: Path) -> None:
    with pytest.raises(ValueError, match="group filter"):
        RunConfig(group_filter="bogus")
    with pytest.raises(ValueError, match="cap"):
        RunConfig(filter_cap_groups=0)
    with pytest.raises(ValueError, match="needs reserve games"):
        run_filter(tmp_path / "a", assets, group_filter="mixed", reserve_count=0, lose_first=set())
    with pytest.raises(ValueError, match="only by the mixed"):
        run_filter(tmp_path / "b", assets, group_filter="none", reserve_count=1, lose_first=set())
