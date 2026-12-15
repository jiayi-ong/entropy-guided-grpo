"""Small shared inputs; no model download or API key is needed."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoTokenizer

from contracts import GameSpec
from game_environment.manifests import DataProtocol, build_data
from rl_pipeline.models import create_tiny_assets


@pytest.fixture
def game() -> GameSpec:
    rows = json.loads((Path(__file__).parent / "fixtures" / "animals.json").read_text())
    return GameSpec("audit-game", rows, "animal-31", 6)


@pytest.fixture(scope="session")
def assets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    path = tmp_path_factory.mktemp("tiny_base")
    create_tiny_assets(path, context_length=2048)
    return path


@pytest.fixture
def tokenizer(assets: Path) -> Any:
    return AutoTokenizer.from_pretrained(assets)


@pytest.fixture(scope="session")
def zoo_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A temporary project root with the Zoo manifests built from the committed raw data.

    Building in a temporary root keeps tests independent of whatever a developer has in
    their own data/ folder.
    """
    project = Path(__file__).resolve().parents[1]
    root = tmp_path_factory.mktemp("zoo_root")
    shutil.copytree(project / "data" / "raw", root / "data" / "raw")
    (root / "configs" / "datasets").mkdir(parents=True)
    shutil.copy(project / "configs/datasets/uci_zoo.json", root / "configs/datasets/uci_zoo.json")
    build_data(DataProtocol(), root)
    return root


@pytest.fixture(scope="session")
def per_move_fixture() -> tuple[
    dict[str, GameSpec], list[dict[str, Any]], dict[str, list[dict[str, Any]]]
]:
    """A real slice of E11's first run: 2 games x 8 samples at T = 1.0 and 1.3.

    games.json names the source run and zip; E10 reads this folder in smoke mode.

    Returns:
        The games by id, the sample rows, and each rollout's turn rows in move order.
    """
    folder = Path(__file__).parent / "fixtures" / "e10_per_move_smoke"
    fixture = json.loads((folder / "games.json").read_text(encoding="utf-8"))
    games = {row["game_id"]: GameSpec(**row) for row in fixture["games"]}
    samples = [
        json.loads(line)
        for line in (folder / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    turns: dict[str, list[dict[str, Any]]] = {}
    for line in (folder / "sample_turns.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        turns.setdefault(row["rollout_id"], []).append(row)
    return games, samples, turns
