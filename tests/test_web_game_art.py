"""The web game's prepared artwork (scripts/prepare_art.py, webapp/static/img/)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image

from web_game.pool import load_pool

POOL = load_pool(Path("webapp/data/dev_c16_pool.json"))
IMG = Path("webapp/static/img")


def prepare_art() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_art", "scripts/prepare_art.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_pool_animal_has_a_prepared_icon() -> None:
    for animal in POOL.animals.values():
        with Image.open(IMG / "icons" / f"{animal.profile_id}.webp") as icon:
            assert icon.size == (256, 256) and icon.mode == "RGBA", animal.name


def test_background_and_link_preview_are_prepared() -> None:
    with Image.open(IMG / "background.webp") as background:
        assert background.width == 1600
    with Image.open(IMG / "og-preview.jpg") as preview:
        assert preview.size == (1200, 627)


def write_icons(folder: Path, stems: list[str]) -> None:
    folder.mkdir()
    for stem in stems:
        (folder / f"{stem}.png").write_bytes(b"")


def file_stems() -> list[str]:
    module = prepare_art()
    renamed = {name: stem for stem, name in module.ICON_FILES.items()}
    return [renamed.get(name, name) for name in POOL.animals]


def test_icon_sources_cover_the_pool() -> None:
    source = Path(".superpowers/brainstorm/art/icons/set-01")
    if not source.exists():
        pytest.skip("The source artwork is kept out of git.")
    sources = prepare_art().icon_sources(source, POOL)
    assert len(sources) == 43
    assert sources[POOL.animals["frog (2)"].profile_id].stem == (
        "blue_poison_dart_frog_with_black_spots"
    )


def test_icon_sources_refuse_a_missing_icon(tmp_path: Path) -> None:
    stems = file_stems()
    write_icons(tmp_path / "icons", [s for s in stems if s != "guinea_pig"])
    with pytest.raises(ValueError, match="cavy"):
        prepare_art().icon_sources(tmp_path / "icons", POOL)


def test_icon_sources_refuse_an_unknown_icon(tmp_path: Path) -> None:
    write_icons(tmp_path / "icons", [*file_stems(), "dragon"])
    with pytest.raises(ValueError, match="dragon"):
        prepare_art().icon_sources(tmp_path / "icons", POOL)
