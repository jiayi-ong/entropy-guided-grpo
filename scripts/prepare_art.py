"""Convert the generated artwork into the web game's images.

Run from the repository root:
    uv run --locked --extra cpu python scripts/prepare_art.py \
        --icons .superpowers/brainstorm/art/icons/set-01 \
        --background .superpowers/brainstorm/art/background/background-01.png \
        --out webapp/static/img

It writes:
- icons/<profile_id>.webp: one 256-pixel icon per animal in the pool, with transparency;
- background.webp: the landing page background, 1600 pixels wide;
- og-preview.jpg: the 1200 x 627 picture shown when the link is shared (LinkedIn's size),
  cut from the middle of the background.

The source artwork stays out of git (it is large); the converted images are committed.
"""

import argparse
from pathlib import Path

from PIL import Image

from web_game.pool import GamePool, load_pool

ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = ROOT / "webapp" / "data" / "dev_c16_pool.json"
ICON_SIZE = 256
BACKGROUND_WIDTH = 1600
PREVIEW_SIZE = (1200, 627)
# Icon file names that differ from the data's animal names. Every other icon file is named
# after its animal.
ICON_FILES = {
    "blue_poison_dart_frog_with_black_spots": "frog (2)",
    "warty_brown_toad": "toad",
    "guinea_pig": "cavy",
    "banded_sea_snake": "seasnake",
    "green_pit_viper": "pitviper",
    "golden_carp": "carp",
    "kiwi_bird": "kiwi",
}


def icon_sources(icon_dir: Path, pool: GamePool) -> dict[str, Path]:
    """Match the icon files to the pool's animals.

    Args:
        icon_dir: The folder of <name>.png icons.
        pool: The pool.

    Returns:
        Profile ID to its icon file, for every animal in the pool.

    Raises:
        ValueError: If an animal has no icon or an icon matches no animal.
    """
    files = {ICON_FILES.get(path.stem, path.stem): path for path in icon_dir.glob("*.png")}
    missing = sorted(set(pool.animals) - set(files))
    unknown = sorted(path.stem for name, path in files.items() if name not in pool.animals)
    if missing or unknown:
        raise ValueError(f"Icons missing for {missing}; icons for no animal: {unknown}.")
    return {pool.animals[name].profile_id: path for name, path in files.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert the web game's artwork.")
    parser.add_argument("--icons", type=Path, required=True)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (args.out / "icons").mkdir(parents=True, exist_ok=True)

    for profile_id, path in icon_sources(args.icons, load_pool(POOL_PATH)).items():
        with Image.open(path) as icon:
            small = icon.convert("RGBA").resize((ICON_SIZE, ICON_SIZE), Image.Resampling.LANCZOS)
            small.save(args.out / "icons" / f"{profile_id}.webp", quality=90, method=6)

    with Image.open(args.background) as source:
        background = source.convert("RGB")
    height = round(background.height * BACKGROUND_WIDTH / background.width)
    background.resize((BACKGROUND_WIDTH, height), Image.Resampling.LANCZOS).save(
        args.out / "background.webp", quality=82, method=6
    )

    # Scale the background to cover the preview, then keep its middle.
    width, height = PREVIEW_SIZE
    scale = max(width / background.width, height / background.height)
    covered = background.resize(
        (round(background.width * scale), round(background.height * scale)),
        Image.Resampling.LANCZOS,
    )
    left = (covered.width - width) // 2
    top = (covered.height - height) // 2
    covered.crop((left, top, left + width, top + height)).save(
        args.out / "og-preview.jpg", quality=85, optimize=True
    )
    print(
        f"Wrote {len(list((args.out / 'icons').glob('*.webp')))} icons, the background and the preview."
    )


if __name__ == "__main__":
    main()
