"""Stage the folder that Cloud Run builds the web game's container from.

The folder holds only what the server needs: the game code it imports, the page, the game
pool, the site configuration and each opponent's replay. No dataset, notebook, model or
research package goes in, so the container installs only FastAPI and uvicorn
(webapp/requirements.txt).

Usage:
    uv run --locked --extra cpu python scripts/stage_webapp.py --out build/webapp
    uv run --locked --extra cpu python scripts/stage_webapp.py --out build/webapp \
        --site-url https://twenty-questions-xxxx.a.run.app

`--site-url` makes the link-preview tags absolute, which LinkedIn needs. The site's address
is known only after the first deploy, so the README deploys, then stages again with it.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The server's own files and every project file they import. Each of these imports only the
# standard library or the others (checked by tests/test_web_game_stage.py).
SOURCE_FILES = [
    "src/contracts.py",
    "src/integration/__init__.py",
    "src/integration/artifacts.py",
    "src/baselines_sft/__init__.py",
    "src/baselines_sft/catalog.py",
    "src/baselines_sft/controllers.py",
    "src/web_game/__init__.py",
    "src/web_game/pool.py",
    "src/web_game/play.py",
    "src/web_game/replay_files.py",
    "src/web_game/config.py",
    "src/web_game/app.py",
]
DATA_FILES = ["configs/web_game.json", "webapp/data/dev_c16_pool.json"]
# Files staged under another name: the container build expects them at the top.
RENAMED_FILES = {"webapp/Dockerfile": "Dockerfile", "webapp/requirements.txt": "requirements.txt"}
# A folder holding this file is an earlier stage, which is safe to delete.
STAGE_MARK = "src/web_game/app.py"

OG_IMAGE = '<meta property="og:image" content="img/og-preview.jpg">'
OG_TYPE = '<meta property="og:type" content="website">'


def files_to_stage(root: Path) -> dict[str, Path]:
    """Return each staged file's path in the output folder, mapped to its source file."""
    files = {name: root / name for name in [*SOURCE_FILES, *DATA_FILES]}
    for path in sorted((root / "src" / "game_environment").glob("*.py")):
        files[path.relative_to(root).as_posix()] = path
    for path in sorted((root / "webapp" / "static").rglob("*")):
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path
    config = json.loads((root / "configs" / "web_game.json").read_text(encoding="utf-8"))
    for opponent in config["opponents"]:
        files[opponent["replay"]] = root / opponent["replay"]
    for source, target in RENAMED_FILES.items():
        files[target] = root / source
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Files to stage are missing: {missing}")
    return files


def set_site_url(index_html: Path, site_url: str) -> None:
    """Make the page's link-preview image absolute and add its og:url."""
    base = site_url.rstrip("/") + "/"
    page = index_html.read_text(encoding="utf-8")
    assert page.count(OG_IMAGE) == 1 and page.count(OG_TYPE) == 1, "index.html's og tags changed"
    page = page.replace(OG_IMAGE, f'<meta property="og:image" content="{base}img/og-preview.jpg">')
    page = page.replace(OG_TYPE, f'{OG_TYPE}\n  <meta property="og:url" content="{base}">')
    index_html.write_text(page, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="The folder to (re)create.")
    parser.add_argument("--site-url", help="The site's https:// address, for link previews.")
    args = parser.parse_args()
    if args.site_url is not None and not args.site_url.startswith("https://"):
        parser.error("--site-url must start with https://")

    out: Path = args.out.resolve()
    if out.exists():
        # Only an earlier stage (or an empty folder) is deleted, so a mistaken --out such as
        # the repository itself is refused instead of wiped.
        if any(out.iterdir()) and not (out / STAGE_MARK).is_file():
            print(f"{out} is not an earlier stage; refusing to delete it.", file=sys.stderr)
            return 1
        shutil.rmtree(out)

    files = files_to_stage(ROOT)
    for target, source in files.items():
        (out / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, out / target)
    if args.site_url is not None:
        set_site_url(out / "webapp" / "static" / "index.html", args.site_url)
    print(f"Staged {len(files)} files in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
