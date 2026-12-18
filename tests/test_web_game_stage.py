"""Tests for scripts/stage_webapp.py: the folder that Cloud Run builds the container from."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "scripts" / "stage_webapp.py"


def stage(out: Path, *extra: str) -> None:
    subprocess.run([sys.executable, str(STAGE), "--out", str(out), *extra], check=True)


@pytest.fixture(scope="module")
def staged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("stage") / "webapp"
    stage(out)
    return out


def test_staged_app_starts_without_research_packages(staged: Path) -> None:
    # The editable install puts the repository's src/ on sys.path, even with -I. It is removed
    # here, so that a file missing from the staged folder fails the import instead of being
    # found in the repository.
    code = (
        "import sys, importlib.abc\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, *a):\n"
        "        if name.split('.')[0] in {'torch','pandas','numpy','transformers',"
        "'visualization','rl_pipeline'}:\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.path = [p for p in sys.path if p != r'{ROOT / 'src'}']\n"
        f"sys.path.insert(0, r'{staged / 'src'}')\n"
        "from pathlib import Path\n"
        "from web_game.app import create_app\n"
        f"create_app(Path(r'{staged}'))\n"
        "outside = [m.__name__ for m in list(sys.modules.values())\n"
        f"           if str(getattr(m, '__file__', '') or '').startswith(r'{ROOT / 'src'}')]\n"
        "print('ok' if not outside else outside)\n"
    )
    # -B: write no __pycache__ into the staged folder, which the other tests list.
    out = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stdout + out.stderr


def test_stage_copies_exactly_the_listed_files(staged: Path) -> None:
    config = json.loads((ROOT / "configs" / "web_game.json").read_text(encoding="utf-8"))
    expected = {
        "Dockerfile",
        "requirements.txt",
        "configs/web_game.json",
        "webapp/data/dev_c16_pool.json",
        "src/contracts.py",
        "src/integration/__init__.py",
        "src/integration/artifacts.py",
        "src/baselines_sft/__init__.py",
        "src/baselines_sft/catalog.py",
        "src/baselines_sft/controllers.py",
        *(
            f"src/web_game/{name}.py"
            for name in ["__init__", "pool", "play", "replay_files", "config", "app"]
        ),
        *(p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / "game_environment").glob("*.py")),
        *(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "webapp" / "static").rglob("*")
            if p.is_file()
        ),
        *(opponent["replay"] for opponent in config["opponents"]),
    }
    copied = {p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()}
    assert copied == expected
    # The research tooling stays out: replays are made offline, never in the container.
    assert "src/web_game/make_replays.py" not in copied


def test_stage_replaces_an_old_folder(tmp_path: Path) -> None:
    out = tmp_path / "webapp"
    stage(out)
    (out / "leftover.txt").write_text("from an earlier stage", encoding="utf-8")
    stage(out)
    assert not (out / "leftover.txt").exists()


def test_site_url_makes_the_preview_image_absolute(tmp_path: Path, staged: Path) -> None:
    # Link previews (LinkedIn among them) need absolute og:image and og:url addresses.
    out = tmp_path / "webapp"
    stage(out, "--site-url", "https://twenty-questions-abc.a.run.app/")
    page = (out / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
    assert (
        '<meta property="og:image" content="https://twenty-questions-abc.a.run.app/img/og-preview.jpg">'
        in page
    )
    assert '<meta property="og:url" content="https://twenty-questions-abc.a.run.app/">' in page
    plain = (staged / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
    assert '<meta property="og:image" content="img/og-preview.jpg">' in plain


def test_site_url_must_be_https(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(STAGE),
            "--out",
            str(tmp_path / "w"),
            "--site-url",
            "http://example.com",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "https://" in result.stderr


def test_stage_refuses_to_delete_an_unrelated_folder(tmp_path: Path) -> None:
    # "--out ." by mistake must not delete the repository.
    out = tmp_path / "mine"
    out.mkdir()
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(STAGE), "--out", str(out)], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "not an earlier stage" in result.stderr
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep me"
