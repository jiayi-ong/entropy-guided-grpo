"""The hosted setup script and the canonical notebook setup cell."""

import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
from packaging.specifiers import SpecifierSet

from integration.artifacts import file_hash


def _setup_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "setup_hosted_runtime", Path("scripts/setup_hosted_runtime.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_python_accepts_only_supported_versions() -> None:
    setup = _setup_module()
    setup.check_python((3, 12))
    setup.check_python((3, 13))  # Colab's runtime moved to Python 3.13 in 2026.
    for version in [(3, 11), (3, 14)]:
        with pytest.raises(SystemExit, match=f"{version[0]}.{version[1]}"):
            setup.check_python(version)


def test_supported_pythons_match_pyproject() -> None:
    """The hosted check and requires-python must name the same versions."""
    setup = _setup_module()
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    allowed = SpecifierSet(project["project"]["requires-python"])
    for minor in range(10, 16):
        assert (f"3.{minor}.0" in allowed) == ((3, minor) in setup.SUPPORTED_PYTHONS)


def test_conflicting_packages_are_never_locked() -> None:
    """Removing Colab's torch extensions must never remove a package the project locks."""
    setup = _setup_module()
    lock = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"] for package in lock["package"]}
    assert set(setup.CONFLICTING_PACKAGES).isdisjoint(locked)


def _run_main(
    setup: ModuleType, project: Path, monkeypatch: pytest.MonkeyPatch, found: list[str]
) -> tuple[list[list[str]], int | None]:
    """Run main() with the locked packages already installed and `found` preinstalled."""
    (project / "uv.lock").write_text("version = 1\n")
    marker = {"lock_sha256": file_hash(project / "uv.lock"), "extra": "cuda"}
    (project / ".hosted_setup.json").write_text(json.dumps(marker))
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "argv", ["setup_hosted_runtime.py", "--extra", "cuda"])
    monkeypatch.setattr(setup, "installed_conflicts", lambda: found)
    calls: list[list[str]] = []
    monkeypatch.setattr(setup.subprocess, "check_call", lambda command: calls.append(command))
    try:
        setup.main()
    except SystemExit as stop:
        return calls, int(stop.code) if stop.code is not None else None
    return calls, None


def test_main_removes_conflicting_packages_and_asks_for_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _setup_module()
    calls, code = _run_main(setup, tmp_path, monkeypatch, ["torchvision"])
    assert calls == [[sys.executable, "-m", "pip", "uninstall", "-y", "torchvision"]]
    assert code == setup.RESTART_EXIT  # A kernel may already hold the broken import.


def test_main_does_nothing_when_installed_and_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _setup_module()
    calls, code = _run_main(setup, tmp_path, monkeypatch, [])
    assert calls == [] and code is None


def test_needs_install_follows_lock_hash(tmp_path: Path) -> None:
    setup = _setup_module()
    (tmp_path / "uv.lock").write_text("version = 1\n")
    assert setup.needs_install(tmp_path, "cuda")
    marker = {"lock_sha256": file_hash(tmp_path / "uv.lock"), "extra": "cuda"}
    (tmp_path / ".hosted_setup.json").write_text(json.dumps(marker))
    assert not setup.needs_install(tmp_path, "cuda")
    assert setup.needs_install(tmp_path, "cpu")
    (tmp_path / "uv.lock").write_text("version = 2\n")
    assert setup.needs_install(tmp_path, "cuda")


def test_setup_cell_is_valid_python() -> None:
    source = Path("notebooks/experiments/setup_cell.py").read_text(encoding="utf-8")
    compile(source, "setup_cell.py", "exec")
    assert "GIT_REF" in source
    assert "print(os.environ" not in source


def test_setup_cell_stops_on_any_failed_install() -> None:
    """A failed install must stop the cell and show why, not fall through to imports.

    Colab does not show a subprocess's own output, so the cell captures and prints it.
    """
    source = Path("notebooks/experiments/setup_cell.py").read_text(encoding="utf-8")
    assert "capture_output=True" in source
    assert "returncode == 3" in source
    assert "returncode != 0" in source
