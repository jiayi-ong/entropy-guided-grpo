"""The hosted setup script and the canonical notebook setup cell."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from integration.artifacts import file_hash


def _setup_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "setup_hosted_runtime", Path("scripts/setup_hosted_runtime.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_python_rejects_other_versions() -> None:
    setup = _setup_module()
    setup.check_python((3, 12))
    with pytest.raises(SystemExit, match="3.11"):
        setup.check_python((3, 11))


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
    source = Path("notebooks/explore/setup_cell.py").read_text(encoding="utf-8")
    compile(source, "setup_cell.py", "exec")
    assert "GIT_REF" in source
    assert "print(os.environ" not in source
