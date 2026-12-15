"""Zipping, exporting and fetching shared artifacts, always checked by sha256."""

import sys
import types
import zipfile
from pathlib import Path

import pytest

from integration.artifacts import file_hash
from integration.shared_store import (
    detect_platform,
    export_zip,
    extract_verified_zip,
    fetch_artifact,
    package_run,
)


def _run_folder(root: Path) -> Path:
    folder = root / "20261206T120000Z-abc1234-smoke"
    (folder / "figures").mkdir(parents=True)
    (folder / "rows.jsonl").write_text('{"a": 1}\n')
    (folder / "figures" / "plot.png").write_bytes(b"png")
    (folder / "batch.pt").write_bytes(b"tensor")
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    return folder


def test_package_run_is_deterministic_and_skips_tensors(tmp_path: Path) -> None:
    folder = _run_folder(tmp_path)
    zip_path, first = package_run(folder)
    _, second = package_run(folder)
    assert zip_path == tmp_path / f"{folder.name}.zip"
    assert first == second == file_hash(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        assert sorted(archive.namelist()) == ["figures/plot.png", "rows.jsonl"]


def test_package_run_keeps_adapters_when_asked(tmp_path: Path) -> None:
    zip_path, _ = package_run(_run_folder(tmp_path), exclude_suffixes=())
    with zipfile.ZipFile(zip_path) as archive:
        assert "adapter_model.safetensors" in archive.namelist()


def test_export_zip_copies_and_verifies(tmp_path: Path) -> None:
    zip_path, sha = package_run(_run_folder(tmp_path))
    copied = export_zip(zip_path, tmp_path / "drive" / "E2")
    assert copied == tmp_path / "drive" / "E2" / zip_path.name
    assert file_hash(copied) == sha


def _artifact(tmp_path: Path, run: str = "20261208T120000Z-abc1234-pilot") -> tuple[Path, str]:
    """Zip a probe_states artifact under a run-specific name, as E3 and E4 export it."""
    source = tmp_path / run / "probe_states"
    source.mkdir(parents=True)
    (source / "states.jsonl").write_text(f'{{"run": "{run}"}}\n')
    zip_path, sha = package_run(source, exclude_suffixes=())
    return zip_path.replace(zip_path.with_name(f"probe_states-{run}.zip")), sha


def test_fetch_artifact_reads_the_registered_file_among_other_runs(tmp_path: Path) -> None:
    shared = tmp_path / "drive"
    older, _ = _artifact(tmp_path, "20261207T090000Z-1111111-pilot")
    newer, sha = _artifact(tmp_path, "20261208T090000Z-2222222-pilot")
    export_zip(older, shared / "artifacts")
    export_zip(newer, shared / "artifacts")
    folder = fetch_artifact(
        "probe_states",
        file_name=newer.name,
        drive_file_id="unused",
        sha256=sha,
        shared_dir=shared,
        cache_dir=tmp_path / "c",
    )
    assert (folder / "states.jsonl").read_text() == '{"run": "20261208T090000Z-2222222-pilot"}\n'


def test_fetch_artifact_downloads_when_not_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path, sha = _artifact(tmp_path)
    requested = []

    def download(*, id: str, output: str, quiet: bool) -> str:
        requested.append(id)
        Path(output).write_bytes(zip_path.read_bytes())
        return output

    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=download))
    folder = fetch_artifact(
        "probe_states",
        file_name=zip_path.name,
        drive_file_id="FILE123",
        sha256=sha,
        shared_dir=None,
        cache_dir=tmp_path / "c",
    )
    assert requested == ["FILE123"]
    assert (folder / "states.jsonl").exists()


def test_fetch_artifact_rejects_hash_mismatch(tmp_path: Path) -> None:
    zip_path, _ = _artifact(tmp_path)
    shared = tmp_path / "drive"
    export_zip(zip_path, shared / "artifacts")
    with pytest.raises(ValueError, match="sha256"):
        fetch_artifact(
            "probe_states",
            file_name=zip_path.name,
            drive_file_id="x",
            sha256="0" * 64,
            shared_dir=shared,
            cache_dir=tmp_path,
        )


def test_fetch_artifact_replaces_stale_extraction(tmp_path: Path) -> None:
    zip_path, sha = _artifact(tmp_path)
    shared = tmp_path / "drive"
    export_zip(zip_path, shared / "artifacts")
    stale = tmp_path / "c" / "probe_states"
    stale.mkdir(parents=True)
    (stale / "old.jsonl").write_text("stale")
    folder = fetch_artifact(
        "probe_states",
        file_name=zip_path.name,
        drive_file_id="x",
        sha256=sha,
        shared_dir=shared,
        cache_dir=tmp_path / "c",
    )
    assert not (folder / "old.jsonl").exists()
    assert (folder / "states.jsonl").exists()


@pytest.mark.parametrize(
    ("variable", "expected"),
    [("COLAB_RELEASE_TAG", "colab"), ("KAGGLE_KERNEL_RUN_TYPE", "kaggle"), (None, "local")],
)
def test_detect_platform(
    variable: str | None, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    if variable:
        monkeypatch.setenv(variable, "1")
    assert detect_platform() == expected


def _one_file_zip(root: Path) -> tuple[Path, str]:
    folder = root / "run"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    return package_run(folder)


def test_extract_verified_zip_replaces_the_target(tmp_path: Path) -> None:
    zip_path, sha = _one_file_zip(tmp_path)
    target = tmp_path / "extracted"
    target.mkdir()
    (target / "old.txt").write_text("stale")
    assert extract_verified_zip(zip_path, sha256=sha, target=target) == target
    assert sorted(p.name for p in target.iterdir()) == ["a.txt"]


def test_extract_verified_zip_rejects_a_wrong_hash(tmp_path: Path) -> None:
    zip_path, _ = _one_file_zip(tmp_path)
    target = tmp_path / "extracted"
    with pytest.raises(ValueError):
        extract_verified_zip(zip_path, sha256="0" * 64, target=target)
    assert not target.exists()
