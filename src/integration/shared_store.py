"""Share notebook outputs through one Google Drive folder, checked by sha256 (spec §7.6).

On Colab the Drive folder is mounted, so artifacts are read and written by path. Kaggle
cannot mount Drive: it downloads artifacts by file ID over the public link with gdown,
and the person running the notebook uploads the run's zip by hand. Every artifact is a
single zip whose file name and sha256 are recorded in configs/experiments/shared.json, so a
partial download or a replaced file is caught before anything is loaded. Each run gives
its artifact zips new names, so a re-run never overwrites a zip another notebook uses.
"""

import os
import shutil
import zipfile
from pathlib import Path

from integration.artifacts import file_hash

# A fixed timestamp makes the zip's bytes, and so its sha256, depend only on the contents.
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def detect_platform() -> str:
    """Return "colab", "kaggle" or "local" from the variables each hosted runtime sets."""
    if "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    return "local"


def package_run(
    folder: Path, *, exclude_suffixes: tuple[str, ...] = (".pt", ".bin", ".safetensors")
) -> tuple[Path, str]:
    """Zip a folder deterministically next to itself.

    Args:
        folder: The run folder or artifact folder to zip.
        exclude_suffixes: File types left out. The default leaves out large tensors, which
            run folders do not need; pass () for an artifact such as an SFT adapter.

    Returns:
        The zip's path (folder.parent / "<folder name>.zip") and its sha256.
    """
    zip_path = folder.parent / f"{folder.name}.zip"
    files = sorted(
        path for path in folder.rglob("*") if path.is_file() and path.suffix not in exclude_suffixes
    )
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(folder).as_posix(), date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return zip_path, file_hash(zip_path)


def export_zip(zip_path: Path, destination: Path) -> Path:
    """Copy a zip into a folder (a mounted Drive folder or /kaggle/working) and verify it.

    Raises:
        OSError: If the copy's sha256 differs from the original's.
    """
    destination.mkdir(parents=True, exist_ok=True)
    copied = Path(shutil.copy2(zip_path, destination / zip_path.name))
    if file_hash(copied) != file_hash(zip_path):
        raise OSError(f"The copy of {zip_path.name} in {destination} differs from the original.")
    return copied


def fetch_artifact(
    name: str,
    *,
    file_name: str,
    drive_file_id: str,
    sha256: str,
    shared_dir: Path | None,
    cache_dir: Path,
) -> Path:
    """Get a shared artifact, check its sha256, and extract it into a fresh folder.

    Args:
        name: The artifact's name, for example "sft_adapter"; it names the extracted folder.
        file_name: The zip's name in the shared folder's artifacts/ folder. It names the run
            that made it, for example "sft_adapter-20261208T101500Z-1089a7c-pilot.zip".
        drive_file_id: The zip's Google Drive file ID, used when the folder is not mounted.
        sha256: The recorded hash of the zip.
        shared_dir: The mounted shared folder (Colab), or None to download (Kaggle, local).
        cache_dir: Where the zip is downloaded and extracted.

    Returns:
        cache_dir / name, holding exactly the zip's contents.

    Raises:
        ValueError: If the zip's sha256 differs from the recorded one.
    """
    mounted = shared_dir / "artifacts" / file_name if shared_dir else None
    if mounted is not None and mounted.exists():
        zip_path = mounted
    else:
        import gdown  # Installed by the "hosted" dependency group; needed only here.

        cache_dir.mkdir(parents=True, exist_ok=True)
        zip_path = cache_dir / file_name
        gdown.download(id=drive_file_id, output=str(zip_path), quiet=False)
    return extract_verified_zip(zip_path, sha256=sha256, target=cache_dir / name)


def extract_verified_zip(zip_path: Path, *, sha256: str, target: Path) -> Path:
    """Check a zip's sha256, then replace a folder with exactly the zip's contents.

    Used by `fetch_artifact`, and directly for a zip that is not a registered artifact,
    such as an earlier run's zip that a notebook reads (E10 reads E11's first run).

    Args:
        zip_path: The zip to open.
        sha256: The recorded hash of the zip.
        target: The folder to extract into; an existing folder is deleted first.

    Returns:
        target, holding exactly the zip's contents.

    Raises:
        ValueError: If the zip's sha256 differs from the recorded one. target is then
            left untouched.
    """
    found = file_hash(zip_path)
    if found != sha256:
        raise ValueError(f"{zip_path.name}: sha256 {found} does not match the recorded {sha256}.")
    if target.exists():
        shutil.rmtree(target)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target)
    return target
