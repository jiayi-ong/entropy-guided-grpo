"""Install the locked dependencies into the running Colab or Kaggle kernel.

Run from the project root: python scripts/setup_hosted_runtime.py --extra cuda

It follows the recipe in docs/NOTEBOOK_RUNTIME_AND_RESUME.md, plus the "hosted" group
(gdown). uv.lock is the source of truth. A marker file records the lockfile hash, so a
second run in the same runtime (for example after the required kernel restart) skips the
install. Every run also removes the preinstalled packages in CONFLICTING_PACKAGES.
This script deliberately uses only the standard library: it runs before the
project's own packages are installed.
"""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

MARKER = ".hosted_setup.json"
UV_VERSION = "0.13.9"
# The Python versions uv.lock is resolved for; must match requires-python in pyproject.toml.
SUPPORTED_PYTHONS = ((3, 12), (3, 13))
# Colab preinstalls these, built for its own torch. Once the locked torch replaces that torch,
# importing them fails, and transformers imports torchvision whenever it is installed, so
# `from transformers import PreTrainedModel` breaks ("operator torchvision::nms does not
# exist"). The project uses neither, and a test checks that neither is locked.
CONFLICTING_PACKAGES = ("torchvision", "torchaudio")
# Exit code meaning "packages changed; restart the kernel before importing them".
RESTART_EXIT = 3
WHEEL_INDEX = {
    "cuda": "https://download.pytorch.org/whl/cu126",
    "cpu": "https://download.pytorch.org/whl/cpu",
}


def check_python(version: tuple[int, int]) -> None:
    """Stop unless the kernel runs a Python version the lockfile is resolved for.

    Raises:
        SystemExit: With a message naming the version found.
    """
    if version not in SUPPORTED_PYTHONS:
        supported = " or ".join(f"{major}.{minor}" for major, minor in SUPPORTED_PYTHONS)
        raise SystemExit(
            f"Select a Python {supported} runtime; found {version[0]}.{version[1]}. "
            "Installing the locked wheels into another Python would fail or mix versions."
        )


def installed_conflicts() -> list[str]:
    """Return the packages in CONFLICTING_PACKAGES installed in this interpreter."""
    found = []
    for name in CONFLICTING_PACKAGES:
        try:
            importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        found.append(name)
    return found


def _lock_hash(project: Path) -> str:
    return hashlib.sha256((project / "uv.lock").read_bytes()).hexdigest()


def needs_install(project: Path, extra: str) -> bool:
    """Return False only when the marker records this lockfile and this extra."""
    marker = project / MARKER
    if not marker.exists():
        return True
    recorded = json.loads(marker.read_text(encoding="utf-8"))
    return recorded != {"lock_sha256": _lock_hash(project), "extra": extra}


def install(project: Path, extra: str) -> None:
    """Install the locked packages and the project (editable) into this interpreter."""
    python = sys.executable
    requirements = Path("/tmp/grpo-locked-requirements.txt")
    subprocess.check_call([python, "-m", "pip", "install", f"uv=={UV_VERSION}"])
    # Keep the hosted runtime's own Jupyter packages; add gdown for Drive downloads.
    groups = "--no-dev --no-group notebook --group hosted --no-emit-project --no-hashes".split()
    export = [python, "-m", "uv", "export", "--locked", "--extra", extra, *groups]
    subprocess.check_call([*export, "-o", str(requirements)], cwd=project)
    indexes = ["--index-url", "https://pypi.org/simple", "--extra-index-url", WHEEL_INDEX[extra]]
    strategy = ["--index-strategy", "unsafe-best-match"]
    pip_install = [python, "-m", "uv", "pip", "install", "--python", python]
    subprocess.check_call([*pip_install, *indexes, *strategy, "-r", str(requirements)])
    subprocess.check_call([*pip_install, "--no-deps", "--editable", "."], cwd=project)
    marker = {"lock_sha256": _lock_hash(project), "extra": extra}
    (project / MARKER).write_text(json.dumps(marker), encoding="utf-8")


def main() -> None:
    """Remove conflicts and install once per runtime; exit with RESTART_EXIT on any change.

    A change needs a restart because the kernel may already hold an old or broken import.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", choices=sorted(WHEEL_INDEX), default="cuda")
    arguments = parser.parse_args()
    check_python(sys.version_info[:2])
    project = Path.cwd()
    conflicts = installed_conflicts()
    if conflicts:
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", *conflicts])
        print(f"Removed preinstalled packages built for another torch: {', '.join(conflicts)}.")
    if needs_install(project, arguments.extra):
        install(project, arguments.extra)
        print("Installed the locked packages.")
    elif not conflicts:
        print("Locked packages already installed.")
        return
    raise SystemExit(RESTART_EXIT)


if __name__ == "__main__":
    main()
