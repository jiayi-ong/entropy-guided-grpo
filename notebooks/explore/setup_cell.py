import os
import socket
import subprocess
import sys
from pathlib import Path

GIT_REF = "rl-experiments"  # Use a commit SHA for any run whose numbers are reported.
REPO = "https://github.com/jiayi-ong/entropy-guided-grpo.git"
HOSTED = {"COLAB_RELEASE_TAG": "colab", "KAGGLE_KERNEL_RUN_TYPE": "kaggle"}
PLATFORM = next((name for key, name in HOSTED.items() if key in os.environ), "local")
if PLATFORM == "local":
    PROJECT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
else:
    PROJECT = Path("/content" if PLATFORM == "colab" else "/tmp") / "entropy-guided-grpo"
    try:
        if PLATFORM == "colab":
            from google.colab import userdata

            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        else:
            from kaggle_secrets import UserSecretsClient

            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        print("No HF_TOKEN secret found; the public models download anonymously.")
    try:
        socket.create_connection(("github.com", 443), timeout=5).close()
    except OSError as error:
        raise RuntimeError("No internet. On Kaggle, turn on Internet in the settings.") from error
    if not PROJECT.exists():
        subprocess.check_call(["git", "clone", REPO, str(PROJECT)])
    subprocess.check_call(["git", "fetch", "origin", GIT_REF], cwd=PROJECT)
    subprocess.check_call(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=PROJECT)
    if PLATFORM == "colab":
        from google.colab import drive

        drive.mount("/content/drive")
    # Colab hides a subprocess's own output, so the setup output is captured and printed.
    print("Checking the locked packages; installing them takes a few minutes per runtime.")
    setup = subprocess.run(
        [sys.executable, "scripts/setup_hosted_runtime.py", "--extra", "cuda"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    print(setup.stdout[-3000:] + setup.stderr[-3000:])
    if setup.returncode == 3:
        raise SystemExit("Packages installed. Restart the runtime, then run all cells again.")
    if setup.returncode != 0:
        raise RuntimeError(f"Package setup failed (exit code {setup.returncode}); see above.")
os.chdir(PROJECT)
print(f"Platform: {PLATFORM}; project: {PROJECT}")
