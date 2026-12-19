# Notebooks: run in order

The experiments are in [`experiments/`](experiments/README.md). The notebooks here prepare the data
and check the game, the base model, the baselines and the parser. 06 and 07, a training and an
evaluation template that no experiment used, were removed on 2026-12-18.

Each notebook is a runnable entry point. Settings are listed at the top of each
notebook; the reusable logic lives in `src/` and is imported.

| Notebook | Owner | What it does |
| --- | --- | --- |
| 01_data.ipynb | Person A | Load the dataset spec, audit profiles, build named/anonymous variants and train/dev/test/reserved manifests |
| 02_environment.ipynb | Person A | Play manifest games through the shared environment; per-move entropy and expected information gain; EIG reward; greedy rollout |
| 03_baseline_rollouts.ipynb | Person A | Greedy rollouts of the untrained base model on dev games, named vs anonymous; browse a saved run game by game and move by move |
| 04_controller_baselines.ipynb | Person B | Random and greedy-EIG scripted controllers on the dev games; browse their games move by move |
| 05_parser_audit.ipynb | Person B | Score the API question parser on labelled dev questions (gate G1); overall tables and a question-by-question browser |
| 08_web_replays.ipynb | Web game | Record a model's games on the 200 dev games for the web game (Colab, T4); see `webapp/README.md`. It runs only at the commit it pins |

01, 02 and 04 need only the CPU environment and make no API calls. 03 downloads the base
model from Hugging Face on first run (only when `PLAY_NEW_RUN = True`). 05 calls the
parser API and needs a model ID and an API key. Locally, put the key in the project's
`.env` file (copy `.env.example`; git ignores `.env`), and 05 loads it.

## Conda setup

From the repository root (the folder with `environment.yml`):

```sh
conda env create -f environment.yml
conda activate entropy-guided-grpo
python -m ipykernel install --user --name entropy-guided-grpo --display-name "Python 3.12 (entropy-guided-grpo)"
pytest
```

Then run `jupyter lab` (or open a notebook in VS Code) and choose the kernel
"Python 3.12 (entropy-guided-grpo)". After `uv.lock` changes, regenerate
`requirements-conda.txt` (command at the top of that file) and run
`conda env update -f environment.yml --prune`.

The uv setup in the top-level README still works and installs the same versions.

## Troubleshooting (Windows)

### `ModuleNotFoundError` for a project package

`ModuleNotFoundError: No module named 'game_environment'` (or any other package
in `src/`) means the notebook is running on a kernel that is not the project
environment. The notebooks import the project as an installed package, so they
only work on the project kernel. On Windows, if the `entropy-guided-grpo` kernel
is not registered, the editor can fall back to a system Python. That Python may
have `ipykernel`, but it does not have this project installed.

To fix it with uv, run these commands from the repository root in PowerShell:

```powershell
uv sync --locked --extra cpu --group dev --group notebook
uv run --locked --extra cpu python -m ipykernel install --user --name entropy-guided-grpo --display-name "Python 3.12 (entropy-guided-grpo)"
```

Then choose the kernel "Python 3.12 (entropy-guided-grpo)". In VS Code, run
*Developer: Reload Window* first if the kernel is not listed. To check which
Python a kernel uses, run `import sys; print(sys.executable)` in a cell. With
the uv setup, the path should end in `.venv\Scripts\python.exe`.

`pyproject.toml` makes `notebook` a default uv group, so later `uv sync` runs
keep `ipykernel` installed. If you sync with `--no-default-groups` or
`--only-group`, `ipykernel` is removed and the kernel fails with
`No module named ipykernel_launcher`.

### `PermissionError(13)` on the first Hugging Face download

If `03_baseline_rollouts.ipynb` fails while loading the model with
`ConnectionError: (ProtocolError('Connection aborted.', PermissionError(13, 'Permission denied')), ...)`,
the network is usually fine. Run this in a notebook cell:

```python
import os; print(os.environ.get("SSLKEYLOGFILE"))
```

If it prints a path, that is the cause. When the `SSLKEYLOGFILE` environment
variable is set, the HTTP library (urllib3) tries to write TLS keys to that
file. If Python cannot open the file, every HTTPS request fails before it is
sent. The variable usually comes from VS Code being opened from a browser (for
example through a `vscode://` link): VS Code and its kernels then inherit the
browser's environment. To fix it, close every VS Code window and reopen VS Code
from the Start menu or taskbar. The cell above should then print `None`.
