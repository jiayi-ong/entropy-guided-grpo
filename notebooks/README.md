# Notebooks: run in order

Each notebook is a runnable entry point. Settings are listed at the top of each
notebook; the reusable logic lives in `src/` and is imported.

| Notebook | Owner | What it does |
| --- | --- | --- |
| 01_data.ipynb | Person A | Load the dataset spec, audit profiles, build named/anonymous variants and train/dev/test/reserved manifests |
| 02_environment.ipynb | Person A | Play manifest games through the shared environment; per-move entropy and expected information gain; EIG reward; greedy rollout |
| 03_train.ipynb | Training | GRPO training and profiling |
| 04_evaluation.ipynb | Evaluation | Load a saved policy; evaluation sections still to be written |

01 and 02 need only the CPU environment and make no API calls.

## Conda setup

From the repository root (the folder with `environment.yml`):

```sh
conda env create -f environment.yml
conda activate entropy-guided-grpo
python -m ipykernel install --user --name entropy-guided-grpo --display-name "Python 3.12 (entropy-guided-grpo)"
pytest
```

Then open a notebook in VS Code or Jupyter and choose the kernel
"Python 3.12 (entropy-guided-grpo)". After `uv.lock` changes, regenerate
`requirements-conda.txt` (command at the top of that file) and run
`conda env update -f environment.yml --prune`.

The uv setup in the top-level README still works and installs the same versions.
