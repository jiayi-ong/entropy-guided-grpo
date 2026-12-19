# Checking and re-running this project

This guide is for a reader who did not take part in the project and wants to check its results or
repeat a run. It says what can be checked without a GPU, how to repeat each past run, and what
cannot be repeated exactly.

| You want to | You need | Time | Section |
|---|---|---|---|
| recompute the verdicts on H1 and H2 | a laptop | minutes | [1](#1-check-the-verdicts-without-a-gpu) |
| read how a number came about | the repository | — | [2](#2-trace-a-number-to-its-run) |
| check that a run's code still runs | a laptop | about a minute per notebook | [3](#3-test-a-runs-code-on-a-laptop) |
| repeat a run in full | Colab with a T4, and the shared files (open to Columbia accounts) | minutes to 43 GPU-hours | [4](#4-repeat-a-past-run) |
| run a new experiment with today's code | Colab with a T4, and the shared files | — | [5](#5-run-todays-version) |

## 1. Check the verdicts without a GPU

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, in a clone of `main`:

```sh
uv sync --locked --extra cpu --group dev --group notebook
uv run --locked --extra cpu pytest tests/test_recorded_verdicts.py -v
```

The four tests start from the committed results and apply each run's own verdict rule. They pass
only if the recomputed numbers equal the recorded ones.

| Test | Starts from | Verdict it must reproduce |
|---|---|---|
| H1 with per-game credit (E14) | M on each of the 500 test games, for 20 runs | no gain as large as 10% |
| H1 with per-move credit (E15) | M and wins on each of the 500 test games, for 10 runs | supported |
| H2, first half (E15): arm I against arm B | the dev curves of every run | no gain as large as the 5% bar |
| H2, second half (E15): arm I against arm U | the dev curves of every run | no gain as large as the 5% bar |

The whole test suite is `uv run --locked --extra cpu pytest`.

## 2. Trace a number to its run

1. Start with the [central history](../results/experiments/README.md). Its timeline lists every run,
   also the failed ones and those that were not kept. Its section 9 lists the open questions.
2. Open the run's folder. `decision.md` is the record, with dated notes for later corrections.
   `config.json` and `environment.json` hold the settings and the commit. `summary.json` and the
   small raw files hold the numbers, and `notebook.ipynb` is the notebook as it ran.
3. The large raw files (every sampled game, gradients, adapters) are only in the run's zip on
   Drive. The history gives the zip's name and sha256.

The [final audit](findings-2026-12-18-final-audit.md) says which numbers were checked, how, and what
did not match.

## 3. Test a run's code on a laptop

Every notebook has a smoke mode: a few fixture games with a tiny model, on a CPU. It shows that the
code runs; its numbers mean nothing. For a past run, use its commit from the table in section 4:

```sh
git checkout <commit>
uv sync --locked --extra cpu --group dev --group notebook
# macOS, Linux:
RUN_NOTEBOOK_SMOKE=1 uv run --locked --extra cpu pytest tests/test_explore_notebooks.py -k E4_
# Windows PowerShell:
$env:RUN_NOTEBOOK_SMOKE = "1"; uv run --locked --extra cpu pytest tests/test_explore_notebooks.py -k E4_
```

On 2026-12-18 this was done for every notebook in the table, from fresh copies of the repository on
Windows: 29 pairs of a commit and a notebook, for the 32 runs. 28 passed. E7 at `1dc9167` stopped,
because its smoke mode at that commit still downloads E4's samples from Drive. Today's E7 does not.
The copies shared one environment, today's, which has every package version that the runs used.

## 4. Repeat a past run

**The inputs.** The notebooks read their start model and saved states from a Google Drive folder,
`egrpo-shared`. Each file's sha256 is in `configs/explore/shared.json` at the run's commit, and the
notebook checks it. If the run's row below says *none*, skip this part, except for creating the folder
in step 1.

**Access to the files.** The project's folder is open to Columbia University accounts: anyone who is
signed in with one can open the links below. A reader without such an account can ask the
repository's owner for copies. Sections 1 and 2 need none of these files.

1. Sign in to Google Drive with your Columbia account, and use Colab with the same account. In *your
   own* My Drive, create a folder named `egrpo-shared`, with a folder `artifacts` in it. The
   notebooks write their results there, so a shortcut to the project's folder, which you can only
   read, is not enough.
2. Copy the files that the run's row names into `artifacts`. Open the link, choose "Make a copy",
   move the copy there, and give it exactly the name in this table (Drive adds "Copy of" in front).

| File | Runs marked "(iteration 1)" | All other runs |
|---|---|---|
| start adapter | [`sft_adapter.zip`](https://drive.google.com/file/d/16WhhPt3RcyALU93g9WhVONAASXGaBw3M/view) | [`sft_adapter-20261209T060547Z-3440aa4-pilot.zip`](https://drive.google.com/file/d/1zt6xUhGi6kq1JCcOVRUIUZfqNe1199eU/view) |
| probe states | [`probe_states.zip`](https://drive.google.com/file/d/1N8ixrHrvDPllmFvZauW35uCS8EzOFnju/view) | [`probe_states-20261209T060547Z-3440aa4-pilot.zip`](https://drive.google.com/file/d/1foGyFDjv9YdHz3NUrOlTD4EiCdbmYPNN/view) |
| held-out demonstrations | [`heldout_demos.zip`](https://drive.google.com/file/d/1XWWVXUBDexYwI-4GoZj_erZMiYgPZH3R/view) | [`heldout_demos-20261209T060547Z-3440aa4-pilot.zip`](https://drive.google.com/file/d/14haZ5wONDd4LZF_LziIEUCjKOSNOFCAC/view) |
| E4's samples | [`e4_siblings.zip`](https://drive.google.com/file/d/12QuKwQtlJbtGqlVNX142Y-eRX0VZmPto/view) | [`e4_siblings-20261209T074737Z-163ad0f-pilot.zip`](https://drive.google.com/file/d/13CcAo8tTL7bSvuWpgP4e6nqiiP25P05T/view) |

3. A row that names an earlier run needs that run's zip, in the same place as in the project's
   folder: `E11/<name>.zip` or `E12/<name>.zip`. The history gives each name. The owner can give you
   the link to the whole folder.
4. E14's search also reads two of E13's runs: `progress.json`, and `B_game-s1.zip` and
   `B_game-s2.zip` in `runs/`, all in `E13/17ab8db-818f76f0-pilot/`. Without them it does not stop, but
   it starts with less information than the recorded search had.

**Copy the files before you start.** When a file is not in your folder, the notebook tries to
download it without signing in, and that fails because the folder is not public.

**The steps.**
1. Open the link in the *commit* column. It opens the notebook at the run's commit in Colab.
2. Choose the hardware in the table. Training needs the T4's 16 GB.
3. In the first cell, set `GIT_REF` to the full commit in the link. In E13, E14 and E15 it is
   already set, to the commit whose code ran.
4. Make the edits in the table.
5. Run all cells. The first cell installs the locked packages and asks for one restart. Restart, and
   run all cells again.

All runs used the same lockfile, and today's lockfile keeps every one of its versions (it only adds
the web game's packages). At these commits the folders are still called `explore`.

| It. | Run and its record | Open at commit | Edits besides `GIT_REF` | Hardware | Time | Files from Drive |
|---|---|---|---|---|---|---|
| 1 | [E1 `20261207T031047Z`](../results/experiments/iteration-1-pre-hint/E1-20261207T031047Z-93f24be-pilot/decision.md) | [`733c52d`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/733c52de9d39474db5b7add6fd5586b2ecba6b7f/notebooks/explore/E1_t4_memory_and_cost.ipynb) | none | T4 | about 1 h (planned) | none |
| 1 | [E3 `20261207T043814Z`](../results/experiments/iteration-1-pre-hint/E3-20261207T043814Z-977af7b-pilot/decision.md) | [`71bd8d6`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/71bd8d636c3532471467b8b76049fb9f28780337/notebooks/explore/E3_sft_warm_start_and_headroom.ipynb) | `TIME_BUDGET_MIN = 120`, `sft_epochs` 3, `MASKS_INSPECTED = 1` | T4 | about 1.6 h (planned) | none |
| 1 | [E2 `20261207T143225Z`](../results/experiments/iteration-1-pre-hint/E2-20261207T143225Z-a3aefb5-pilot/decision.md) | [`a3aefb5`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/a3aefb5b3f9fd80b56d29e49b935c7ac90fc6617/notebooks/explore/E2_reward_signal.ipynb) | `games` 2000 | CPU | about 5 min (planned) | none |
| 1 | [E4 `20261207T162909Z`](../results/experiments/iteration-1-pre-hint/E4-20261207T162909Z-1471ce9-pilot/decision.md) | [`1471ce9`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/1471ce998112e85ecb36a3d3ef5f0748d9164fe9/notebooks/explore/E4_grpo_update_audit.ipynb) | `TIME_BUDGET_MIN = 480`, `sibling_games` 200, `updates` 80 | T4 | 1.8 h | start adapter (iteration 1) |
| 1 | [E5 `20261207T201810Z`](../results/experiments/iteration-1-pre-hint/E5-20261207T201810Z-9811dad-pilot/decision.md) | [`9811dad`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/9811dad5366ea2b560ed64dde85fe6ebf0f5a78f/notebooks/explore/E5_reward_arm_pilot.ipynb) | `TIME_BUDGET_MIN = 240`, `arm_minutes` 40 | T4 | about 2.5 h (3 arms of 40 min, plus checks) | start adapter, probe states (iteration 1) |
| 1 | [E7 `20261207T225105Z`](../results/experiments/iteration-1-pre-hint/E7-20261207T225105Z-1dc9167-pilot/decision.md) | [`1dc9167`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/1dc91671c29455deac59a1c9afd547925aa0562f/notebooks/explore/E7_rollout_throughput.ipynb) | none | T4 | 10 min | start adapter, E4's samples (iteration 1) |
| 1 | [E6 `20261207T232307Z`](../results/experiments/iteration-1-pre-hint/E6-20261207T232307Z-1dc9167-pilot/decision.md) | [`1dc9167`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/1dc91671c29455deac59a1c9afd547925aa0562f/notebooks/explore/E6_learning_curve_forecast.ipynb) | `TIME_BUDGET_MIN = 240` | T4 | 2 h 42 min or more | start adapter, probe states, held-out demonstrations (iteration 1) |
| 1 | [E5 `20261208T222936Z`](../results/experiments/iteration-1-pre-hint/E5-20261208T222936Z-1dc9167-pilot/decision.md) | [`1dc9167`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/1dc91671c29455deac59a1c9afd547925aa0562f/notebooks/explore/E5_reward_arm_pilot.ipynb) | `TIME_BUDGET_MIN = 240`, and `SHARED["grpo"]["learning_rate"] = 1e-4` after the configuration is read; cells added after the run | T4 | not recorded | start adapter, probe states (iteration 1) |
| 2 | [E3 `20261209T060547Z`](../results/experiments/iteration-2-candidate-hint/E3-20261209T060547Z-3440aa4-pilot/decision.md) | [`3440aa4`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/3440aa43dd6bf84a4de073ad3a5c1bb6401fbba1/notebooks/explore/E3_sft_warm_start_and_headroom.ipynb) | `TIME_BUDGET_MIN = 120`, `sft_epochs` 3, `MASKS_INSPECTED = 1` | T4 | about 1.6 h (planned) | none |
| 2 | [E4 `20261209T074737Z`](../results/experiments/iteration-2-candidate-hint/E4-20261209T074737Z-163ad0f-pilot/decision.md) | [`163ad0f`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/163ad0f9d0c184e285a9c322f3347d0ad219145c/notebooks/explore/E4_grpo_update_audit.ipynb) | none; cells added after the run | T4 | 2.6 h | start adapter |
| 2 | [E5 `20261209T110333Z`](../results/experiments/iteration-2-candidate-hint/E5-20261209T110333Z-6bc671a-pilot/decision.md) | [`6bc671a`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/6bc671a135e818b01622a191b5a0405227f72055/notebooks/explore/E5_reward_arm_pilot.ipynb) | `TIME_BUDGET_MIN = 180` | T4 | under 3 h (its budget) | start adapter, probe states |
| 2 | [E6 `20261213T170153Z`](../results/experiments/iteration-2-candidate-hint/E6-20261213T170153Z-6bc671a-pilot/decision.md) | [`6bc671a`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/6bc671a135e818b01622a191b5a0405227f72055/notebooks/explore/E6_learning_curve_forecast.ipynb) | `TIME_BUDGET_MIN = 240` | T4 | ran out of memory at update 140 | start adapter, probe states, held-out demonstrations |
| 2 | [E1 `20261213T220954Z`](../results/experiments/iteration-2-candidate-hint/E1-20261213T220954Z-c951065-pilot/decision.md) | [`c951065`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/c9510650c44aaaa4c73051cc06ff5dfe59c00710/notebooks/explore/E1_t4_memory_and_cost.ipynb) | none | T4 | about 1 h (planned) | none |
| 3 | [E1 `20261213T235542Z`](../results/experiments/iteration-3-memory-and-curve/E1-20261213T235542Z-2f433a1-pilot/decision.md) | [`2f433a1`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/2f433a1ed83f5c3adc9864eaca507077bf7cef4e/notebooks/explore/E1_t4_memory_and_cost.ipynb) | none | T4 | about 1 h (planned) | none |
| 3 | [E4 `20261214T025334Z`](../results/experiments/iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/decision.md) | [`82bfe64`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/82bfe648213240e1d117877cf192f619b592c5dc/notebooks/explore/E4_grpo_update_audit.ipynb) | none | T4 | 50 min | start adapter |
| 3 | [E10 `20261215T051411Z`](../results/experiments/iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/decision.md) | [`8ec6b5c`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/8ec6b5cd89a48e2c615f5b44a1eb28a188b9280f/notebooks/explore/E10_signal_screen_cpu.ipynb) | none | CPU | about 5 min | E4's samples |
| 3 | [E11 `20261215T051847Z`](../results/experiments/iteration-3-memory-and-curve/E11-20261215T051847Z-8ec6b5c-pilot/decision.md) | [`8ec6b5c`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/8ec6b5cd89a48e2c615f5b44a1eb28a188b9280f/notebooks/explore/E11_signal_screen_gpu.ipynb) | `TIME_BUDGET_MIN = 240` | T4 | 67 min | start adapter |
| 3 | [E10 `20261215T201144Z`](../results/experiments/iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/decision.md) | [`906ab6b`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/906ab6b27e35e4e04f5095ff959851f86d64b0b4/notebooks/explore/E10_signal_screen_cpu.ipynb) | none | CPU | about 5 min | E4's samples; E11's first run |
| 3 | [E11 `20261215T203138Z`](../results/experiments/iteration-3-memory-and-curve/E11-20261215T203138Z-ac4acad-pilot/decision.md) | [`ac4acad`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/ac4acad50f63553848f2ab91bf8a7d89e942cb13/notebooks/explore/E11_signal_screen_gpu.ipynb) | none | T4 | about 3 h | start adapter |
| 3 | [E10 `20261216T024151Z`](../results/experiments/iteration-3-memory-and-curve/E10-20261216T024151Z-12802a7-pilot/decision.md) | [`12802a7`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/12802a7710577111525e3bec414c1b86d526bf0a/notebooks/explore/E10_signal_screen_cpu.ipynb) | none | CPU | about 10 min | E4's samples; E11's first two runs |
| 3 | [E11 `20261216T031700Z`](../results/experiments/iteration-3-memory-and-curve/E11-20261216T031700Z-a4b8da0-pilot/decision.md) | [`a4b8da0`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/a4b8da038d93d78eceaeae76edd1063d8b869161/notebooks/explore/E11_signal_screen_gpu.ipynb) | none | T4 | about 1 h | start adapter |
| 3 | [E10 `20261216T052915Z`](../results/experiments/iteration-3-memory-and-curve/E10-20261216T052915Z-8e08f69-pilot/decision.md) | [`8e08f69`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/8e08f69b5bbd30b6afede482524112cdc5a98f5b/notebooks/explore/E10_signal_screen_cpu.ipynb) | none | CPU | about 10 min | E4's samples; E11's first three runs |
| 3 | [E12 `20261216T065529Z`](../results/experiments/iteration-3-memory-and-curve/E12-20261216T065529Z-16b1896-pilot/decision.md) | [`16b1896`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/16b18968a4c9dae1ee57be4fa122357d160e58c1/notebooks/explore/E12_arm_b_learning_probe.ipynb) | none | T4 | 1 h 50 min | start adapter, probe states |
| 3 | [E10 `20261216T083601Z`](../results/experiments/iteration-3-memory-and-curve/E10-20261216T083601Z-add056b-pilot/decision.md) | [`add056b`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/add056bf7e58c51299b848a3326d769114c9a5a6/notebooks/explore/E10_signal_screen_cpu.ipynb) | none | CPU | about 10 min | E4's samples; E11's first three runs |
| 3 | [E12 `20261216T090854Z`](../results/experiments/iteration-3-memory-and-curve/E12-20261216T090854Z-16b1896-pilot/decision.md) | [`16b1896`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/16b18968a4c9dae1ee57be4fa122357d160e58c1/notebooks/explore/E12_arm_b_learning_probe.ipynb) | `RUN_SETTING = "c0.01_lr1e-4"` | T4 | 1 h 45 min | start adapter, probe states |
| 3 | [E10 `20261216T091658Z`](../results/experiments/iteration-3-memory-and-curve/E10-20261216T091658Z-40e48bb-pilot/decision.md) | [`40e48bb`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/40e48bbe24c13c770f67d880c7261c588d400d65/notebooks/explore/E10_signal_screen_cpu.ipynb) | none | CPU | about 10 min | E4's samples; E11's first three runs |
| 3 | [E11 `20261216T180348Z`](../results/experiments/iteration-3-memory-and-curve/E11-20261216T180348Z-f818244-pilot/decision.md) | [`f818244`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/f818244d44c65159dac0dfe80e050a5ffb70c8b1/notebooks/explore/E11_signal_screen_gpu.ipynb) | none | T4 | about 70 min | start adapter |
| 3 | [E12 `20261216T194257Z`](../results/experiments/iteration-3-memory-and-curve/E12-20261216T194257Z-16b1896-pilot/decision.md) | [`16b1896`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/16b18968a4c9dae1ee57be4fa122357d160e58c1/notebooks/explore/E12_arm_b_learning_probe.ipynb) | `RUN_SETTING = "c0.05_lr2e-5"` | T4 | 2 h 5 min | start adapter, probe states |
| 3 | [E12 `20261216T215608Z`](../results/experiments/iteration-3-memory-and-curve/E12-20261216T215608Z-16b1896-pilot/decision.md) | [`16b1896`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/16b18968a4c9dae1ee57be4fa122357d160e58c1/notebooks/explore/E12_arm_b_learning_probe.ipynb) | `RUN_SETTING = "c0.05_lr1e-4"` | T4 | 2 h 3 min | start adapter, probe states |
| 3 | [E13 `17ab8db-818f76f0`](../results/experiments/iteration-3-memory-and-curve/E13-17ab8db-818f76f0-pilot/decision.md) | [`7232195`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/72321951c26b5f6ea26a27ef9de82f161110c36c/notebooks/explore/E13_per_move_credit_in_training.ipynb) | none: `GIT_REF` is already set | T4 | 11 h 10 min (6 runs) | start adapter, probe states; E12's third run |
| 3 | [E14 `c43aa2b-f21c0a69`](../results/experiments/iteration-3-memory-and-curve/E14-c43aa2b-f21c0a69-pilot/decision.md) | [`50f68f3`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/50f68f3b61ab11a249438911073f6c94570befff/notebooks/explore/E14_automatic_search.ipynb) | none: `GIT_REF` is already set | T4 or L4, several sessions | 43.4 GPU-hours (search 16.2, test 27.0) | start adapter; two of E13's runs |
| 3 | [E15 `f8c706a-d29714d5`](../results/experiments/iteration-3-memory-and-curve/E15-f8c706a-d29714d5-main/decision.md) | [`3682f35`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/3682f358a904c657cd593c3af13d8f31cd10be21/notebooks/explore/E15_main_run_h1_h2.ipynb) | none: `GIT_REF` is already set | T4 | 18 h 44 min (11 items) | start adapter, probe states |

Times are measured where the record gives one, and otherwise the notebook's plan. "(iteration 1)"
means the older start model, before the candidate hint; `shared.json` at that commit names it.

**After the runs.** E14's verdict comes from a second notebook,
[`E14_analysis` at `50f68f3`](https://colab.research.google.com/github/jiayi-ong/entropy-guided-grpo/blob/50f68f3b61ab11a249438911073f6c94570befff/notebooks/explore/E14_analysis.ipynb),
run once after every session has stopped. `E14_search_review` and `E14_pairs_review` run locally, on
copies of the runs' zips in `temp/`; each names the folder it needs. E13 and E15 compute their
results in the same notebook.

## 5. Run today's version

The notebooks in [`notebooks/experiments/`](../notebooks/experiments/README.md) clone `main`. For a
run whose numbers you report, set `GIT_REF` to a full commit SHA. To add runs to E13, E14 or E15
over several sessions, pin the same commit in all of them: a new commit starts a new queue. The
guide's section "Running a notebook" has the details, and "Adding an experiment" the rules.

`notebooks/08_web_replays.ipynb` is the exception. It works only at the commit it pins, because it
reads the old folder names. `webapp/README.md` explains it.

## 6. What cannot be repeated exactly

- **A GPU run does not repeat bit for bit.** Runs with the same seed and data drifted apart from
  their second update (E13). Expect a repeated run to land within the spread between seeds, not on
  the recorded number. With per-game credit that spread is a standard deviation of about 0.36 moves
  on the dev games (E13, E14).
- **GPU types differ.** E14 mixed T4s and an L4, always the same type within a pair. Its findings
  report compares the two. Five of its 20 test runs were continued by a second session.
- **The test games are used up.** E14 and E15 both played the same 500 test games. A new test of H1
  needs new games, or must say that these were seen.
- **Large raw files are only on Drive,** in one person's account, open to Columbia accounts. The repository holds what the
  verdicts and the records' main numbers need, not every sampled game.
- **E13 saved no adapters.** E14's and E15's are in their zips.
- **Two executed notebooks were edited after their run:** E5 `20261208T222936Z` and E4
  `20261209T074737Z` gained analysis cells. Their records say so.
- **Commits were rewritten once,** on 2026-12-07, to remove a line from commit messages. Two run
  folders name the old commits: E1's `93f24be` is now `733c52d`, and E3's `977af7b` is now `71bd8d6`.
  The files are identical. [`sha-rewrite-2026-12-07.txt`](../results/experiments/sha-rewrite-2026-12-07.txt)
  has the full list.
- **Eight runs were made with a changed file in the working tree,** most likely a data report that
  every rebuild rewrote (the history's section 10). The game data were checked by hash in each run.
- **The parser audit calls a paid API.** Its replies are saved in `results/parser-audit-dev/`, so the
  scores can be recomputed, but a new run needs a key and may get other replies.
- **Branches.** Notebooks at old commits clone `rl-experiments` or `feat/guided-grpo` unless `GIT_REF` is
  set to a commit. Those of E10 at `add056b` and `40e48bb` and of E11 at `f818244` clone
  `feat/off-policy-learning`, which no longer exists. Setting `GIT_REF`, as above, works for all.
