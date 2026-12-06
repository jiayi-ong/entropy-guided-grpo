# Exploratory notebooks E1–E8

Each notebook answers one question that sets part of the main-run design. Each one runs
in 1–1.5 hours or less on a free Colab or Kaggle T4 (E2 runs on any CPU), writes its raw
rows and a decision record, and proposes values for `configs/explore/shared.json`. The
design behind them is in the exploratory-notebook spec; the shared code is in `src/`.

## What each notebook decides

| Notebook | Hardware | Time | Run after | Decides (keys in `shared.json`) |
|---|---|---|---|---|
| `E1_t4_memory_and_cost` | GPU | ~60 min | — | `model.revision`, `model.fallback_revision`, `model.gradient_checkpointing`, `grpo.micro_batch`, `grpo.groups_per_update`, `cost.seconds_per_update`, a first `grpo.updates_per_run` |
| `E2_reward_signal` | CPU | ~20 min | — | `reward.move_cost`; confirms `reward.information_weight` and `reward.information_discount` |
| `E3_sft_warm_start_and_headroom` | GPU (Colab) | ~75 min | E1 | `sft.start`, `shared_store.artifacts` (SFT adapter, probe states, held-out demonstrations) |
| `E4_grpo_update_audit` | GPU | ~60 min | E3 | `grpo.group_size`, `grpo.scale_rewards`, `grpo.loss_type`, `grpo.beta`, `grpo.learning_rate`; E4's sibling samples |
| `E5_reward_arm_pilot` | GPU | ~90 min | E4 | freezes `reward.*` and the `eval` protocol; flags exploits |
| `E6_learning_curve_forecast` | GPU | ~60 min | E5 (or provisional settings) | `grpo.updates_per_run` |
| `E7_rollout_throughput` | GPU | ~45 min | E1 | whether to change the rollout driver, and its batch size |
| `E8_question_preferences_dpo` | GPU | ~60 min | E3 | whether DPO becomes a secondary baseline |

**Run order.** E1, E2 and E7 can run now, in parallel. E3 needs E1. E4 and E8 need E3. E5
needs E4. E6 needs E5, or runs in parallel with provisional settings. Two later reads are
optional: E7's coverage section uses E4's sibling samples (`e4_siblings`) once they are
registered, and E8's cost comparison reads E5's decision record
(`results/explore/E5/summary.json`) once it is committed. A notebook that needs
an undecided value stops in its "required values" cell and names the notebook to run first
(see the `pending` map in `shared.json`).

## Running a notebook

1. Open the notebook in Colab or Kaggle (File → Open notebook → GitHub, this repository)
   and pick a GPU runtime (T4) with Python 3.12. E2 needs no GPU.
2. **Kaggle:** turn on Internet in the notebook settings (it needs a phone-verified
   account). Optionally add a secret named `HF_TOKEN`. **Colab:** optionally add the secret
   `HF_TOKEN`. The models are public; the token only avoids anonymous rate limits.
3. Run the first cell. It clones the repository at `GIT_REF`, installs the locked
   packages, and the first time asks you to restart the runtime. Restart, then run all
   cells again; the install is skipped once its marker matches the lockfile.
4. Run the rest top to bottom. Each run writes a folder
   `runs/explore/E#/<UTC time>-<sha7>-<mode>/` with `config.json`, `environment.json`, the
   raw `*.jsonl` rows, `figures/`, `summary.json` and `decision.md`.

**`GIT_REF`.** While developing, `GIT_REF` is a branch name. For any run whose numbers you
report, set it to a full commit SHA in the first cell, so the run can be repeated exactly.
`environment.json` records the commit that actually ran.

**Modes.** `EXPLORE_MODE=pilot` (the default) is the real run. `EXPLORE_MODE=smoke` runs a few
fixture games on CPU with a tiny local model; CI uses it to check the plumbing, and its
numbers mean nothing.

## The shared Drive folder

One-time setup, by the folder's owner:
1. Create a folder `egrpo-shared/` in your Google Drive.
2. Share it with the teammates as editors.
3. Set General access to "Anyone with the link can view", so Kaggle can download from it.
   Nothing in it is secret: the code and the game manifests are public.

Each teammate, once: in Drive, right-click `egrpo-shared` → Organize → Add shortcut → My
Drive. On Colab it then appears at `/content/drive/MyDrive/egrpo-shared`.

**Where results go.** The last cell zips the run folder (without large tensors) and prints
its sha256. On Colab the zip is copied to `egrpo-shared/E#/`. On Kaggle it is written to
`/kaggle/working/`: download it from the Output tab and upload it to `egrpo-shared/E#/` by
hand.

**Artifacts used by later notebooks** (the SFT adapter, probe states, held-out
demonstrations, E4's sibling samples) are single zips under `egrpo-shared/artifacts/`. To
register one:
1. In Drive, right-click the zip → Share → Copy link. The file ID is the part between
   `/d/` and `/view`.
2. Add an entry to `shared_store.artifacts` in `configs/explore/shared.json`:
   `"sft_adapter": {"drive_file_id": "<ID>", "sha256": "<sha printed by the notebook>"}`.
3. Commit the change. Later notebooks download the zip by its ID and refuse it if the
   sha256 differs.

## Recording a decision

1. Fill in the four open sections of the decision-record cell and run it again.
2. Copy the run's `summary.json`, `decision.md` and `figures/` into `results/explore/E#/`
   (small files only; the raw rows stay in the Drive zip).
3. Change the decided keys in `configs/explore/shared.json`, remove them from `pending`, and
   commit everything together, citing the run folder name in the commit message.
