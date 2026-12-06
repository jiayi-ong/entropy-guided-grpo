# Exploratory notebooks E1–E9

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
| `E7_rollout_throughput` | GPU | ~30 min | E3 | `rollout.driver` (keep the cached driver, or go back to the reference one) and `rollout.share_prompt_per_group` (both are code changes, in its decision record; `shared.json` has no `rollout` section) |
| `E8_question_preferences_dpo` | GPU | ~60 min | E3 | whether DPO becomes a secondary baseline |
| `E9_seed_variance_and_power` | GPU | ~90 min | E4 | `seeds.sampling`, and the main-run design: seeds per arm, test games, arms kept, interval method, seed protocol (`main.*` in its decision record; `shared.json` has no `main` section yet) |

**Run order.** E1 and E2 can run now, in parallel. E3 needs E1. E4, E7 and E8 need E3 (E7
plays from E3's start; it uses the current `grpo.group_size`, which E4 may still change). E5
needs E4. E6 needs E5, or runs in parallel with provisional settings. E9 needs E4 (it uses
E4's update settings) and runs alongside E5 and E6; finish it before the main runs fix how
many seeds each arm gets. Two later reads are
optional: E7's coverage section uses E4's sibling samples (`e4_siblings`) once they are
registered, and E8's cost comparison reads E5's decision record
(`results/explore/E5/summary.json`) once it is committed. A notebook that needs
an undecided value stops in its "required values" cell and names the notebook to run first
(see the `pending` map in `shared.json`).

**Game format.** Every notebook that uses the model plays games as chats
(`chat-transcript-v2`): the prompt is built with the tokenizer's chat template and our
system message, each action ends with the end-of-turn token, and the environment's feedback
is a user turn. The token limits in `shared.json` (`max_context_tokens` 1640,
`max_completion_length` 560) are the measured worst case for 16 candidates plus a small
margin; 32 candidates need a context of about 2,351.
Training and evaluation play with `CachedTransformersPolicy`, which keeps each game's KV
cache from move to move. See `docs/findings-2026-12-06-policy-context.md`.

## Run length

The times above are the defaults, sized to fit 1–1.5 hours. They are targets, not
measurements: no notebook has run on a T4 yet. Every notebook's config cell marks the keys
that set its run time with ⏱ and gives rough totals for longer settings. A "Run length"
table under the config cell says what each longer setting buys.

- **Assumed unit costs.** About 90 s per GRPO update (A1), about 1.5 s per greedy dev game at
  batch 32 (A2), and about 1 minute per probe pass over 128 states (A3). After E1, rescale
  every range by measured ÷ assumed. A1 and A2 were set before the chat format and before games
  kept their KV cache from move to move; E1 measures the real costs.
- **Raise `TIME_BUDGET_MIN` together with any ⏱ key.** Otherwise the time checks stop the run
  early. Only E5 and E6 turn extra time into more training by themselves.
- **Game counts have a ceiling.** With 16 candidates, the dev split has 200 games and the test
  split 500 (train: 2,000). Any dev-game key (`eval_games`, `probe_games`) tops out at 200;
  asking for more stops the notebook with an error.
- **No resume.** A disconnect loses the run. Run anything longer than about 3 hours on Kaggle
  as a background run (Save Version → Save & Run All). Kaggle allows about 12 hours per GPU
  session (some sources say 9) and about 30 GPU hours a week per account; check your account
  panel.
- **Where extra time pays, most first:**
  1. E6 `TIME_BUDGET_MIN` 180: the forecast is checked near the main-run length (about 100
     updates) instead of about 20.
  2. E9 `training_seeds` 4–6: the seed SD, which sets how many seeds each main arm needs, is
     known within [0.57, 3.7] × its estimate at 4 seeds instead of [0.52, 6.3] at 3.
  3. E5 `arm_minutes` 40: the arms are compared after about 27 updates instead of about 13.
  4. E4 `sibling_games` 16–32: the group-size decision rests on 32 prompts instead of 8.
  5. E3 `eval_games` 128: a narrower headroom interval near its 0.20 gate.
  6. E2 `games` 400–800: CPU only.

  E1 and E7 measure time; their larger error is an unrepresentative workload, which a longer
  run does not fix.
- **E5's default may not fit.** At A1–A3, E5's defaults need about 95–100 minutes, against a
  90-minute budget. Its up-front check then stops before any training: lower `probe_points`
  to 4, or raise `TIME_BUDGET_MIN` to 105.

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
