# Run 1, before the candidate hint (reference only)

These are the saved notebooks, with their outputs, from the first round of E1 and E3–E6
runs on 2026-12-07 and 2026-12-08. In those runs the environment did not yet tell the model which
candidates were still possible (the "candidate hint", see
[`docs/decision-2026-12-08-candidate-hint.md`](../../../../docs/decision-2026-12-08-candidate-hint.md)).

**Their results are degenerate.** The model asked questions but ignored the answers when it
guessed, so it won only about as often as a random guess (1 in 16). Its play left GRPO
little to learn from:

- **E3:** the SFT-greedy start won 6 of 64 dev games. 50 of its 58 losses guessed a
  candidate that the answers had already ruled out.
- **E4:** sampled games won 6.1%, about chance. Only 21% of arm B's groups gave any
  learning signal.
- **E5** (`…222936Z` run): every policy played exactly 5 moves in all 200 dev games, and its
  guesses matched the answers no better than chance (guess fit 0.15–0.19, against 0.17 for
  a random guess). The dev metric M therefore could not show any change in efficiency.
- **E6** trained from the same start.

**E1 is here for a different reason.** Its results are not degenerate: it measures memory
and the cost of an update with scripted controller games, not the model's play. But it
measured them at the old token limits (560 completion and 1,640 context tokens), with games
that did not carry the hint. The hint raised the limits to 1,360 and 2,440 and lengthens
every game, so E1 is being re-run with it.

**These are not decision records.** The re-runs with the hint superseded their decisions:
E3, E4 and E5 were run again, and E1 and E6 will be. The decisions of record, and the E2
and E7 runs from this same round (which do not depend on the hint), are in
[`results/explore/`](../../../../results/explore/). The DPO notebook from this round is not
kept: it was retired.

**Numbering.** In these notebooks, "E9" means the seed-variance notebook (now E8), and "E8"
means the retired DPO notebook.

| File | Run | Commit |
|---|---|---|
| `E1_t4_memory_and_cost-20261207T031047Z-93f24be.ipynb` | `E1-20261207T031047Z-93f24be-pilot` | `93f24be`, now `733c52d` (\*) |
| `E3_sft_warm_start_and_headroom-20261207T043814Z-977af7b.ipynb` | `E3-20261207T043814Z-977af7b-pilot` | `977af7b`, now `71bd8d6` (\*) |
| `E4_grpo_update_audit-20261207T162909Z-1471ce9.ipynb` | `E4-20261207T162909Z-1471ce9-pilot` | `1471ce9` |
| `E5_reward_arm_pilot-20261207T223753Z-9811dad.ipynb` | `E5-20261207T223753Z-9811dad-pilot` | `9811dad` |
| `E5_reward_arm_pilot-20261208T222936Z-1dc9167.ipynb` | `E5-20261208T222936Z-1dc9167-pilot` | `1dc9167` |
| `E6_learning_curve_forecast-20261207T232307Z-1dc9167.ipynb` | `E6-20261207T232307Z-1dc9167-pilot` | `1dc9167` |

(\*) The run names keep the commit that ran. On 2026-12-07 the commit messages were rewritten,
which renamed these two commits; the code in each pair is identical.

The notebooks are kept exactly as they were run. Some local edits made before a run (for
example a longer `arm_minutes`) are recorded in their decision-record cells. Ruff skips this
folder (`pyproject.toml`), and the smoke tests do not run these notebooks.
