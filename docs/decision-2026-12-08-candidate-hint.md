# Decision (2026-12-08): show the candidates still possible (the "candidate hint")

**Status.** Adopted for the re-runs of E3, E4 and E5, for E6, and (on 2026-12-13) for E1, E7
and E8. It is not yet a decision for the main runs. E2 has not been updated (see
[Notebooks not updated](#notebooks-not-updated)): it does not need the flag.

## In short

After every move, the environment now tells the model which candidates are still
consistent with the answers so far. Our exploratory runs showed that the model asks
reasonable questions but then ignores the answers when it guesses, so it wins only by
chance. The hint takes over this bookkeeping. It is not cheating: the list follows from
public information only. It should give GRPO far more wins to learn from. More
importantly, wins then depend on how good the questions were, which is what the research
question is about. The price is a narrower claim, a new set of pilot runs, and longer
token limits.

## What the model sees

Each feedback turn gets one extra line. The first prompt is unchanged.

Before:

```
Environment: yes. Moves remaining: 18.
Next action:
```

After:

```
Environment: yes. Moves remaining: 18.
Still possible: G2 G5 G9 G11.
Next action:
```

The list uses the same G numbers as the candidate table, in table order. It appears after
every move that does not end the game, including repeats and invalid actions; those leave
the list unchanged.

## Why: the problem we found

- In the E3 pilot (greedy decoding, 64 dev games), the SFT warm start won 6 games (9.4%).
  50 of its 58 losses were guesses of a candidate the answers had already ruled out.
- In E4's first pilot (run `E4-20261207T150735Z-1885ccc-pilot`, 512 sampled games), it
  won 6.4%, about chance (1 in 16).
- In 106 of those games only one candidate was left when the model guessed, yet it won
  only 11% of them. The win rate was the same whether 1 or 6 candidates were left.
- A player who guessed at random among the candidates still possible would have won about
  47%.
- 78% of the groups of 4 games were all lost, and none was all won. A group whose games
  all score the same gives GRPO no signal.

So the model does not fail because it asks bad questions. It fails because it does not
track which candidates the answers have ruled out.

**Runs before the hint.** The saved notebooks and records of the first E1–E7 runs, made
without the hint, are kept as iteration 1 in
[`results/experiments/iteration-1-pre-hint/`](../results/experiments/iteration-1-pre-hint/). The
results of E3–E6 there are degenerate, and the hint superseded their decisions; the
iteration log ([`results/experiments/README.md`](../results/experiments/README.md)) says which runs
still hold. (This paragraph first pointed to `notebooks/explore/reference/run-1-pre-hint/`,
which moved there on 2026-12-13.)

## Is it cheating?

No. The list is computed only from the public table and the answers already given. Anyone
reading the game so far could write it down. It reveals nothing more about the hidden
animal; it only saves the model the work of combining the answers.

One technical detail keeps this true: the list is always printed in table order. The
environment stores the survivors as a Python set, whose order can change from run to run.

## What we expect it to change

These are expectations, not results. The E3–E5 re-runs test them.

1. **More wins, so more signal.** If the model simply guesses from the list, it should
   win about 47% of games instead of about 6%. All-lost groups should then drop from
   about 77% to roughly 8–24%. This assumes the model actually copies from the list,
   which nobody has tested yet.
2. **Wins start to reward good questions.** Today the guess ignores the answers, so a win
   is luck, whatever the questions were. That means arm B (speed) gets no information
   about questions, and only arm I's bonus rewards good ones. A comparison of I and B
   would then partly measure "B cannot learn" rather than "the bonus helps". With the
   list, the chance of winning is 1 / (number of candidates left), so good questions win
   more often. B gets a real signal, and I versus B becomes the fair test H1 intends.

## Costs and caveats

- **A narrower claim.** The result becomes "the model learns to choose questions when it
  is told which candidates remain", not full deduction. The trained model relies on the
  hint, so it must be evaluated with the hint too. This is a departure from the abstract
  and needs a row in README section 7 if the main runs adopt it. "Without the hint, the
  1.5B model ignores the answers" stays a finding in its own right.
- **A smaller expected effect for H1.** With the hint, winning already rewards narrowing
  the candidates, so the information bonus partly overlaps with it. The gap between I and
  B may shrink, so E8's power analysis matters more.
- **Less headroom.** SFT on greedy demonstrations may now come close to the greedy
  controller (about 5 moves), because copying "Still possible: G3" into "G3" is easy to
  imitate. If so, E3's headroom gate (at least 0.20) fails for SFT-greedy, and its rule
  picks SFT-random.
- **Old artifacts are invalid.** The SFT adapter, probe states, held-out demonstrations
  and E4 samples were all made without the hint, so their feedback turns differ.
- **Longer token limits.** Measured with the Qwen2.5 tokenizer:
  - one line adds about 42 tokens with 16 candidates listed and 7 with 1;
  - a typical 5-move game grows by about 60 tokens, roughly +5% per update;
  - the longest possible game (all 16 listed in every feedback turn) needs 1,344
    completion and 2,419 context tokens, against 546 and 1,621 before.
  The limits are now 1,360 and 2,440. E1 never checked memory at these sizes. Real games
  are much shorter, but a rare very long game could run out of memory on a T4. E1 now
  reads the new limits and plays its games with the hint, and it is being re-run to check
  this.
- **The loss is scaled down.** The `dr_grpo` loss divides by `max_completion_length`.
  Raising it from 560 to 1,360 multiplies every loss and gradient by about 0.41. AdamW
  mostly cancels a constant scale, but gradient clipping (max norm 1.0) now triggers less
  often. Every arm shares this, so arm comparisons are unaffected. It does mean the new
  E4 and E5 runs are not directly comparable, update by update, with the earlier ones.
- **The predictions were written for the old regime.** Several predictions and rules in
  E3–E5 assume the all-lost regime:
  - E3's `state_tracking_share_of_failures > 0.5` may now fail. Ruled-out guesses should
    become rare, which would be a sign the hint works.
  - E4's `same_outcome_advantage_mass_share_group > 0.5` and its scaling rule assume most
    groups are all lost. With more wins, the rule may choose `group` instead of `none`.
  - E5's `probe_eig_change_I_minus_B > 0` becomes a stricter test, because B now also
    rewards good questions.

  A failed prediction is a result, not an error. Say in each decision record that the run
  used the hint (its `config.json` records it).

## What changed

**Code** (off by default, so every other caller behaves exactly as before):

- **Environment:** `TableGameEnvironment(show_remaining=True)` adds the survivors to each
  observation (`Observation.remaining`, in table order).
- **Rollout:** `play_games(..., show_remaining=True)` prints them in every feedback turn.
- **Token-limit check:** `check_token_limits(..., show_remaining=True)` sizes the longest
  possible game with every candidate listed in every feedback turn.
- **The same flag passes through:**
  - `RunConfig.show_remaining`, which reaches GRPO training (`build_trainer`, the trainer
    and `train_worker`);
  - `play_eval_games`;
  - `controller_demonstrations`, so SFT data, held-out demonstrations and probe states
    carry the hint.
- **Run records:** `train_worker` records such runs as `chat-transcript-v2-remaining`.
  `docs/CONTRACTS.md` describes the new protocol.

**Config** (`configs/experiments/shared.json`):

- `environment.show_remaining: true`, the single switch.
- `model.max_completion_length` 560 → 1,360 and `model.max_context_tokens` 1,640 → 2,440.
- `shared_store.artifacts` emptied, and marked pending on E3. E4 and E5 stop with "Run E3
  first" until the new E3 artifacts are registered, so they can never silently train the
  old adapter with the hint. The old entries are listed below.

**Notebooks** (the smallest change that runs them end to end):

- **E3:** its demonstrations and its evaluation games pass the flag. SFT data, held-out
  demonstrations and probe states all come from those demonstrations.
- **E4:** `run_config` sets `show_remaining` on the `RunConfig`, which reaches training.
  Its sampled games pass the same flag.
- **E5:**
  - `run_config` sets `show_remaining` on the `RunConfig`, which reaches every arm.
  - The log-prob gap games and the evaluation games pass the flag.
  - The demonstrations it builds in smoke mode pass it too.
- **E6:** `run_config` sets `show_remaining` on the `RunConfig`, which reaches training.
  Its evaluation games and smoke-mode demonstrations pass the flag. In pilot mode its
  probe states and held-out demonstrations come from E3's artifacts, so they carry the
  hint already.
- **E1** (added 2026-12-13): its scripted controller games pass the flag. They supply the
  timed rollouts, the update microbatch and the fp16 check, so all three now have hint
  lengths. Before this, only E1's worst-case cache stage felt the new limits. Its first run
  (old limits, no hint) is in the iteration-1 folder above.
- **E7** (added 2026-12-13): its `RunConfig` sets `show_remaining`, and both drivers' games
  pass it. Its speed and memory are therefore measured at hint lengths.
- **E8** (added 2026-12-13): `run_config` sets `show_remaining` on the `RunConfig`, which
  reaches every seed's training (each copies the base run), and its evaluation games pass
  the flag.
- Smoke check for E7 and E8, against the previous smoke run of the same seeded games: the
  first wave is unchanged, and every later feedback turn is 34 tokens longer (the list of
  32 candidates), in E7's two drivers, E8's evaluation and E8's training.

**Checks done:**

- The full CPU test suite passes; the only failure, a notebook structure test (since
  removed), was already failing before this change.
- Smoke runs of E3, E4, E5 and E7 pass.
- In E3's smoke run, the saved held-out demonstrations contain the list in the
  environment's turns.

## How to run E3 → E4 → E5

1. **Commit and push** these changes to `rl-experiments`. The notebooks clone the code at
   `GIT_REF`.
2. **Run E3** on Colab, after restarting the session. If no start passes its gates, stop:
   E4 and E5 need an SFT adapter. E3's fallback, 32 candidates, would need far larger
   token limits with the hint. E3 names each artifact zip after its run, for example
   `sft_adapter-20261208T101500Z-1089a7c-pilot.zip`, so the old zips are not overwritten
   and can stay where they are.
3. **Register E3's three artifacts** in `shared_store.artifacts`. E3 prints each entry
   with its file name and sha256; add the Drive file IDs. Remove
   `"shared_store.artifacts"` from `pending`, update `sft.start` if E3 chose differently,
   then commit and push.
4. **Run E4**, after restarting the session. Record its decisions in `shared.json`.
   Register `e4_siblings` too: E7 reads it. Then commit and push.
5. **Run E5**, after restarting the session. Record its decisions and commit.

## Notebooks not updated

| Notebook | Status |
|---|---|
| E2 | Unaffected. Its controllers track the candidates themselves, and rewards come from the game transitions. |
| E7, E8 | Updated on 2026-12-13 (see the notebook list above). Until then they did not pass the flag, while their `config.json` would have shown it as on. |

README sections 2 and 7 still describe the hint-free protocol and the old 560 and 1,640
limits. Update them if the main runs adopt the hint.

## Restoring the old (hint-free) artifacts

These were the registered entries before this change. The old zips were written before
artifacts were named by run, so they still have their plain names in
`egrpo-shared/artifacts/`. Each entry now also needs a `file_name`, the zip's name inside
`artifacts/`. If you moved them into a subfolder, include it, for example
`list-off/sft_adapter.zip`.

| Artifact | File name | Drive file ID | sha256 |
|---|---|---|---|
| `sft_adapter` | `sft_adapter.zip` | `16WhhPt3RcyALU93g9WhVONAASXGaBw3M` | `be12a4eaa93ccf802d19e9d030359337a5b981042e4040ee59b555044baf5584` |
| `probe_states` | `probe_states.zip` | `1N8ixrHrvDPllmFvZauW35uCS8EzOFnju` | `7e904cce6d24fab17498e6449a8d21d5b609d4dad5f3d81f0fa6527be4ee4871` |
| `heldout_demos` | `heldout_demos.zip` | `1XWWVXUBDexYwI-4GoZj_erZMiYgPZH3R` | `59d778964ad1b944ca5fe54aceb31a708ee236b5cf085c98e56f2c2ad5ad7811` |
| `e4_siblings` | `e4_siblings.zip` | `12QuKwQtlJbtGqlVNX142Y-eRX0VZmPto` | `f3c59f3c2836d384b193c4aabb3eafaef51900a2b50a0bf8160d789df126ef68` |

To turn the hint off again:

1. Set `environment.show_remaining` to `false`.
2. Restore 560 and 1,640 as the token limits.
3. Restore these entries.

## Questions the re-runs should answer

- Does the model still answer with a valid action when the extra line is present?
- Does the model guess from the list? Watch the win rate, guess fit, and losses by
  `failure_cause`: `ruled_out_guess` should almost disappear.
- How many groups of 4 are still all lost?
- Does the SFT start keep enough headroom (E3's 0.20 gate)?
