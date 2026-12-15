# Exploratory runs: the iteration log

This log records every pass through the exploratory notebooks (E1–E8, E10, E11): what opened each
pass, which runs it made, and which settings each run changed. Together with the
`provenance` map in `configs/explore/shared.json`, it shows where every main-run setting
came from. The rules are in
[`notebooks/explore/README.md`](../../notebooks/explore/README.md#when-a-notebook-finds-a-problem-the-decision-tree)
("When a notebook finds a problem").

**Where the runs are.** Each run that informed a decision has a folder
`iteration-<N>-<slug>/<run folder name>/`. It holds:
- its decision record, summary, predictions, config and environment;
- its figures, and the small raw files its record cites;
- the executed notebook (`notebook.ipynb`).

The large raw rows stay in the run's zip on the shared Drive. The run folder name gives the
notebook, the start time (UTC) and the commit that ran it.

**Status words.**
- *of record*: its decision was applied, and still holds unless a later run replaced it.
- *superseded*: a later run (named) replaced it.
- *crashed*: it stopped before writing a decision, but it informed one.
- *not kept*: listed so that the number of runs made is complete. It has no folder here
  (no decision was written), and its files are only on Drive.
- *diagnostic*: a run of E10 or E11. It decides no setting; its record names the next step
  and the notebook that owns it.

**How to trace a setting.**
1. Find it in `provenance` (in `shared.json`, or in any later run's `config.json`). It names
   the iteration and the run.
2. Read that run's `decision.md`.
3. Read this log for the earlier history.

Settings missing from `provenance` are initial design values (`notebooks/explore/README.md`,
sections 4 and 7) that no run has changed.

**Decisions kept outside `shared.json`.**
- **Rollout driver: the cached driver** (`CachedTransformersPolicy`), from E7 in iteration 1
  (`E7-20261207T225105Z-1dc9167-pilot`).

## Iteration 1: the initial design, before the candidate hint (2026-12-06 to 12-08)

**Opened by:** the first pass through the notebooks, with the initial design in
`shared.json` (commit `d998540`).

| Notebook | Run | Status | Settings set or confirmed (config commit) |
|---|---|---|---|
| E1 | `E1-20261207T014446Z-a26d06a-pilot` | not kept | Ran without clearing the memory cache between stages; cited by the record of `…031047Z` |
| E1 | `E1-20261207T021433Z-a26d06a-pilot` | not kept | A repeat with 5 repeats; agreed with `…031047Z` within 0.3% per update |
| E1 | [`E1-20261207T031047Z-93f24be-pilot`](iteration-1-pre-hint/E1-20261207T031047Z-93f24be-pilot/) | of record | `model.revision`, `model.fallback_revision`; `model.gradient_checkpointing` true; `grpo.micro_batch` 4; `grpo.groups_per_update` 8; `cost.seconds_per_update` 88; `grpo.updates_per_run` 150 (`71bd8d6`) |
| E2 | `E2-20261207T140109Z-6fe3baf-pilot` | not kept | Gates passed; superseded by the next run after a change of the default game count |
| E2 | [`E2-20261207T143225Z-a3aefb5-pilot`](iteration-1-pre-hint/E2-20261207T143225Z-a3aefb5-pilot/) | of record | `reward.move_cost` null → 0.01; λ = 0.2 and δ = 0.95 confirmed (`1885ccc`) |
| E3 | [`E3-20261207T043814Z-977af7b-pilot`](iteration-1-pre-hint/E3-20261207T043814Z-977af7b-pilot/) | superseded by iteration 2's E3 | `sft.start` null → "greedy"; the warm-start artifacts (`6fe3baf`) |
| E4 | `E4-20261207T150735Z-1885ccc-pilot` | not kept | Failed the sampling–training log-prob gate; the notebook's rules were revised (`1471ce9`) |
| E4 | [`E4-20261207T162909Z-1471ce9-pilot`](iteration-1-pre-hint/E4-20261207T162909Z-1471ce9-pilot/) | superseded by iteration 2's E4 | `grpo.scale_rewards` "group" → "none"; `grpo.loss_type` "grpo" → "dr_grpo"; G = 4, β = 0.04 and learning rate 2e-5 confirmed; `e4_siblings` (`67b54cc`) |
| E5 | `E5-20261207T201810Z-9811dad-pilot` | not kept | No decision written; the exploit gate failed |
| E5 | [`E5-20261207T223753Z-9811dad-pilot`](iteration-1-pre-hint/E5-20261207T223753Z-9811dad-pilot/) | of record | `eval.dev_games` 64 → 200; reward settings and greedy decoding kept (`1dc9167`) |
| E7 | [`E7-20261207T225105Z-1dc9167-pilot`](iteration-1-pre-hint/E7-20261207T225105Z-1dc9167-pilot/) | of record | Keep the cached rollout driver (code, not a `shared.json` key) |
| E6 | [`E6-20261207T232307Z-1dc9167-pilot`](iteration-1-pre-hint/E6-20261207T232307Z-1dc9167-pilot/) | superseded by iteration 2's E6 | `grpo.updates_per_run` stays 150: the forecast gate failed because there was no learning curve (no config change) |
| E5 | [`E5-20261208T222936Z-1dc9167-pilot`](iteration-1-pre-hint/E5-20261208T222936Z-1dc9167-pilot/) | superseded before it was applied | Proposed `grpo.learning_rate` 2e-5 → 1e-4 provisionally, and an E6 re-run at 1e-4 (not applied; see below) |
| E8 (the DPO notebook, since retired) | `E8-20261207T134304Z-6fe3baf-pilot` | not kept | Notebook retired on 2026-12-13 |

**What it found.**
- The model asked questions but ignored the answers when it guessed. It won about as often
  as a random guess (1 in 16), and every dev game took exactly 5 moves, so the dev metric
  M could not show a change in efficiency.
- At learning rate 2e-5, E6's probe EIG closed 1.6% of the gap to its ceiling in 146
  updates, with no trend.
- E5's re-run at learning rate 1e-4 changed arm I's questions within 13 updates. It
  proposed 1e-4 provisionally, until a 150-update run showed that KL, entropy and the
  invalid + repeat rate stay bounded.

**What opened iteration 2:** the degenerate play. The environment now lists the candidates
still possible (`docs/decision-2026-12-08-candidate-hint.md`).

**Not carried over:** the provisional learning rate of 1e-4, and the E6 re-run at 1e-4.
The hint replaced the warm start before either was tested, and iteration 2 ran at 2e-5.

**Notes for reading the iteration-1 runs.**
- **Numbering.** In these notebooks "E9" means the seed-variance notebook (now E8), and "E8"
  means the retired DPO notebook.
- **Two commits were renamed.** On 2026-12-07 the commit messages were rewritten, which
  renamed two of the commits named in run folders. The code in each pair is identical:
  - `93f24be` is now `733c52d`;
  - `977af7b` is now `71bd8d6`.
- **Local edits.** Some edits made before a run (for example a longer `arm_minutes`) are
  recorded in that run's decision record.

## Iteration 2: the candidate hint (2026-12-08 to 12-13)

**Opened by:** `docs/decision-2026-12-08-candidate-hint.md`. Commit `1089a7c` set
`environment.show_remaining` true and the token limits to 1,360 completion and 2,440 context
tokens. It also emptied the artifact registry, so nothing could train the hint-free warm
start.

**Planned re-runs:**
- E3, E4 and E5 (`1089a7c`);
- E6 (`112f7b5`);
- E1, because the token limits changed. Its controller games carry the hint from
  `e9423d5` on.

**Carried over from iteration 1:**
- **E2.** The rewards are computed from the game's answers, which the hint does not change.
- **E7.** The driver's exactness does not depend on the prompt. But its speed and memory
  were measured at the old lengths. E7 passes the hint flag since 2026-12-13: re-run it
  before relying on its memory gate.

| Notebook | Run | Status | Settings set or confirmed (config commit) |
|---|---|---|---|
| E1 | `E1-20261209T051041Z-3440aa4-pilot` | not kept | Measured at the new token limits, but its controller games did not carry the hint; no decision written. Superseded by `…220954Z` |
| E3 | [`E3-20261209T060547Z-3440aa4-pilot`](iteration-2-candidate-hint/E3-20261209T060547Z-3440aa4-pilot/) | of record | `sft.start` "greedy" confirmed (headroom 0.42); new `sft_adapter`, `probe_states`, `heldout_demos` (`163ad0f`) |
| E4 | [`E4-20261209T074737Z-163ad0f-pilot`](iteration-2-candidate-hint/E4-20261209T074737Z-163ad0f-pilot/) | of record | G = 4, `scale_rewards` "none", `loss_type` "dr_grpo", β = 0.04 and learning rate 2e-5 confirmed (the KL rule kept 2e-5); new `e4_siblings` (`8238910`) |
| E5 | [`E5-20261209T110333Z-6bc671a-pilot`](iteration-2-candidate-hint/E5-20261209T110333Z-6bc671a-pilot/) | of record | All gates passed. `reward.move_cost` 0.01, λ 0.2, δ 0.95, `eval.dev_games` 200 and greedy decoding frozen (no value changed) |
| E6 | [`E6-20261213T170153Z-6bc671a-pilot`](iteration-2-candidate-hint/E6-20261213T170153Z-6bc671a-pilot/) | crashed | Out of GPU memory at update 140 of 142, before point 5 (`docs/findings-2026-12-13-e6-oom.md`). Its decision record was written after the crash, from the saved files: the forecast gate fails on exponent stability alone, so `grpo.updates_per_run` stays 150 and stays pending on E6 |
| E1 | [`E1-20261213T220954Z-c951065-pilot`](iteration-2-candidate-hint/E1-20261213T220954Z-c951065-pilot/) | of record | Gates failed: the worst-case GRPO update does not fit at micro-batch 4. Model, revisions, checkpointing, `groups_per_update` and `seconds_per_update` (88) confirmed; `grpo.micro_batch` and `cost.seconds_per_update` back in `pending` |

**What it found.**
- The hint fixed the degenerate play. The warm start now wins about 93% of sampled games,
  and its weakness is wasted questions (E4).
- **Memory.** One game of 20 invalid actions made a 1,313-token completion, and E6 ran out
  of memory. E1 reproduced the failure: at micro-batch 4 the update does not fit at widths
  of 1,313 or 1,360 tokens, and the 0.5B fallback does not solve it.
- **Flat learning curve,** again. E6's crashed run closed 1.5% of the probe-EIG gap by
  update 71, at learning rate 2e-5, as in iteration 1. Its forecast gate fails even
  without point 5: dropping one point changes the exponent by 73%, against a limit of 50%.
  So `grpo.updates_per_run` stays 150.

**What opened iteration 3:** both of these findings.

## Iteration 3: memory at the cap, and the flat learning curve (open, from 2026-12-13)

**Opened by:** E1 `…220954Z` (the worst-case update does not fit) and E6 `…170153Z`
(the curve is flat at learning rate 2e-5, the second time across iterations).

**Folder:** `iteration-3-memory-and-curve/`.

**Settings re-opened** (`pending` in `shared.json`):
- `grpo.micro_batch` and `cost.seconds_per_update` → E1 (closed by E1 `…235542Z`);
- `grpo.updates_per_run` → E6 (still open).

**Choices still open, and their re-runs** (from the decision tree):
- **The memory remedy: done.** Micro-batch 2, measured by E1 `…235542Z`: the update at the
  cap fits at 0.735 of the T4 (forecast 0.80).
  - Micro-batch 2 (chosen 2026-12-13): re-run E1 at `update_games` = 2.
    - E4, E5 and E8 need no re-run for it. Under `dr_grpo` the update does not depend on
      the micro-batch: `test_dr_grpo_update_does_not_depend_on_the_microbatch` gives the
      same gradient at 4 × 2 and 2 × 4 rows (within 7e-7), while `bnpo` differs by 21%.
    - E3 needs no re-run either, for another reason: its SFT adapter is a registered
      artifact that nothing re-trains. Its code does couple to the setting (sequences per
      SFT step = `grpo.micro_batch` × `accumulation`), so a re-run needs `accumulation` 8.
    - E4's row-by-row audit (cell 33) took `micro_batch // G` groups, 0 at micro-batch 2.
      Fixed 2026-12-13: it now takes at least one group. Smoke mode pins micro-batch 4 in
      E4–E8, so the smoke tests do not catch this kind of coupling.
    - The trainer's guard (`validate_options`) required micro-batches of whole groups, which
      TRL never needed: it shuffles each update's rows before splitting them. It now
      requires whole groups per generation batch only.
    - E6 re-runs once, after the flat-curve diagnosis, not straight after E1: at 2e-5 it
      would most likely repeat the flat curve.
    - E1's rule for gradient checkpointing changed before the run, from "only if needed" to
      "stays on". At 2 rows its stand-in update could fit without checkpointing (about
      11.2 GB), but §5b measures the worst-case update only with it, and without it the
      update at the cap would not fit (about 14.9 GB, against 13.3 GB). The run showed the
      stand-in does not fit without checkpointing either (out of memory; Eq. E1.2
      underestimates that case), so the old rule would have chosen the same.
  - Log-probabilities at action positions only: E1, then E4 (to audit the changed loss
    code), then E6.
- **The flat curve: diagnose before choosing a setting.**
  - Evidence: [`docs/findings-2026-12-13-flat-curve.md`](../../docs/findings-2026-12-13-flat-curve.md).
    E4 and E5 did not learn either. E4's record read an early setback and its recovery as
    learning.
  - Candidates are the learning rate (iteration 1's 1e-4 evidence was pre-hint), the weak
    signal in all-won groups, β, and the warm start.
  - Diagnosis: E4's new gradient check (§5, "Gradient signal at the start") measures how far
    independent updates agree at the start. Its reading rule (confirmed 2026-12-13, before
    the run) picks the learning-rate path at ρ₈ ≥ 0.5 and the signal path at ρ₈ ≤ 0.1.
  - E4 re-runs with it at the short length (64 sibling games, 16 updates, 64 gradient
    groups; about 1 h). The run also audits the update on a GPU at micro-batch 2. Its
    header now describes the hint start, and its `seconds_per_update` is 90.
  - The first attempt (`…020006Z`, in the table below) stopped at the end of the gradient
    check. Its assert that learning rate 0 leaves the weights unchanged compared a hash
    that also covers the model config, and `train()` edits the config the first time it
    runs (transformers aligns Qwen's bos and pad token ids with the tokenizer's). The
    weights did not change. The check now compares the weights themselves.
  - **Result** (`…025334Z`, [decision record](iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/decision.md)): ρ₈ = 0.13 (95% interval −0.06
    to 0.32), so the rule reads "both". The learning-rate path alone is ruled out. The
    signal comes from the 19% of groups that hold a loss: they carry 99.4% of the squared
    gradient. B_noise is about 54 groups per update, against 8.
  - **Found after the run:** at this start, arm I's advantages have a cosine of 0.9992
    with arm B's on the same games (the bonus is 0.26% of arm I's squared advantage). So
    the two arms would make almost the same update.
  - **CPU check of the design options**
    ([`docs/findings-2026-12-13-arm-separation.md`](../../docs/findings-2026-12-13-arm-separation.md)):
    at this start winning means having resolved all uncertainty, so the bonus mostly repeats
    success and speed. At best it could steer about a tenth of a fixed update. G = 8 changes
    nothing. λ helps slowly: at λ = 2, 91% of arm I's advantage is still arm B's. Group
    scaling gives the bonus a share, but cuts ρ₈ to 0.05 and leans arm I *less* toward
    informative questions than arm B.
  - **Revisiting the expected-information direction** (same report, section 7). Iteration 1
    set it aside after E2 found that the summed version could be farmed by asking more. A
    bonus for the *average* expected information per question, capped like arm I's, has ten
    times arm I's share at the same cap (1.7%), and 26% at a weight of 1, while every win
    still beats every loss. It changes `reward.*` and needs E2's exploit checks before any
    GPU run. A start where information and outcome come apart is the other option.
  - **Next step: open, a team decision.** The options are a new learning-rate rule in E4,
    more losses per game (a higher sampling temperature or a harder start), or a review of
    the design (λ, the scaling or the start) before more GPU time.
  - If the learning rate changes: E4 first, with a new pre-registered rule (its current
    rule only halves it) and its KL check; then E5, E6 and E8.
  - **Planned diagnostic runs, before that decision** (added 2026-12-14). Two new
    notebooks screen cheap ways to raise the signal. Neither decides a setting.
    - E10 (CPU, minutes) reads E4's saved data: iteration 2's sibling samples and this
      iteration's gradient check. It screens:
      - which games carry the signal;
      - how much of it is the guess's luck;
      - training only on groups with a win and a loss;
      - PODS (keep 4 of 8 games);
      - scoring the guess by its expected outcome;
      - the move cost c and the bonus weight λ.
    - **E10 result** (`…051411Z`, [decision record](iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/decision.md)):
      all gates pass, and the five known values are reproduced. One of three predictions
      passed.
      - Losses concentrate in some games. Games that lost once in their first 4 plays hold a
        win and a loss in their next 4 plays 47.5% of the time, against 20.5% overall.
      - Training only on groups with a win and a loss gives ρ₈ = 0.50 (0.10 to 0.91, from
        12 groups), at about 2× today's time per update (modelled).
      - The guess's luck is not most of the signal: winners had mostly resolved every
        candidate first. Scoring the guess by its expected outcome keeps the direction of
        the signal in those groups (cosine 0.88), and it does not separate arms I and B.
      - At the frozen λ, only PODS moves the arms apart (distinct share 0.13, against 0.002).
      - **Found after the run:** 30 of the 40 losses at move 20 were wrong last guesses, not
        games that ran out of moves, against an assumption of E10. With the exact end
        reasons, both failed predictions still fail. The notebook does not print this. The
        record folder's `post_run_check.py` computes it from E4 iteration 2's per-move log
        (`sample_turns.jsonl` in `egrpo-shared/E4/20261209T074737Z-163ad0f-pilot.zip`,
        checked by sha256).
    - E11 (T4, about 80 min) plays new training games at temperatures 1.0, 1.3 and 1.6. It
      measures the same levers in real gradients at learning rate 0.
    - **E11 result** (`…051847Z`, [decision record](iteration-3-memory-and-curve/E11-20261215T051847Z-8ec6b5c-pilot/decision.md)):
      both gates pass (per-game gradients reproduce the trainer's on the T4), and three of
      five predictions passed. No lever passes the screen: none reaches ρ₈ = 0.5.
      - At T = 1 the update has almost no common direction: ρ₈ = 0.005 on 48 new training
        games, and 0.02 (−0.05 to 0.09) pooled with E4's 64. Filtering at T = 1 stays
        uncertain: 0.055 here, 0.31 (0.00 to 0.61) pooled with E4's.
      - T = 1.3 is the only change that measurably raises the signal while play stays intact.
        Win rate 0.865, and the share of groups with a win and a loss doubles to 0.38. With
        filtering, ρ₈ = 0.23 (0.06 to 0.40), at about 1.4× today's time per update (modelled).
      - T = 1.6 breaks play: 77% of moves are malformed or repeated, and the win rate is 0.23.
      - The expected-outcome return gives no measurable gain at T = 1 or 1.3.
      - Nothing but PODS moves arms I and B apart (distinct share below 0.01 elsewhere).
      - E10's assumptions on training games at T = 1: assumption 1 holds, and assumption 2 is
        broken (80% of last-move losses were wrong guesses). Eq. E10.3 is exact.
    - **Planned: per-move credit** (added 2026-12-15). Today one advantage covers every move
      of a game. The literature's most consistent advice for multi-turn agents is to give
      each move its own credit (`docs/findings-2026-12-14-literature-review-no-learning.md`,
      Step 2). Second runs of both notebooks screen two ways of doing so
      (`notebooks/explore/README.md`, section 4, "Per-move credit"): M1, a move-number
      baseline, and M2, anchor states (GiGPO). Neither decides a setting.
      - E10's second run (CPU, minutes) reads E11's first-run per-move log. It counts how
        often states recur within a group (M2 needs repeats), and compares the credits at
        the advantage level. Its record sets which methods E11 runs, and E11's new
        predictions.
      - E11's second run (T4, about 3 hours) plays new samples at T = 1.0 and 1.3 and
        measures the methods in real gradients against **the bar**. A method passes if, on
        all groups, it raises ρ₈ over per-game credit for both arms I and B (a paired 95%
        interval above 0), and the distinct share between I and B reaches 0.01.
      - If a method passes, every arm trains with it, and one arm is added: I-game, arm I's
        return with today's per-game credit. H1 and H2 are unchanged.
    - **E10 second-run result** (`…201144Z`, [decision record](iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/decision.md)):
      all gates pass, including the two new ones on all 768 samples, and the eight known values
      are reproduced. One of three predictions passed.
      - States recur often. 82% of moves after the first share their state with another move of
        their group, and 98% with 2 candidates left. So E11 keeps M2.
      - Neither method separates arms I and B at the advantage level. The distinct share at
        T = 1.0 is 0.0017 per-game, 0.0060 under M1 and 0.0015 under M2, against the bar's 0.01.
        An explanation that fits: every move's reward-to-go still carries the game's outcome,
        and arm I's bonus is at most λ = 0.2 per game.
      - So no method is expected to pass E11's bar. E11's second run then answers the signal
        half: does per-move credit raise ρ₈? Its new predictions are in the record.
- **E7 and E8 pass the candidate-hint flag** since 2026-12-13, so they can run in this
  iteration.

**Carried over:** E2 and E7 (iteration 1), and E3 and E5 (iteration 2), unless a choice
above re-opens them. E4 re-ran in this iteration (below).

| Notebook | Run | Status | Settings set or confirmed (config commit) |
|---|---|---|---|
| E1 | [`E1-20261213T235542Z-2f433a1-pilot`](iteration-3-memory-and-curve/E1-20261213T235542Z-2f433a1-pilot/) | of record | All gates pass at micro-batch 2: 11.49 GB reserved at the cap (0.735). `grpo.micro_batch` 4 → 2; `cost.seconds_per_update` 88 confirmed; model, revisions, checkpointing and `groups_per_update` confirmed. One computed prediction failed: the update without checkpointing runs out of memory (`1b2cd97`) |
| E4 | `E4-20261214T020006Z-f9b0c70-pilot` | not kept | Stopped at the gradient check's weight assert, a false alarm (above). Its group gradients were not saved. It did measure the check's cost: 688 s for 64 groups |
| E4 | [`E4-20261214T025334Z-82bfe64-pilot`](iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/) | of record | All gates and invariant checks pass at micro-batch 2. Gradient check: ρ₈ 0.13 (−0.06 to 0.32), so the reading rule says "both". No value changes: `grpo.beta` and `grpo.learning_rate` confirmed (late KL 0.0030); `group_size`, `scale_rewards`, `loss_type` and `e4_siblings` stay with iteration 2's run, because this run's sibling samples are identical to it (`c7d9709`) |
| E10 | [`E10-20261215T051411Z-8ec6b5c-pilot`](iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/) | diagnostic | No setting. All gates pass; 1 of 3 predictions passed (held-out selection, 0.475). Training only on groups with a win and a loss reaches ρ₈ 0.50 at about 2× the time per update (modelled), so it goes to E11 (`8ec6b5c`) |
| E10 | [`E10-20261215T201144Z-906ab6b-pilot`](iteration-3-memory-and-curve/E10-20261215T201144Z-906ab6b-pilot/) | diagnostic | No setting. Second run, per-move credit on E11's first-run logs. All gates pass; 1 of 3 predictions passed. 82% of moves after the first share their state, so E11 keeps M2. Neither M1 nor M2 separates arms I and B at the advantage level (distinct share 0.006 and 0.0015, against 0.01). Sets E11's second-run predictions (`906ab6b`) |
| E11 | [`E11-20261215T051847Z-8ec6b5c-pilot`](iteration-3-memory-and-curve/E11-20261215T051847Z-8ec6b5c-pilot/) | diagnostic | No setting. Both gates pass; 3 of 5 predictions passed. No lever passes the screen: at T = 1, ρ₈ 0.005 (0.02 pooled with E4). The best measured option is T = 1.3 with filtering, ρ₈ 0.23 at about 1.4× (modelled). The next step goes to the team decision (`8ec6b5c`) |
