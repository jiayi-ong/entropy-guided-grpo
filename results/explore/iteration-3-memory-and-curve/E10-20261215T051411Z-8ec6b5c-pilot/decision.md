# E10 decision record (20261215T051411Z-8ec6b5c-pilot, mode pilot)

## Observed
Predictions:
                                      name  observed op  threshold  passed
                        luck_share_B_mixed  0.247886  >       0.50   False
              heldout_mixed_share_selected  0.475000 >=       0.35    True
distinct_share_ratio_expected_over_sampled  0.782313 >=       2.00   False

Gates:
                     name  observed op  threshold  passed
stored_returns_reproduced       1.0 ==          1    True
   remaining_counts_whole       1.0 ==          1    True
  known_values_reproduced       1.0 ==          1    True

Known values:
             value     known  tolerance  observed  reproduced
          rho8_all  0.130127     0.0001  0.130127        True
   noise_scale_all 53.500000     0.0500 53.478468        True
        rho8_mixed  0.503000     0.0010  0.502601        True
        cosine_I_B  0.999200     0.0005  0.999181        True
rho8_group_scaling  0.051000     0.0010  0.051480        True

Decides: no key in configs/explore/shared.json (a diagnostic screen).

The run read E4's registered sibling samples from the mounted Drive folder (zip sha256
matched `shared.json`) and E4 iteration 3's committed Gram matrix, at commit `8ec6b5c` with a
clean working tree. All gates pass, and all five known values are reproduced.

Other results of the run (200 dev games × 8 samples, hint start, T = 1).

*Source:* the tables the notebook printed, also saved in this folder as `screen.jsonl`,
`separation.jsonl` and `gradient_signal.json`. The exceptions are marked "(from
`games.jsonl`)": they were counted by hand from the run's per-game file after the run. The
notebook only draws them, in `figures/learnability.png`.
- **Which games carry the signal.** The win rate is 0.929.
  - 138 games are won all 8 times; a binomial at the same win rate gives 111 (from
    `games.jsonl`; binomial counts 200 × C(8, w) p^w (1 − p)^(8 − w), as in the figure).
  - 33 games are won 7 times (binomial: 68), and 29 games 6 times or fewer (binomial: 21)
    (from `games.jsonl`).
  - So all 114 losses sit in 62 games (from `games.jsonl`). Groups of 4 with a win and a
    loss: 0.20 (binomial: 0.26). Groups of 8: 0.31 (binomial: 0.45).
- **Held-out selection.** 40 games lost at least once among samples 0–3. Their samples 4–7
  hold a win and a loss in 47.5% of cases [31.6%, 63.9%], and for all games 20.5%. For the
  other 160 games the share is 13.8% (from `games.jsonl`).
- **The update's advantages** (groups of 4, no scaling, c = 0.01, λ = 0.2):
  - groups with a win and a loss are 20% of groups and hold 99.0% of arm B's squared
    advantage;
  - under the expected outcome that share falls to 75%. The rest moves into all-won groups,
    where a lucky win with 2 candidates left now scores below a win that resolved
    everything;
  - PODS (keep 4 of 8) trains on half the samples played, and 31% of its groups hold a win
    and a loss.
- **Separation of arms I and B** (distinct share 1 − cos²):
  - 0.0016 at the frozen setting, with the sampled outcome;
  - with filtering to groups with a win and a loss: 0.0004;
  - with PODS: 0.125;
  - at c = 0.01, as λ rises: 0.0093 (λ = 0.5), 0.031 (λ = 1), 0.090 (λ = 2);
  - the expected outcome gives lower values at every c and λ.
- **The signal in E4's gradients** (64 groups):
  - Groups with a win and a loss only: ρ₈ = 0.50 ± 0.41 (12 groups), B_noise = 7.9.
  - Modelled time per update (Eq. E10.6): 165 s for 8 such groups (2.0× today). The same
    agreement from unfiltered groups needs 54 per update: 557 s (6.8×).

**Found after the run** (2026-12-15). The notebook prints none of the numbers in this part.

*Source:* `post_run_check.py` in this folder computes them all; its docstring says how to run
it.
- It reads two files from E4's iteration-2 run, `E4-20261209T074737Z-163ad0f-pilot`.
  That run's last cell exported the whole run folder to the shared Drive folder as
  `egrpo-shared/E4/20261209T074737Z-163ad0f-pilot.zip`. The script read an extracted copy on
  the user's machine (`temp/`, not tracked). That zip is not registered in `shared.json`, so
  the script checks each file's sha256 instead:
  - `samples/siblings.jsonl`, sha256 `7a08c56b…`: the same bytes this run read from the
    registered `e4_siblings` zip (`inputs.json`);
  - `sample_turns.jsonl`, sha256 `99b7ef25…`: E4's per-move log, with each game's end reason
    and parsed actions, including the guessed name. It is not one of E10's inputs.
- The end reasons (first two bullets) and the guessed names (last bullet) come from the
  per-move log. The rest needs only the sibling file.
- Unless marked "as run", the numbers use the exact end reasons.
- The script first reproduces the run's own luck share (0.248) and ratio (0.78) under
  assumption 2.
- **Assumption 2 of Eq. E10.3 is broken for most of the games it covers.** Of the 40 losses at
  move 20, 30 were wrong guesses on the last move, and only 10 ran out of moves. E10 scored
  those 30 forced guesses as sure losses (ŝ = 0), when most were guesses between 2
  candidates (ŝ = 1/2).
- **With the exact end reasons:**
  - the luck share is 0.304 [0.256, 0.355] (as run: 0.248);
  - the distinct-share ratio is 0.85 (as run: 0.78).

  Both predictions still fail.
- **What the groups with a win and a loss hold:**
  - 189 of their 210 wins guessed with only the target left;
  - 103 of their 110 losses ended with 2 candidates still possible.
- **How the expected outcome changes arm B's advantages** (exact end reasons):
  - in groups with a win and a loss, its advantages have cosine 0.88 with the sampled ones,
    and 36% of their squared size;
  - over all groups the cosine is 0.74, and 34% of its squared advantage lies in all-won
    groups;
  - so the luck share (0.30) and the share kept (0.36) do not add up to 1. In these groups
    the luck part points the same way as the rest.
- **Eq. E10.2's chance of 1/|C| holds on average, but not sibling by sibling.**
  - Over all samples, guesses with 2 candidates left won 86 of 184 (0.47), and guesses with
    3 left won 4 of 10.
  - But in 24 of the 45 games with at least two such guesses, every sibling named the same
    animal. So which of the two candidates is named, and so whether the guess wins, is
    mostly set by the game, not drawn again for each sample.

## Interpretation
- **In groups with a win and a loss, the expected outcome mostly shrinks arm B's signal; it
  does not change its direction.**
  - Winners had almost always resolved every candidate, while losers guessed, or were forced
    to guess, with 2 left.
  - Under the expected outcome, guessing between 2 is worth half a win, and resolving first
    is worth a whole one. So a loser's gap to a winner halves but keeps its sign, which fits
    the cosine of 0.88.
  - So most of this signal rewards resolving before guessing, a real decision. Its size under
    the sampled outcome is about double, because a loss that had an even chance is charged
    in full.
  - The pre-registered luck share (0.30 with the exact end reasons) stays below 0.5.
- **What the expected outcome adds is signal in all-won groups.** There, a win with 2
  candidates left now scores below a win that resolved first; with the sampled outcome they
  score the same. This is a third of its squared advantage, and it is why the cosine over all
  groups (0.74) is lower than within groups with a win and a loss.
- **The expected outcome does not help separate arms I and B. It makes them slightly more
  alike.**
  - Under it the success term becomes 1/|C|, a function of the candidates left at the
    guess. Arm U's bonus is a linear function of log₂|C| (Eq. E10.3). Arm I's bonus, the
    expected information of the questions asked, tracks the same quantity.
  - So B̄ absorbs part of what the bonus added. This is an explanation that fits the
    numbers, not a measured cause.
- **Losses concentrate in some games, and repeat in them.**
  - A game that lost once in 4 plays gives a group with a win and a loss about 2.3 times as
    often as the average game. So choosing games on a few plays of the start policy could
    raise the share of informative groups from about 0.2 to about 0.5.
  - With filtering on top, Eq. E10.6 would put the time per update near 1.25× instead of
    2.0×. That is the model's arithmetic (Eq. E10.6 with q = 0.475, by hand), not a
    measurement. It leaves out the plays spent
    choosing the games, and it assumes the choice stays valid as the policy changes.
  - Part of this repetition may be the shared guess above: in a game where the policy names
    the wrong one of two candidates, every sibling that guesses early loses.
- **Filtering is the only lever here with ρ₈ near 0.5 at no more than 2× the time.**
  - It just meets the reading rule's row (0.503 at 2.0×), but its interval runs from 0.10
    to 0.91, from 12 groups.
  - Making updates larger instead costs 6.8× for the same agreement.
- **At the frozen λ, PODS is the only variant that moves the arms apart** (distinct share
  0.13).
  - PODS chooses the samples by each arm's own returns, so the arms train on partly
    different samples.
  - Advantages cannot show whether that difference points anywhere useful.

## Alternative explanation
- **The part the expected outcome keeps may still hold luck in the questions.** The target is
  fixed within a game, so a question's answer is too. A winner may have resolved every
  candidate because its questions happened to split well for this target, not because they
  were good questions on average. So "not the guess's luck" does not mean "all decision".
- **The guess's luck is mostly shared within a game** (the same animal named, above). So it
  adds noise across games more than within a group, and a luck share computed sample by
  sample may misjudge how much of it each group's centring already removes.
- **Assumption 1 is still untested:** that a lost guess with more than one candidate left
  named one of them. If some named a ruled-out candidate, those losses are mistakes, not
  luck, and the true luck share is lower still.
- **The held-out effect** comes from 40 selected dev games (interval 0.32 to 0.64). The
  difficulty may be tied to particular targets in the dev split and differ for training
  games.
- **PODS's distinct share** could be selection noise between nearly tied returns. In all-won
  games, the arms' returns differ only through the move cost and the bonus, so their
  max-variance subsets can differ for small reasons.

## Next step, and the notebook that owns it
- **E11 (ready at `8ec6b5c`, on a T4)** measures filtering, PODS and the expected outcome in
  real gradients at three temperatures. It records each guess and each end reason exactly.
  Read its results with these E10 findings:
  - expect at most a modest gain from the expected outcome;
  - PODS's same-batch gradient cosine with arm B is the separation check to watch;
  - E11's samples (48 training games × 8 at each temperature) allow the held-out
    selection test on training games afterwards, on a CPU. It is not in the notebook.
- **A pre-screen of training games** changes `data.*` (and the trainer's sampling): a team
  decision after E11.
- **Filtering or PODS in the trainer** is new trainer code, then E4's audit.
- **Separating the arms still needs a design change.** A larger λ is a reward change (E2's
  exploit checks first, then E4–E6). The reading rule's row "below 0.01 under every variant"
  is not met, but only because of PODS and the larger λ values.

## Confidence and caveats
- **The inputs are verified:** the registered zip by sha256 through the mounted Drive
  folder, and the committed Gram matrix. All five known values are reproduced, so the
  formulas match the earlier analyses.
- **One prediction passed, two failed.** Both failures stand with the exact end reasons.
  - The luck-share prediction expected winners and losers to differ mainly in the final
    guess. In fact winners had mostly resolved every candidate first.
  - The distinct-share prediction missed the 1/|C| link above.
- **The luck share measures change, not noise alone.** Within groups chosen for holding a win
  and a loss, the luck part is not independent of the rest. Read it next to the cosine and
  the share kept.
- **The filtering estimate rests on 12 gradient groups.**
- **Dev games stand in for training games.** E4's samples are of dev games.
- **Eq. E10.3:** assumption 2 is corrected after the run (above), and assumption 1 is
  untested. E11 measures both.
- **Times per update come from a model** (Eq. E10.6), not measurements.
- **The executed notebook** (`notebook.ipynb`) is not in the run zip. It was downloaded from
  Colab after the run, and differs from the committed notebook only in `GIT_REF`, pinned to
  `8ec6b5c`.

## Added in the records review (2026-12-15)

These notes were added after the run by the review of the exploratory-run records
(`docs/findings-2026-12-15-explore-records-review.md`). The text above is unchanged.

**Why this run.** This is a diagnostic screen. E4's gradient check read "both" (ρ₈ = 0.13): two
independent updates agree only about 13%, and arms I and B would make almost the same update. E10
uses data that was already saved to screen cheap ways to raise that signal, on a CPU in minutes,
before any GPU time.

**Notes from the review.** None beyond the record. Its inputs, its post-run check and the zips
it reads are named with their sha256 values.
