# E8 decision record (20261207T134304Z-6fe3baf-pilot, mode pilot)

## Observed
Predictions:
                 name   observed op  threshold  passed
     probe_eig_change  -0.030744  >       0.00   False
         dev_M_change   1.000000  >      -0.25    True
chosen_logprob_change -14.327753  <       0.00    True

Gates:
                 name  observed op  threshold  passed
heldout_pref_accuracy  0.739130  >       0.60    True
     probe_eig_change -0.030744  >       0.00   False
    valid_action_rate  0.987500 >=       0.95    True
          gpu_minutes 35.864281 <=      60.00    True

Proposed values: {"dpo.secondary_baseline": false}

## Interpretation
DPO on question-preference pairs did not make the policy ask better questions. Held-out preference
accuracy is 0.739, but it was already 0.730 before training, so DPO added almost nothing beyond the
SFT warm start. Both chosen (-14.3) and rejected (-24.5) log-probs fell: the margin grew by pushing
rejected actions down, not chosen ones up. Probe EIG fell by 0.031 (gate failed). EIG conditional on
asking a question rose by 0.057, but probability mass on questions fell by 0.107, so the policy asks
less often and the overall EIG drops. Dev M rose by 1.0 move. For the main runs: DPO is not a useful
secondary baseline, and the entropy bonus has to come from GRPO itself.

## Alternative explanation
The pilot was small (120 training pairs per source, 115 held-out pairs, 128 eval games, one seed),
so a -0.03 EIG change may be noise. The overrides below (fewer states and pairs) reduce data further.
The E3 adapter it started from failed its reference check (0.028 > 0.01), which could distort the
reference log-probs DPO relies on. A different beta (0.1 here) might avoid the shift away from questions.

## Decision, and the config keys to change
dpo.secondary_baseline: false (E8 is not run as a baseline in the main runs).
Run overrides made on a Colab T4, not yet in the notebook: E8["states_per_source"] = 160 and
E8["pairs_per_source"] = 120 (epsilon-0.5 gave only 127 pairs; the training games supply at most 199
states); MICRO_PAIRS = 1 plus gradient checkpointing (out of memory at 2 pairs per chunk).

## Confidence and caveats
Low confidence in the size of the effect, moderate confidence in the decision: no gate suggests DPO
helps, and the main runs are short on time. Surprise: the drop in question mass. Follow-ups if time
allows: a second seed, a lower beta, and rerunning after the E3 reference check is fixed. 36 GPU-minutes
on a T4; valid action rate 98.75%.
