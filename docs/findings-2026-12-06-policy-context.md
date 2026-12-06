# Findings: why the policy's actions were invalid, and what the prompt must give it

**Date:** 2026-12-06. **Code base:** branch `dev` at commit `9b27755`; work on branch
`context-management`. **Raw results:** `results/context-probes-dev-c16-12-06-26/`.

## Summary

- The saved baseline runs looked as if the model could not handle a long context: most of its
  moves were invalid. That was not the cause. Shortening the prompt did not help, and the
  model stayed valid with prompts almost twice as long once the format was fixed.
- The cause was the prompt format. The prompt was plain text without Qwen's **chat
  template**, so the instruct model treated it as a document to continue: it wrote table
  rows, both sides of the dialogue, and counted up through the transcript. Under
  temperature-1 **sampling** (what GRPO does), only 7–11% of its first actions were valid.
  **Greedy** decoding hid this.
- With the chat template, our own **system message** and a closing instruction, 99–100% of
  actions are valid and the model ends its turn after every action.
- With the old format, every rollout in every sampled GRPO group received the same reward,
  so training would have learned nothing. With the new format, 3 of 10 groups of 4 have a
  learning signal.
- The untrained model ignores the answers to its questions and guesses near the first rows
  of the table. Restating the question in the feedback does not change this. Using answers
  has to be learned, which makes the learning signal at the start of training sparse.
- Decisions taken (section 5): adopt the chat format for all arms, our own system message,
  no strategy hint, keep the feedback wording, and keep the **KV cache** across moves with
  an explicit decoding loop.

## 1. Background

The project trains a small instruct model, `Qwen/Qwen2.5-1.5B-Instruct` with LoRA, by GRPO
to play an animal deduction game on UCI Zoo: 16 candidate animals, up to 20 moves. The
model acts with IDs only. `Q3` asks question 3 from a numbered list ("is milk true?") and
gets "yes" or "no"; `G7` is the one guess, which ends the game. `QuestionIDParser` reads the
action; anything that is not exactly a listed `Q` or `G` number is an invalid move, which
costs a move and gets the feedback "invalid".

How the policy's context was built (`src/rl_pipeline/rollout.py`, `public_prompt` and
`play_games`): one plain-text prompt with the rules, the question list and the candidate
table, about 930 tokens:

```
Animal deduction game dev-c16-00000. You have 20 moves.
Questions: Q0=is hair true?; Q1=is feathers true?; ... Q20=...
Each question may be asked only once; a repeated question uses a move and gets no answer.
You get one guess, using exactly G plus the listed number. A correct guess wins and a wrong guess loses; either ends the game.
Output exactly one action, with no explanation. Feedback will follow between actions.
Public candidate table:
G0 <name> hair=True feathers=False eggs=False milk=True ...
...
Next action:
```

After each move the environment's feedback is appended, and the model writes the next
action after it:

```
<action>
Environment: yes. Moves remaining: 19.
Next action:
```

Each move, `TransformersPolicy.generate_batch` (`src/rl_pipeline/models.py`) passes the whole
history to Hugging Face's `model.generate`, which reads it all again, writes up to 3 action
tokens and throws away its internal state (the KV cache).

## 2. Motivation

The original brief was efficiency: keep the KV cache across moves, read the shared prompt
once per GRPO group, right-size the token limits, and measure waste, without changing
results except where decided. It also required that "insufficient context or poor prompting
must not contribute to poor model training and performance".

The saved baselines (`results/baseline-dev-c16-n50-jyo-12-05-26/`, from
`notebooks/03_baseline_rollouts.ipynb`) showed that most of the model's moves were invalid.
The question became: is a context of about 1,000 tokens too much for a 1.5B model, or is
something more basic wrong? Any efficiency work would be wasted if the policy could not
produce valid actions in the first place.

## 3. How the probes were run

All probes are throwaway scripts that use the repository's own environment, parser and
question catalog; nothing in `src/` was changed.

- Model `Qwen/Qwen2.5-1.5B-Instruct`, pinned revision
  `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, fp32, CPU, one game at a time.
- The first dev games with 16 candidates, in both variants: **named** (real animal names)
  and **anonymous** (names hidden, so the model must use the table).
- **P(valid)**: the exact probability that one temperature-1 sample is a valid action,
  computed by walking every possible ID token by token, and checked against a full forward
  pass (for example 0.012512 vs 0.012509).
- Sampling settings are always set explicitly. The model's repository ships a
  `generation_config.json` with `repetition_penalty=1.1`; an early probe that did not
  override it gave wrong results and was discarded (kept as
  `probe_INVALID_repetition_penalty.jsonl`).

Prompt formats compared (one factor changed at a time):

| Name | Format |
|---|---|
| R0 | The current plain-text prompt |
| R1 | R0 with section headers (`## Rules`, `## Questions`, `## Candidates`), one question per line (`Q3: is milk true?`), rows as `G3: name=<name> ...` |
| R2 | R1 plus a closing instruction: "Reply with one action ID only: Q followed by a question number, or G followed by a candidate number." |
| C0 | R0's text inside Qwen's chat template, with Qwen's default system message |
| C1 | R0's text in the chat template with our own system message (below) |
| C2 | R2's text in the chat template with our own system message |
| C3 | R2's text in the chat template with Qwen's default system message |

Our system message: "You are playing an animal deduction game. Reply to every message with
exactly one action ID and nothing else: Q followed by a question number asks that question;
G followed by a candidate number is your one guess."

## 4. Probes and findings

### 4.1 The parser is not where the time goes

In the saved baseline runs the Q-ID parser took 0.05 s (named) and 0.08 s (anonymous) in
total, against 1,866 s and 6,514 s of generation. The model was fed 131,414 and 525,604
tokens to produce games with 48,222 and 53,921 distinct tokens, because the whole history
is read again every move. Padding was negligible (0.21% and 0.02%).

### 4.2 "Most moves invalid" mostly counts loops

In the anonymous baseline run, 323 of 461 invalid actions were "the previous G number plus
one" (`G16`, `G17`, ... `G35`) and 52 were exact repeats: one early mistake became about 20
invalid moves. Across 200 baseline games the model asked one question, and it was malformed.

### 4.3 Context length is not the cause

Greedy first move, current format, with the candidate table cut to 8 rows (about 590
tokens), full (16 rows, about 930 tokens) or doubled (32 rows, about 1,620 tokens), 10
games each (`first_move_probe.py`, `probe.jsonl`):

| Rows | Valid, named | Valid, anonymous |
|---|---|---|
| 8 | 8 of 10 | 2 of 10 |
| 16 | 10 of 10 | 4 of 10 |
| 32 | 6 of 10 | — |

A shorter prompt did not help. Section 4.4 shows the fixed format staying valid at about
1,780 tokens.

### 4.4 The prompt format is the cause

First move, 10 games per variant (`format_probe.py`, `format_probe.jsonl`). The question
share is the part of the valid probability that goes to questions rather than guesses.

| Prompt | Tokens | P(valid) named / anonymous | Question share | Ended its turn (greedy) |
|---|---|---|---|---|
| R0 current | 921–942 | **0.07 / 0.11** | 0.00 / 0.01 | 0 of 20 |
| R1 headers | ~980 | 0.11 / 0.13 | 0.01 | 1 of 20 |
| R2 headers + closing instruction | ~1,000 | 0.69 / 0.76 | 0.65 / 0.72 | 0 of 20 |
| C0 chat, default system | ~960 | 0.65 / 0.51 | 0.15 / 0.11 | 20 of 20 |
| C1 chat, our system | ~985 | 0.98 / 0.94 | 0.06 / 0.08 | 20 of 20 |
| C3 chat, default system, R2 text | ~1,035 | 0.99 / 0.99 | 0.55 / 0.50 | 20 of 20 |
| **C2 chat, our system, R2 text** | ~1,060 | **1.00 / 1.00** | 0.47 / 0.49 | 20 of 20 |
| C2 with 32 candidates | ~1,780 | 0.99 / 0.99 | 0.31 / 0.20 | 20 of 20 |

What the model wrote under R0 shows why: the next table row (`G16` after a 16-row table),
both sides of the dialogue (`G13\nYou are correct.`, `G13\nNext action:\nG`), and never its
end-of-turn token `<|im_end|>` (0 of 50). Headers alone changed nothing. A closing
instruction helped, but the model still did not stop after its action. The chat template
made it answer and stop.

Greedy decoding hid the problem: all 10 greedy named first moves under R0 were valid, but
only 7% of sampled ones are, and GRPO samples.

### 4.5 Full greedy games, and a check of the cached decoding loop

Full games, 10 per variant, greedy (`multiturn_probe.py`, `multiturn.jsonl`). The probe keeps
the KV cache across moves, which the pipeline does not. All 20 R0 games came out identical,
move for move, to the saved baseline games, including three anonymous games stuck in
invalid loops. This is early evidence that the planned cached decoding loop gives the same
results as the current code.

Under C1, greedy play guesses `G1` or `G0` on the first move of every game (1 win in 10 per
variant, which is chance), so greedy games show nothing about later moves.

### 4.6 Sampled GRPO-style groups

Full games sampled at temperature 1, 5 games per variant, 4 rollouts per game sharing the
prompt (a GRPO group of 4), seed 0, `TaskReward(move_cost=0.02)`
(`sampled_groups_probe.py`, `sampled_groups.jsonl`):

| | R0 named | R0 anonymous | C2 named | C2 anonymous |
|---|---|---|---|---|
| Valid actions | **1%** (of 368) | **4%** (of 297) | **100%** (of 31) | **100%** (of 31) |
| Rollouts looping (3+ invalid in a row) | 19 of 20 | 16 of 20 | 0 of 20 | 0 of 20 |
| Rollouts with an answered question | 0 of 20 | 2 of 20 | 11 of 20 | 11 of 20 |
| Mean moves | 18.4 | 14.8 | 1.6 | 1.6 |
| Wins | 0 of 20 | 0 of 20 | 2 of 20 | 1 of 20 |
| Groups whose rewards are not all equal | **0 of 5** | **0 of 5** | **2 of 5** | **1 of 5** |

In GRPO a rollout's **advantage** is its reward minus its group's mean. Under R0 every
reward in every group was −0.4, so every advantage was zero and there was nothing to learn.
Under C2 the format problem is gone; what remains is strategy: the model asked at most one
question (usually `Q0`, the first listed) and then guessed, winning at chance.

### 4.7 The model ignores the answers, whatever the feedback wording

The feedback `Environment: yes.` does not say which question it answers; the model must
link it to its own `Q3` and look up Q3 about 1,000 tokens earlier. Would restating the
question, `Environment: Q3 (is milk true?) yes.`, help? Ordinary games cannot tell, because
the model asks at most one question, so the probe forces the history
(`feedback_wording_probe.py`, `feedback_wording.jsonl`): for 10 games per variant, in format
C2, it asks 1, 3 or 5 informative questions (the ones a good player would ask), shows each
history with both wordings and with the true answers or every answer flipped, and computes
the exact probability of each next action.

*Consistency* is the share of the guess probability on candidates that fit the true answers;
chance is that number of candidates divided by 16. Both variants pooled:

| Questions | Wording | Valid | Consistency, true answers | Consistency, flipped answers | Chance |
|---|---|---|---|---|---|
| 1 | current | 0.99 | 0.484 | 0.481 | 0.487 |
| 1 | restated | 0.99 | 0.482 | 0.478 | 0.487 |
| 3 | current | 0.99 | 0.109 | 0.109 | 0.125 |
| 3 | restated | 0.99 | 0.110 | 0.112 | 0.125 |
| 5 | current | 0.99 | 0.057 | 0.057 | 0.062 |
| 5 | restated | 0.99 | 0.062 | 0.056 | 0.062 |

- The model's guesses are at chance and do not change when every answer is flipped: it
  does not use the answers at all, under either wording.
- Restating the question changes the answer effect by at most +0.006 of guess probability.
- Guesses lean to the first rows of the table: 43% of the guess probability is on G0–G4,
  against 31% if spread evenly.
- The chat format stays valid over multi-turn history (99% clean valid IDs), and restating
  does not make the model repeat questions (1–3% either way).

## 5. How the findings informed the decisions

Decided by the requester on 2026-12-06:

| Decision | Choice | Evidence |
|---|---|---|
| D1 Prompt format | **Adopt the chat format** for every arm, baseline and evaluation. Saved baselines stay as records of the old format; new baselines will be run. | 4.3, 4.4, 4.6: the format, not the length, caused the invalid moves, and it removed the learning signal. |
| D2 System message | **Our own** (section 3), not Qwen's default | Both give ≥99% valid actions (C2, C3); ours is visible in our code instead of inherited from the tokenizer. |
| D3 Strategy hint ("ask before guessing") | **None** in this change | The model guesses early (4.6), so a hint would change the starting policy of every arm a lot: a research decision, not a format fix. |
| D4 KV cache | **Keep it across moves with an explicit decoding loop** (a new policy class), not by passing the cache back into `generate` | 4.1: the history is read again every move. 4.5: a cached loop reproduced the saved games. Every step is visible and independent of `generate`'s internals, including its hidden defaults. |
| D5 Feedback wording | **Unchanged**, moved into a user message of the chat | 4.7: restating made no practical difference. |

Also settled with these decisions:
- The end-of-turn token `<|im_end|>` is part of the action, sampled and trained; the action
  cap rises from 3 to 4 tokens so `Q13<|im_end|>` fits.
- Token limits are computed from the tokenizer and the game, not guessed. A worst-case
  20-move game with 16 candidates needs 546 completion tokens and up to 1,621 context tokens
  (named games have the longest prompts); the Zoo settings use 560 and 1,640. With 32
  candidates the context needs up to 2,351. The worst case counts every move with a 4-token
  action, the `<|im_end|>` the environment adds when an action fills the cap, and the
  longest feedback turn. That longest turn is `rephrase`, which the Q-ID parser never
  produces, so the bound is up to 19 tokens larger than strictly needed. Training and
  baselines refuse to start below it. (An earlier version of this document gave 508 and
  1,583; that arithmetic left out the added `<|im_end|>` tokens and the longest feedback
  word. The previous training-notebook default of 128 completion tokens would have ended a
  20-move game after about 7 moves.)
- Dropped: compacting the candidate table (it would save only about 57 tokens).
- Deferred until the rollout benchmark measures time: reading the prompt once per GRPO group.
  While games are short (1.6 moves) it would save more than the KV cache (about 6× vs 1.5×
  fewer tokens read); in a full 20-move game the KV cache saves about 16×.
- Out of scope: the free-form question mode (API parser) keeps its old format, so its results
  must not be compared head to head with Q-ID arms until it gets the same treatment.

## 6. Implications for training

- The learning signal at the start is sparse. With `TaskReward`, every lost game scores
  exactly −0.4, however it was played, so rewards differ within a group only when a sibling
  wins, about 1 time in 16 for the untrained model. In 4.6, 3 of 10 groups of 4 had any
  signal.
- The untrained model does not use answers (4.7), so early wins are luck. GRPO has to
  discover deduction from those rare wins. Larger groups, an SFT start (checklist E3), or a
  reward for informative questions (the information-gain arm) would change this; it should
  be decided before training, not discovered during it.
- Numbers to watch once training starts: the share of actions that are questions, how often
  guesses fit the answers received, and the first-rows bias.
- SFT data must be written in the new format.

## 7. Limitations

- Small samples: 10 games per cell for first moves and greedy games, 5 games × 4 rollouts
  for sampled groups, 10 games per variant for the wording probe.
- Only the untrained model was probed. A trained policy may respond to the format or the
  feedback wording differently.
- CPU, fp32. Training runs on GPU, possibly in half precision; numbers there can differ
  slightly.
- The wording probe used histories chosen by a good player, not the model's own, and one
  restated wording.

## 8. Where things are

- Probe scripts, raw outputs, logs and summary scripts:
  `results/context-probes-dev-c16-12-06-26/`. Its `README.md` lists every file and how to
  rerun it; each summary script prints the tables above from the raw `.jsonl` files.
- Saved baselines analysed (old format, unchanged): `results/baseline-dev-c16-n50-jyo-12-05-26/`
  (`named-turns.jsonl`, `anonymous-turns.jsonl`).
- Code discussed: `src/rl_pipeline/rollout.py` (`public_prompt`, `play_games`),
  `src/rl_pipeline/models.py` (`TransformersPolicy`), `src/rl_pipeline/trainer.py`,
  `src/rl_pipeline/train.py`, `notebooks/06_train.ipynb`.
- Related checklist items in `docs/entropy_grpo_course_checklist.md`: E7 (rollout
  caching and batching benchmark), E3 (SFT), P17, P19.
- The design and the implementation plan are working documents on branch
  `context-management`, under `docs/superpowers/`, and are not committed.

## Terms

- **Chat template**: the special markers (`<|im_start|>system`, `<|im_start|>user`,
  `<|im_start|>assistant`, `<|im_end|>`) an instruct model was trained with to tell whose
  turn it is. Without them, the model treats the prompt as a document to continue.
- **Greedy vs sampling**: greedy always takes the most likely token; sampling at
  temperature 1 draws from the model's full distribution, as GRPO does.
- **KV cache**: the model's internal notes about tokens it has already read. Keeping them
  between moves means only new tokens are read.
- **GRPO group and advantage**: GRPO plays several rollouts of the same game and scores each
  against the group's mean reward; equal rewards give zero advantage and no learning.
