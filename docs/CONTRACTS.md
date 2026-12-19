# Shared boundaries

CHECKLIST.md files describe future project work. This document describes the
smaller implemented slice; checklist items are not claims of completed work.

## Invariants

1. The environment alone answers questions and updates surviving candidates.
2. Player and parser receive the original public table and relevant history.
   Neither receives the target, entropy, or rewards. The filtered set (the candidates
   still consistent with the answers) stays private by default. With the environment's
   `show_remaining` option, the observation also carries it and every feedback turn lists
   it ("Still possible: G0 G3 G7."). It is a function of the public table and answers
   only, so it reveals nothing more about the target; it takes over the player's state
   tracking, which changes the task. Runs record such transcripts as
   chat-transcript-v2-remaining.
3. Each policy action consumes one move; internal parser retries consume none.
   Each question may be asked once: a repeat (negation included) gets the feedback
   "repeated", no answer, and no filtering. A game has one guess of a listed ID: a
   correct guess wins (end reason correct_guess) and a wrong guess loses
   (wrong_guess); either ends the game. An unlisted ID is an invalid action, not
   the guess. Running out of moves without a guess loses (move_limit). Singleton
   candidate sets still require an explicit guess.
4. Each GRPO group has G complete games with the same roster, target, order,
   and prompt. State and samples are independent. Infrastructure failures do not
   become losing games or partially accepted groups.
5. By default (`RunConfig.credit = "per_game"`), one complete-game return supplies
   one group-relative advantage to that trajectory's policy tokens. This is
   trajectory-level shaping, not per-turn advantage assignment. The one exception is
   `credit = "state_value"` (M4, used by E15): each move gets its own credit, given
   to that move's policy tokens, with no group mean
   (notebooks/experiments/README.md, section 4).
6. New policy tokens are counted and trained once. Initial prompts, supplied
   feedback, padding, and copied history have zero direct policy loss. Context
   can still influence future predictions and their gradients.
7. Group size divides each local microbatch. Native TRL owns reward normalization,
   GRPO loss, gradient accumulation, optimization, and DDP synchronization.

## Records

| Record | Producer | Meaning |
| --- | --- | --- |
| GameSpec | Game/data developer | Fixed roster and private target |
| Observation | Environment | Public roster, normalized action/answer history, remaining moves |
| Predicate / Action | Parser | Exactly one question predicate or guess |
| ParseResult / ParseAttempt | Parser | Final interpretation and individual API attempts |
| Transition / StepResult | Environment | Public observation separated from private evidence, including entropy before/after (log2 of surviving count) and each question's expected information gain |
| GeneratedTurn | Policy backend | Exact sampled IDs and aligned behavior log probabilities |
| Trajectory | Driver | Complete game, token mask, and transition evidence |
| RewardBreakdown | Scorer | Named components whose sum is the scalar return |

The fixture executes equality predicates. Operator and negation fields make
future numeric predicates possible without changing the record shape. The question
language is the question catalog (`baselines_sft.catalog.question_catalog`): equality
questions only, one per Boolean attribute plus `legs == k` for each legs value in the
data. Positive and negative wording of the same question share one canonical form
(`negated` records the wording). The API validator accepts exactly these questions;
comparisons such as "more than 4 legs?" are invalid, and a value outside the data is
unsupported. Widen the catalog, validator and environment together when extending the
question language.

Raw actions are Q-IDs and G-IDs. A Q-ID indexes the question catalog (on the fixture,
whose attributes are all Boolean, Q0..Q4 match the displayed column order); a G-ID
indexes the displayed row order (G0..G31 on the fixture). Free-form mode accepts one yes/no question; guesses still use G IDs and
bypass semantic parsing. Changing this language requires a contract-version
change and renewed integration tests.

## Parser failures

valid carries an action. unsupported, ambiguous, and invalid are interpreted game
events without an action. failed means the parser could not produce a usable
interpretation; the driver stops the incomplete batch.

ParseAttempt preserves stage, HTTP status, provider error code, request ID,
duration, and token usage. Stages distinguish transport, service, request setup,
output validation, and success. A 404 is a request failure, not a wrong question.
Temporary 429/server errors have bounded retries. Spend/credit failures and a
Retry-After exceeding the configured bound stop retries.

HTTP 200 with malformed JSON or an invented attribute is an output validation
failure. Correct interpretation of a question about unavailable data is
unsupported. Schema-valid but semantically wrong interpretation needs an audit
set; type validation alone cannot detect it.

Attempts remain separate from the final action outcome. Cache hits have no new
attempts. The future evaluation developer chooses aggregation and denominators
from this raw evidence, including incomplete coverage rather than silent drops.

The included frontier adapter uses Anthropic Messages. Set an exact model ID and
ANTHROPIC_API_KEY. No live request runs in CI. Other providers implement the same
QuestionParser interface without changes to the environment or trainer.

## Token and trainer protocol

chat-transcript-v2 is a prefix-preserving transcript in the model's ChatML chat template
(Q-ID mode). The driver renders the system message and the first user message once with
the tokenizer's chat template and encodes them, appends the exact sampled action IDs
(ending with <|im_end|> when the model ends its turn), and then appends, with mask 0,
<|im_end|> if the model did not end its turn and the feedback as a user turn. It never
reconstructs older sampled tokens from decoded text. Free-form mode keeps the plain
transcript of plain-transcript-v1. Training, baselines and evaluation use this protocol.

chat-transcript-v2 supersedes plain-transcript-v2, a label used briefly on the
rl-experiments branch before the chat format was merged in; no run was recorded under it.
Its rule carries over: the end-of-turn token (EOS, <|im_end|> for Qwen) is part of the
action, so it has policy mask 1 and is trained on: the model learns when an action stops,
not only what it says. Actions are decoded with special tokens skipped, so the parsers see
the same text as before. max_action_tokens is the longest action's token count plus one for
the EOS. chat-transcript-v2-remaining is the same protocol, except that each feedback turn
has one more line listing the G labels of the candidates still possible, in table order;
the initial prompt is identical. Its worst-case game lists every candidate in every
feedback turn, so it needs larger token limits. Scripted demonstrations
(baselines_sft.demos) replay controller games through the same rollout code, so they carry
exactly these tokens and masks, chat markers included.

GameGRPOTrainer overrides only _generate_single_turn in pinned TRL 0.29.0.
That release's ordinary Transformers path does not call the custom rollout hook,
so the narrow override returns the native generation tuple plus env_mask and
scalar rewards. The library handles the remaining training algorithm. Upgrade
only after rerunning group, mask, update, and resume tests.

One fresh generation batch supplies one optimizer update, optionally through
gradient accumulation. No rollout-reuse buffer spans completed optimizer steps.
Native sampler/RNG recovery therefore identifies the next manifest rows.

## Extending a component

- Environment: implement GameEnvironment or extend TableGameEnvironment. Preserve
  authoritative beliefs and public/private separation.
- Parser: implement parse_batch with one result per input in the same order.
  Preserve statuses and diagnostics.
- Reward: implement score using transitions. Do not mutate traces or duplicate
  belief updates. New reward randomness must have explicit checkpointed state.
- Policy: implement generate_batch over exact prefixes. A different sampling
  distribution may require explicit probability-ratio handling.
- Evaluation: reuse load_inference_policy and play_games, without an optimizer
  or trainer. Group labels there can be ordinary bookkeeping IDs.

Records are plain dataclasses; ABCs define only replaceable operations;
orchestration stays in functions. There is no registry.
