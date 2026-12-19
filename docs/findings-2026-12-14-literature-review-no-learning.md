# Literature review: why our GRPO runs do not learn, and what others have done about it (2026-12-14)

## Why this review exists

E4, E5 and E6 trained the hint start with GRPO. None of them improved play on held-out games
(`docs/findings-2026-12-13-flat-curve.md`). E4's iteration-3 gradient check then showed:
- two independent updates agree only about 13% (ρ₈ = 0.13);
- almost all of the signal comes from the few groups that contain a lost game.

The same run found that arms I and B would make almost the same update (cosine 0.9992;
`docs/findings-2026-12-13-arm-separation.md`). The next step is an open team decision
(`results/experiments/README.md`, iteration 3).

This review collects what other research has learned about the same problems, so that the
decision rests on more than our own runs. It covers 34 papers and one technical blog post.
They are about:
- GRPO and its variants;
- sparse or collapsed reward signals;
- credit assignment in multi-turn agents;
- LoRA and step size;
- warm starts and exploration;
- question asking and information-gain rewards (including Twenty Questions);
- evaluation with few seeds.

**How to read it.**
- Section 1 restates our symptoms as seven candidate causes, C1–C7.
- Section 2 maps each paper to those causes.
- Section 3 holds one entry per paper. Each entry has the title, the authors, the venue, a
  link, a summary of the paper and a **hook** to our project.
  - The summary reports only what the paper says.
  - The hook is our own reading: a hypothesis, not a result. It names the cause it bears on,
    and the project number it rests on with its source.
- Section 4 turns the hooks into recommended steps, ordered by value against cost. Each step
  names the `shared.json` key and the notebook that owns it.
- Section 5 lists the references.

**Sources and their limits.**
- Every paper was checked against its arXiv or venue page.
- Numbers come from those pages. Most come from the abstract or the main text. Some come from
  a tool's extract of a long page; those are marked "(as extracted)" where they matter.
- Venues are given as the arXiv listing or the conference page states them.
- Nothing in this review is a new measurement. Where a hook contains arithmetic, the
  arithmetic is ours and is shown.

## 1. Our setup and symptoms, in one page

**Setup** (`configs/experiments/shared.json`, iteration 3):
- **Model:** Qwen2.5-1.5B-Instruct in fp16 on a T4, with a LoRA adapter (rank 8, α = 16) on
  every linear projection.
- **Warm start:** SFT on greedy-controller games, with the candidate hint on. The hint lists the
  candidates that are still possible after each answer.
- **Game:** 16 candidates, at most 20 moves. Each action is at most 4 tokens. About 9 moves and
  28 action tokens per game.
- **GRPO:** TRL 0.29, `dr_grpo`, `scale_rewards = none`, β = 0.04 (k3 estimator), learning
  rate 2e-5, temperature 1. G = 4 games per group, 8 groups per update.
- **Fully on-policy:** `num_iterations = 1` (`src/rl_pipeline/train.py`), and one optimizer step
  per generation batch. So the importance ratio is exactly 1, and PPO's clipping never activates.

**Reward arms** (`notebooks/experiments/README.md` §5):
- **B** (speed baseline): 1[win] − c·M, with c = 0.01, where M is the number of moves and a
  loss counts as 21.
- **I** (information): B + λ Σₜ δ^(t−1) ΔHₜ/H0, with λ = 0.2 and δ = 0.95.
- **U** (undiscounted): I with δ = 1.
- **S** (shuffled): I with the bonus shuffled among a group's games.

**Seven candidate causes.** The evidence column quotes the project's own records.

| ID | Candidate cause | Evidence in our runs |
|---|---|---|
| **C1** | **Too few groups carry a signal.** At an extreme win rate, most groups have one outcome. | The start wins about 93% of sampled games. 80% of groups of 4 are all won. ρ₈ = 0.13 (95% interval −0.06 to 0.32), and B_noise ≈ 54 groups against 8 per update. The 19% of groups with a loss carry 99.4% of the squared gradient. An all-won group's mean advantage is about 0.02, against 0.43 in a group with a loss. (E4 iteration 3; flat-curve report) |
| **C2** | **Coarse credit across moves.** One advantage covers every move of a game. | About 28 action tokens (about 9 moves) share one advantage. 104 of 114 sibling losses are wrong guesses, mostly made with two candidates left. 75% of the questions asked with two candidates left have zero EIG. (flat-curve report) |
| **C3** | **The step size** (LoRA rank 8, AdamW, learning rate 2e-5). | Learning rate 1e-4 changed question choice within 13 updates in iteration 1, before the hint. ρ₈'s upper bound (0.32) rules out step size as the only cause. (E5 iteration 1; E4 iteration 3) |
| **C4** | **The KL anchor** (β = 0.04). | KL plateaus at about 0.003–0.01. A rough estimate puts the penalty's push-back at about 1% of a mixed group's advantage. (flat-curve report §c) |
| **C5** | **The warm start and exploration.** | Both flat starts sat at extreme win rates: 6% before the hint, 93% with it. Per-token entropy fell from 0.59 to 0.55 over E4's 80 updates in iteration 2. (flat-curve report) |
| **C6** | **The bonus repeats the outcome,** so arm I cannot separate from arm B. | cos(A_I, A_B) = 0.9992. 93.9% of wins resolve all uncertainty, against 0.9% of losses. Arm U's summed bonus is λ(H0 − H_end)/H0, which depends on the final state only. (arm-separation report) |
| **C7** | **What "flat" can detect.** | One seed. The detection limit is about 0.4 moves on 200 paired dev games, or 0.01 bits of probe EIG. The probe states are early-game, but the waste is late. (flat-curve report) |

**Three setup facts decide whether a paper's finding transfers to us:**
1. **Clipping is inactive.** We train fully on-policy (ratio = 1), so methods that work through
   the clipped ratio do not act here: DAPO's "clip-higher" and the clipping bias in "Spurious
   Rewards" (entries [3], [33]). Methods that change the advantages, the sampling or the
   gradient itself do transfer.
2. **The update, not the rollout, is the expensive part.** Rollout is about 23% of an 82.5 s
   update at micro-batch 2 (E4 iteration 3). Methods that sample more games and train on fewer
   are cheap for us.
3. **Our beliefs are exact.** The environment knows the remaining candidates, every question's
   expected information gain (EIG), and every answer. Methods that must *estimate* values or
   beliefs can use exact values here.

## 2. Evidence map

Each paper's main bearing on C1–C7, and the lever it suggests.

| # | Paper (short name) | Causes | Main lever for us |
|---|---|---|---|
| 1 | DeepSeekMath (GRPO) | C1, C2, C4 | Process-supervised GRPO (per-step advantages); the origin of β = 0.04 |
| 2 | Dr. GRPO | C1, C4 | Keep `scale_rewards = none`; β = 0 is common |
| 3 | DAPO | C1, C4 | Dynamic sampling: train only on groups with mixed outcomes |
| 4 | LILO (learnability) | C1, C5 | Sample training games where the win rate is near 50% |
| 5 | Online difficulty filtering | C1, C5 | Theory: the room to improve grows with p(1−p) |
| 6 | PODS | C1 | Sample more games per group, keep the most different ones |
| 7 | GRESO | C1 | Skip games that gave no signal before |
| 8 | Negative reinforcement (NSR) | C1, C2, C5 | Our signal is almost all "penalize the loss"; what that does |
| 9 | LUFFY | C1, C5 | Put one expert (controller) game into each group |
| 10 | Gradient noise scale | C1, C3 | Why more groups per update buys steps, not samples |
| 11 | GiGPO | C2, C6 | Per-move advantages from repeated states, with no extra rollouts |
| 12 | MT-GRPO | C2, C6 | Turn-level advantages beat summing turn rewards into the return |
| 13 | IGPO | C2, C6 | Per-turn information gain, with per-turn credit |
| 14 | RAGEN / StarPO | C1, C2, C5 | Variance filtering; early-warning signals of collapse |
| 15 | VinePPO | C2 | Monte Carlo values at intermediate states |
| 16 | Rewarding progress (PAVs) | C2, C6 | A step's reward = its change in success probability under a prover |
| 17 | ArCHer | C2 | Turn-level values make Twenty Questions RL about 100× more sample-efficient |
| 18 | LMRL-Gym | C2, C7 | On Twenty Questions, simple value-aware methods beat online PPO |
| 19 | LoRA Without Regret (blog) | C3 | LoRA's learning rate is about 10× full fine-tuning's; rank 1 suffices for RL |
| 20 | Tina | C3 | LoRA GRPO on a 1.5B Qwen-family model works cheaply |
| 21 | ProRL | C4, C5 | A KL penalty with periodic reference resets |
| 22 | Does RL incentivize reasoning? | C5 | RL sharpens what the start already samples |
| 23 | Cognitive behaviors | C5 | RL amplifies behaviors the start already shows |
| 24 | Entropy mechanism | C5 | Entropy falls when likely actions get positive advantage |
| 25 | SFT memorizes, RL generalizes | C5 | SFT for format; RL for transfer |
| 26 | Potential-based shaping | C6 | What a shaping bonus can and cannot change |
| 27 | Twenty Questions planning | C1, C2, C5 | Outcome RL from an imitation start barely moved Twenty Questions play |
| 28 | Uncertainty of Thoughts | C6 | Information-gain lookahead for question choice |
| 29 | Learning to ask (EIG + DPO) | C2, C5, C6 | Preference pairs of high- and low-EIG questions |
| 30 | BED-LLM | C5, C6 | LLMs fail to update beliefs in context; external EIG helps |
| 31 | ASIG | C6 | GRPO with an EIG reward on Twenty Questions (closest current work) |
| 32 | PAPRIKA | C1, C5 | A curriculum by the spread of moves; offline preference training |
| 33 | Spurious rewards | C6, C7 | Arm S's rationale, and why it may not apply on-policy |
| 34 | Statistical precipice | C7 | IQM and stratified bootstrap with few runs |
| 35 | A sober look at reasoning progress | C7 | 1.5B RL gains often sit inside seed variance |

## 3. The papers

### Theme A: too few groups carry a signal (C1)

#### [1] DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
- **Authors:** Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, et al.
  (11 authors)
- **Venue:** arXiv preprint, 2024
- **Link:** https://arxiv.org/abs/2402.03300

**Summary.**
- **GRPO.** The paper introduced Group Relative Policy Optimization (GRPO), a variant of PPO
  without a critic (value model). For each question it samples a group of outputs, scores them,
  and uses each output's reward, normalized within the group, as the advantage of all its tokens.
  The baseline comes from the group's own scores, which saves the memory of a critic.
- **Regularization.** A KL penalty to a reference model is added directly to the loss, using an
  unbiased estimator (the "k3" form our trainer uses). As extracted from the paper, the
  coefficient is 0.04, the learning rate 1e-6, and the policy takes a single update after each
  exploration stage.
- **A process-supervised variant.** When a reward is given per reasoning step, the step rewards
  are normalized, and each token's advantage is the sum of the normalized rewards of the steps
  from that token onwards.
- **Iterative RL.** It resets the reference model to the current policy at each iteration.
- **Why RL works.** In the paper's analysis, RL improves Maj@K but not Pass@K. The authors read
  this as RL making the output distribution more robust (boosting correct answers that are
  already among the top samples), rather than adding new capability.

**Hook (our hypothesis; C1, C2, C4).**
- **β is a borrowed value.** Our β = 0.04 is DeepSeekMath's coefficient. It was set for a
  different regime: full fine-tuning at learning rate 1e-6 with large groups. Nothing in our
  runs chose it for LoRA at 2e-5 with G = 4. E4 confirmed it only through a KL alarm.
- **A ready template for per-move credit (C2).** The process-supervised variant is the closest
  GRPO-native recipe. Our environment gives exact per-move quantities (ΔH, EIG, moves used), so
  per-move rewards need no learned reward model. Each move's action tokens would get the sum of
  the normalized per-move rewards from that move onwards (Section 4, Step 2).
- **What GRPO can do.** The Maj@K finding says GRPO mostly sharpens what the start already does.
  This frames the headroom check in Step 0b: does the start's own sampling already contain
  efficient games?

#### [2] Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)
- **Authors:** Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun
  Lee, Min Lin
- **Venue:** arXiv preprint, 2025
- **Link:** https://arxiv.org/abs/2503.20783

**Summary.** The paper finds two optimization biases in GRPO's loss.
1. **Length bias.** Dividing each response's loss by its length favours short correct answers,
   and penalizes long wrong answers less. Wrong answers therefore grow longer.
2. **Difficulty bias.** Dividing advantages by the group's reward standard deviation gives
   higher weight to questions whose rewards barely vary, those that are "too easy or too hard".

**The fix, Dr. GRPO.** Remove both terms, so the advantage is the reward minus the group mean.
The authors show this recovers an unbiased policy-gradient objective (the same as RLOO up to
scaling). They also report:
- **Templates.** Prompt templates strongly change what base models do before any RL. With no
  template, Qwen2.5-Math-7B scores higher than with the Qwen chat template (38.2 against 26.5
  average).
- **Results.** A minimalist recipe reaches 43.3% on AIME 2024 with a 7B base model.
- **No KL.** The paper sets β = 0 throughout.

**Hook (our hypothesis; C1, C4).**
- **Our loss already follows this paper.** E4 chose `dr_grpo` with no reward scaling in
  iteration 1.
- **The difficulty bias is the trade-off our own check found.** Per-group scaling would
  up-weight the 80% of groups that are all won, where returns differ only by about 0.025. The
  arm-separation report found that this enlarges their gradients about 23 times more than those
  of mixed groups, and lowers ρ₈ from 0.13 to 0.05. Dr. GRPO's analysis says the same from
  theory. So "no scaling" should stay, and the fix for C1 lies elsewhere.
- **Prompt format matters before RL, too.** This matches our own policy-context findings: the
  chat format moved valid actions to 99–100%.
- **β = 0 is common** in recent recipes (this paper, [3], [9], [12]). It is a cheap option in
  E4 (Step 4).

#### [3] DAPO: An Open-Source LLM Reinforcement Learning System at Scale
- **Authors:** Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, et al.
  (35 authors)
- **Venue:** NeurIPS 2025 (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2503.14476

**Summary.** DAPO adds four techniques to GRPO and releases the training system:
- **Clip-Higher.** Asymmetric clipping (ε_low = 0.2, ε_high = 0.28), to avoid entropy collapse.
- **Dynamic Sampling.** Over-sample, then filter out every prompt whose group accuracy is 0 or 1.
  Keep sampling until the batch is full of prompts with mixed outcomes.
- **Token-level loss.** Normalize by the total number of tokens, not per response.
- **Overlong handling.** Mask truncated answers, and add a soft length penalty.

It also removes the KL penalty: the authors argue that a long-reasoning model must diverge far
from its start, so "this restriction is not necessary".

**Setting.** 16 responses per prompt, 512 prompts per batch, and 16 gradient updates per
rollout step, at learning rate 1e-6.

**Ablation (AIME 2024 avg@32, Qwen2.5-32B base).** Each line adds one technique:

| Configuration | AIME 2024 |
|---|---|
| Naive GRPO | 30 |
| + overlong filtering | 36 |
| + clip-higher | 38 |
| + soft overlong punishment | 41 |
| + token-level loss | 42 |
| + dynamic sampling (full DAPO) | 50 |

So dynamic sampling was the largest single step. The authors also report that the same
performance is reached faster with it, because fewer training steps are needed.

**Hook (our hypothesis; C1).**
- **What dynamic sampling would do here.** It targets C1 directly. At our win rate, an update of
  8 groups holds about 1.5 mixed groups (E4 iteration 3). Dynamic sampling would fill every
  update with 8.
- **A rough prediction (our arithmetic, from E4's own estimates).**
  - E4 measured that two mixed groups' gradients agree at ρ₁ = 0.112 (±0.166, from only 12
    groups).
  - In E4's model, ρ_B = 1 / (1 + (1/ρ₁ − 1)/B).
  - So 8 mixed groups per update would give ρ ≈ 0.50, against 0.13 now. The interval is wide.
- **The cost.**
  - Collecting 8 mixed groups at a ~20% rate needs about 40 groups (160 games) of rollouts per
    update, five times today's. Rollout is ~19 s of an 82.5 s update, so this adds roughly 75 s
    if rollout time scales linearly: about twice the time per update.
  - The alternative, 40 unfiltered groups per update, would give ρ ≈ 0.43 (from B_noise = 53.5)
    at about five times the time, because the backward pass, not the rollout, dominates.
- **Two caveats.**
  - Clip-Higher does not apply to us (clipping is inactive on-policy).
  - **The filter acts against arm separation.** It removes the all-won groups, where most of
    arm I's distinct share lives (arm-separation report §4). It could fix the curve while making
    I and B even more alike. Step 2 (per-move credit) addresses both.

#### [4] Learning to Reason at the Frontier of Learnability (LILO)
- **Authors:** Thomas Foster, Anya Sims, Johannes Forkel, Mattie Fellows, Jakob Foerster (author
  list of the latest arXiv version)
- **Venue:** NeurIPS 2025, as "LILO: Learning to Reason at the Frontier of Learnability"
  (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2502.12272

**Summary.**
- **The problem.** The authors observe that, throughout RL training of LLMs with PPO and VinePPO
  on two common datasets, many questions are either solved by every attempt or by none. Neither
  kind gives a useful training signal: the first is already learned, the second gives nothing to
  compare.
- **The method.** They adapt "sampling for learnability" from the RL curriculum literature: a
  curriculum that prioritizes questions with a high variance of success, where the agent
  sometimes succeeds but not always.
- **The result.** The curriculum consistently improves training across algorithms and datasets.
  The NeurIPS version reports better final test accuracy and up to a 3× reduction in the
  training steps needed to reach it.
- (The full text could not be retrieved, so the details of the estimator are not given here.)

**Hook (our hypothesis; C1, C5).**
- **The size of the problem (our arithmetic).** For a pass/fail outcome with win probability p,
  the variance of success is p(1−p): 0.065 at p = 0.93, against 0.25 at p = 0.5.
- **What that means for a group of 4.** The chance that a group has mixed outcomes is
  1 − p⁴ − (1−p)⁴. That is 0.25 at p = 0.93, and 0.875 at p = 0.5, so about 3.5 times as many
  informative groups. We observe 19–20% mixed groups, slightly below 0.25, as expected when games
  differ in difficulty.
- **Selection over our own games.** Our 2,000 training games are a fixed list, so learnability
  sampling could pick the games where the start's win rate is intermediate.
- **Whether that is possible is a CPU question (Step 0a).** From E4's 8 siblings per dev game:
  how many games have 0 < p̂ < 1? If almost every game is always won, selection cannot help, and
  the difficulty itself must change (Step 3).

#### [5] Online Difficulty Filtering for Reasoning Oriented Reinforcement Learning
- **Authors:** Sanghwan Bae, Jiwoo Hong, Min Young Lee, Hanbyul Kim, JeongYeon Nam, Donghyun Kwak
- **Venue:** EACL 2026 (main conference); arXiv 2025
- **Link:** https://arxiv.org/abs/2504.03380

**Summary.**
- **Theory.** The paper gives a theoretical reason to train on prompts of intermediate
  difficulty. For KL-regularized RL with strength β, the KL divergence between the initial and
  the optimal policy is bounded below by p(1−p)/(2β²), where p is the prompt's success
  probability. This bound is largest at p = ½ and zero for prompts that are always or never
  solved. In other words, the possible improvement is lower-bounded by the variance of success.
- **Method: "balanced online difficulty filtering".** Sample a group per prompt and keep the
  prompt only if its group accuracy lies within a band (for example 0.25–0.75). Keep sampling
  until the batch is full.
- **Setting.** Qwen2.5-3B (after a cold-start SFT) and Qwen2.5-7B, with 16 rollouts per prompt.
- **Results.** Up to +12% over plain GRPO in less than half the training steps. At 3B, AIME rose
  by about 10 points.
- **Cost.** As extracted from the paper, one-sided ("skewed") filters did worse than balanced
  ones, and very narrow bands need many more rollouts to fill a batch.

**Hook (our hypothesis; C1, C5).**
- **The bound applies to us directly.** At p ≈ 0.93, p(1−p) is about a quarter of its maximum.
  So even the best possible update has little room at the hint start.
- **Our filter could only be one-sided.** E4's 64 gradient groups contained no all-lost group,
  so a filter here could only drop all-won groups. The paper's caution about one-sided filters
  suggests filtering alone is not enough. Moving the start's win rate toward ½ (Step 3) is the
  deeper fix.
- **A note on β.** A larger β tightens this bound's link between p(1−p) and the KL to the
  optimum. That bears on C4 only after C1 is fixed.

#### [6] Not All Rollouts are Useful: Down-Sampling Rollouts in LLM Reinforcement Learning (PODS)
- **Authors:** Yixuan Even Xu, Yash Savani, Fei Fang, J. Zico Kolter
- **Venue:** Transactions on Machine Learning Research (2026), per the arXiv listing; also an
  ICML 2026 poster
- **Link:** https://arxiv.org/abs/2504.13818

**Summary.** PODS (Policy Optimization with Down-Sampling) starts from a cost asymmetry. Rollouts
are "embarrassingly parallel and relatively memory-light", while policy updates are memory- and
communication-intensive. So PODS works as follows:
- **Down-sampling.** Generate n rollouts per prompt, but update on only m < n of them.
- **The rule.** "Max-variance down-sampling" keeps the subset with the largest reward variance.
  The authors prove that the best subset is the k highest plus the m − k lowest rewards. For
  binary rewards that is the m/2 best and the m/2 worst. It runs in O(n log n).
- **Setting.** Most settings used a ratio of 4 (for example 64 → 16). Models included
  Qwen2.5-3B-Instruct and Llama-3.2-3B trained with LoRA on one GPU.
- **Results.** PODS reached GRPO's peak test accuracy at least 1.7× faster.
- **A caveat the authors state.** Selecting rollouts makes PODS behave off-policy.

**Hook (our hypothesis; C1).**
- **Same asymmetry, stronger here.** Our T4 is memory-bound at the update (micro-batch 2), and
  rollout is only 23% of the time.
- **An option (our arithmetic, assuming independent games at p = 0.93).**
  - Play 8 games per training game and keep 4: the best 2 and the worst 2 by return. The update
    size and memory are unchanged.
  - The chance that the 8 contain a loss is 1 − 0.93⁸ ≈ 0.44, against 0.25 for 4 games.
  - With 16 games it is ≈ 0.69.
- **Within all-won groups,** keeping the extremes also keeps the fastest and the slowest wins.
  That is the move-cost contrast that arm B learns from.
- **Isolation.** The selection rule must be the same in every arm, which it is if it uses each
  arm's own return. It is a code change in the trainer (Step 1).

#### [7] Act Only When It Pays: Efficient Reinforcement Learning for LLM Reasoning via Selective Rollouts (GRESO)
- **Authors:** Haizhong Zheng, Yang Zhou, Brian R. Bartoldson, Bhavya Kailkhura, Fan Lai, Jiawei
  Zhao, Beidi Chen
- **Venue:** NeurIPS 2025 (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2506.02177

**Summary.** GRESO filters prompts *before* rollout, where DAPO's dynamic sampling filters after
it.
- **The observation.** Whether a prompt gives zero-variance rewards is consistent over time.
  Over 90% of the zero-variance prompts in one epoch were also zero-variance in the previous
  epoch. Only about 20% of earlier zero-variance prompts become useful again.
- **The rule.** Each prompt gets a skip probability p_f = 1 − p_e^z, where z counts its recent
  consecutive zero-variance rollouts. p_e is tuned to hit a target share of zero-variance
  prompts.
- **Results.** Up to 2.4× faster rollout and up to 2.0× faster training overall, without loss of
  accuracy. Models included Qwen2.5-Math-1.5B and 7B, and DeepSeek-R1-Distill-Qwen-1.5B.

**Hook (our hypothesis; C1).**
- **GRESO needs history, which our runs lack.** Every update draws 8 games that no other update
  uses, and 150 updates use only 1,200 of the 2,000 training games.
- **What does transfer: a static pre-screen with the warm start.**
  - Play 4 games per training game once, before any arm trains. Keep the games with a mixed
    outcome, or with a large spread of moves.
  - At about 19 s per 32 games, 8,000 games take roughly 80 minutes on a T4 (our estimate).
  - Every arm then trains on the same selected games, which keeps the experimental isolation of
    README §5.3. Online filters, by contrast, choose games from each arm's own policy (Step 1).

#### [8] The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning
- **Authors:** Xinyu Zhu, Mengzhou Xia, Zhepei Wei, Wei-Lin Chen, Danqi Chen, Yu Meng
- **Venue:** NeurIPS 2025 (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2506.01347

**Summary.** The authors split RL with verifiable rewards into:
- **positive sample reinforcement (PSR):** raising the probability of correct answers;
- **negative sample reinforcement (NSR):** lowering the probability of wrong ones.

**Findings.**
- **NSR alone works.** Training only on wrong samples works well. On Qwen2.5-Math-7B, MATH
  Pass@1 rose from 63.2 to 75.7 under NSR (PSR 74.1, GRPO 76.3).
- **NSR keeps diversity.** NSR preserved Pass@k at large k (Pass@256 96.9, equal to the base
  model), while PSR reduced it (91.2).
- **Entropy.** NSR kept entropy close to the base model's, while PSR dropped it quickly.
- **Why: the gradient.** NSR lowers the probability of the sampled wrong token, and moves that
  mass to the other tokens *in proportion to their current probability*. So it refines what the
  model already believes.
- **A variant.** "Weighted-REINFORCE" down-weights the positive term (λ = 0.1) and does well
  across MATH, AIME 2025 and AMC23.
- **Models.** Qwen2.5-Math-7B, Qwen3-4B and Llama-3.1-8B-Instruct.

**Hook (our hypothesis; C1, C2, C5).** Our update is already mostly negative reinforcement.
- **Where the signal comes from.** Mixed groups carry 99.4% of the gradient. A lost game in a
  group of 4 gets the one large negative advantage. By our arithmetic, under arm B a loss
  (−0.21) against three ~9-move wins (~0.91) gets about −0.84, and each win +0.28.
- **What the paper's gradient analysis predicts.** Most losses are a wrong guess with two
  candidates left (C2). Lowering that guess moves probability mostly to the actions already
  likely at that point: often the *other* guess, not necessarily the question that splits the
  two.
- **Which guess was wrong is a coin flip.** It depends on the hidden target, so that part of the
  signal cannot be learned. It is noise.
- **That fits an unplanned observation.** In E4's iteration-3 run, the training win rate rose
  (0.927 → 0.981) while moves barely changed.
- **It motivates Steps 0c and 2.** Remove the coin-flip luck from the return, and give credit at
  the move where the choice was made.

#### [9] Learning to Reason under Off-Policy Guidance (LUFFY)
- **Authors:** Jianhao Yan, Yafu Li, Zican Hu, Zhi Wang, Ganqu Cui, Xiaoye Qu, et al. (8 authors)
- **Venue:** NeurIPS 2025 (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2504.14945

**Summary.** LUFFY mixes demonstrations from a stronger model into GRPO's groups.
- **Mixing.** Each prompt's group holds 1 off-policy trace (from DeepSeek-R1) and 7 on-policy
  samples. Advantages are computed over the mixed group.
- **Policy shaping.** Off-policy tokens can have very low probability under the current policy,
  where the ordinary gradient (bounded by π(1−π)) vanishes. So the importance weight is reshaped
  with f(x) = x/(x+γ), γ = 0.1, which gives more weight to low-probability actions.
- **Entropy.** Without shaping, the mixed-policy version's entropy "collapses much faster than in
  on-policy RL".
- **Results.** Over +6.4 points on average across six math benchmarks, and over +6.2 points on
  out-of-distribution tasks. It also trains a weak model (LLaMA-3.1-8B) where on-policy RL fails.
- **Settings.** KL β = 0, with an entropy bonus of 0.01.

**Hook (our hypothesis; C1, C5).**
- **We have an exact expert for free.** The greedy controller averages 5.03 moves and wins every
  dev game within 8 moves. Its games are already written in our chat format (they are E3's SFT
  data).
- **What one controller game per group would do.** Under arm B, the controller's ~5-move win
  beats a ~9-move sibling only by the move cost, 0.04. So in all-won groups the contrast stays
  small, unless the move cost or the return changes (Steps 0c, 3).
- **The risks.**
  - The policy is pulled toward imitating the controller (which is SFT again).
  - The controller's tokens are off-policy, so LUFFY's shaping, or something like it, is needed.
  - It is not information leakage: the controller uses only public information, given the
    candidate hint.
- **Cost.** A design change, with E4 re-run first (Step 1, optional).

#### [10] An Empirical Model of Large-Batch Training
- **Authors:** Sam McCandlish, Jared Kaplan, Dario Amodei, and the OpenAI Dota Team
- **Venue:** arXiv preprint, 2018
- **Link:** https://arxiv.org/abs/1812.06162

**Summary.** The paper introduces the *gradient noise scale*, B_noise = tr(Σ)/|G|²: the gradient's
variance across examples relative to the squared size of its mean. It shows that this statistic
predicts the largest useful batch size across domains, including reinforcement learning (Atari
and Dota).
- **Below B_noise,** doubling the batch roughly halves the number of steps needed, so the total
  amount of data needed barely changes.
- **Above it,** larger batches waste data.
- **The trade-off** between steps and data follows a simple curve.
- **The noise scale grows during training,** often by an order of magnitude as the loss falls,
  and depends little on model size.

**Hook (our hypothesis; C1, C3).**
- **E4's gradient check is built on this paper.** It measured B_noise ≈ 53.5 groups against our
  8 per update.
- **In this model, more groups per update buy fewer steps, not fewer games.** The number of games
  needed for a given amount of progress barely changes when the batch is far below B_noise. On a
  T4, where time is games, larger updates alone do not save compute.
- **The lever is the signal of each group** (a larger |G| relative to tr Σ): Steps 0c, 1 and 2.
- **The noise scale grows as training improves the policy.** At the hint start that means fewer
  losses, so C1 would worsen as training proceeds. E4's unplanned within-run rise of the win
  rate (0.927 → 0.981) points the same way.

### Theme B: credit across moves (C2, and C6)

#### [11] Group-in-Group Policy Optimization for LLM Agent Training (GiGPO)
- **Authors:** Lang Feng, Zhenghai Xue, Tingcong Liu, Bo An
- **Venue:** NeurIPS 2025 (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2505.10978

**Summary.** GiGPO adds step-level credit to GRPO without extra rollouts. Its idea is that, in a
group of trajectories that start from the same task, many trajectories pass through the same
environment states.
- **Anchor states.** Each distinct state that recurs in a group is an "anchor state". States are
  matched exactly, with a hashmap. A variant matches states whose similarity exceeds 0.9.
- **Step groups.** For each anchor state, the actions taken there (across all trajectories and
  steps) form a step-level group. Each action is scored by its discounted return from that step,
  R_t = Σ_{k≥t} γ^(k−t) r_k.
- **Step advantage.** A^S is that return, normalized within the step group.
- **Final advantage.** A = A^E + ω·A^S, where A^E is the ordinary GRPO advantage of the whole
  episode. ω = 1 was used with no tuning.

**Setting and results.**
- **Setting.** Qwen2.5-1.5B, 3B and 7B-Instruct; ALFWorld, WebShop and search-based QA; group
  size 8 (ALFWorld, WebShop); a KL term was kept.
- **Results.** Over 12% better than GRPO on ALFWorld and over 9% on WebShop.
- **Cost.** The same GPU memory and the same rollouts, with "little to no additional time cost".

**Hook (our hypothesis; C2, C6).**
- **Our game has natural anchor states.** A state is the set of questions answered and the
  answers. That fixes the remaining candidates.
- **Siblings share states, especially near the end.** All siblings in a group share the target
  and the roster, and they start from the same state. So the first move always has a step group.
  Siblings also often end at the same two remaining candidates.
- **The decision C2 points at gets its own comparison.** At the anchor state "two candidates
  left", the step group compares:
  - a coin-flip guess;
  - a zero-EIG question (one wasted move);
  - the question that splits the two (a sure win one move later).

  That is the decision where the start wastes most of its questions. Arm I's bonus would then
  separate actions *at the same state*, which is the one place where information can differ from
  outcome (C6).
- **How often states recur is unknown.**
  - E4's per-game sibling file does not store moves. The per-turn log `sample_turns.jsonl` that
    E4's play cell writes would answer it (Step 0d).
  - At G = 4, states deep in the game may rarely recur.
- **A code change is needed.** TRL gives one advantage per completion, so per-move advantages
  need a change in `GameGRPOTrainer`. The completion mask already isolates each move's action
  tokens.

#### [12] Reinforcing Multi-Turn Reasoning in LLM Agents via Turn-Level Credit Assignment (MT-GRPO)
- **Authors (v1):** Siliang Zeng, Quan Wei, William Brown, Oana Frunza, Yuriy Nevmyvaka, Mingyi
  Hong. Later versions are retitled "…via Turn-Level Reward Design" and list 12 authors, led by
  Quan Wei and Siliang Zeng.
- **Venue:** arXiv preprint, 2025 ("work in progress")
- **Link:** https://arxiv.org/abs/2505.11821

**Summary.**
- **Task.** The first version studies a two-turn tool-use task: one Wikipedia search, then an
  answer to a TriviaQA question.
- **Setting.** Qwen2.5-7B base, trained with TRL's GRPO, 21 rollouts per group, no KL penalty,
  and learning rate 1e-6.
- **Rewards.** There are turn-level rewards (did the tool run, does the search result contain the
  answer) and outcome rewards (exact match, format).
- **Three versions are compared** (validation exact match):

  | Version | How rewards become advantages | Exact match |
  |---|---|---|
  | GRPO-OR | outcome reward only | 0 (no tool calls learned) |
  | GRPO-MR | turn and outcome rewards *merged into one trajectory return* | 0.33 |
  | MT-GRPO | first turn: its own normalized turn advantage plus λ times the outcome advantage; last turn: the outcome advantage | 0.50 |

- **Stability.** MT-GRPO also showed lower variance across 10 training runs.
- **Later versions** broaden the study to more multi-turn tasks, and to PPO with per-turn
  rewards.

**Hook (our hypothesis; C2, C6).** This is the clearest controlled evidence for C6's framing.
- **Arm I is "GRPO-MR".** It adds a per-move quantity (ΔH) into one trajectory return. The paper
  found that giving each turn its own advantage was clearly better than merging the same rewards
  into the return.
- **Same trainer, and outcome-only failed outright.** It used TRL's GRPO, as we do.
- **Transfer is not certain.** Their task has 2 turns, ours about 9. They trained a 7B model with
  full fine-tuning; we train 1.5B with LoRA.

#### [13] Information Gain-based Policy Optimization: A Simple and Effective Approach for Multi-Turn LLM Agents (IGPO)
- **Authors:** Guoqing Wang, Sunhao Dai, Guangze Ye, Zeyu Gan, Wei Yao, Yong Deng, Xiaofeng Wu,
  Zhenzhe Ying
- **Venue:** ICLR 2026 (conference listing); arXiv 2025. The v2 title ends "…for Multi-Turn
  Search Agents".
- **Link:** https://arxiv.org/abs/2510.14967

**Summary.**
- **The problem.** IGPO targets "advantage collapse": in multi-turn training with outcome rewards,
  all rollouts in a group often receive the same reward, so the group-relative advantages are
  zero.
- **The turn reward.** Each turn earns the *increase* in the policy's probability of the correct
  answer. That probability is computed by teacher forcing the ground-truth answer after the turn,
  minus the same before it. The final turn earns the outcome reward (F1).
- **Normalization and credit.** All turn rewards of a group are pooled and z-scored. Each turn's
  advantage is the sum of the normalized rewards from that turn onwards (γ = 1).
- **Setting.** Search agents on Qwen2.5-7B-Instruct, with 16 rollouts per prompt and at most 10
  turns.
- **Results.** Average F1 58.7, against 51.9 for GRPO.
- **Ablation (F1).** Combining both rewards was far better than either alone:

  | Model | Outcome only | Information gain only | Both |
  |---|---|---|---|
  | 3B | 32.3 | 34.4 | 47.6 |
  | 7B | 51.9 | 52.8 | 58.7 |

  The authors note the gain is larger for smaller models.

**Hook (our hypothesis; C2, C6).** IGPO is close to "arm I with per-move credit".
- **Our information gain is exact.** It measures information as the model's own belief about the
  answer. Ours is the true posterior: with a uniform prior and exact answers, the chance that a
  guess is right is 1/|C|.
- **An exact counterpart for us.** IGPO's reward becomes a per-move reward of 1/|C_after| −
  1/|C_before|. It is cheap and has no estimation noise.
- **Two ingredients we lack.** Its gain comes from per-turn rewards *and* per-turn advantages
  (reward-to-go). We sum ours into one trajectory scalar instead (see [26]).
- **The larger gain at 3B** is encouraging for our 1.5B model, but is not evidence about it.

#### [14] RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning (StarPO)
- **Authors:** Zihan Wang, Kangrui Wang, Qineng Wang, Pingyue Zhang, Linjie Li, Zhengyuan Yang,
  et al. (18 authors)
- **Venue:** arXiv preprint, 2025
- **Link:** https://arxiv.org/abs/2504.20073

**Summary.** RAGEN trains LLM agents with trajectory-level RL (StarPO) in multi-turn games.
- **Setting.** Bandit, Sokoban and FrozenLake on Qwen2.5-0.5B-Instruct; WebShop on 3B. 8
  prompts and 16 rollouts per prompt.
- **The "Echo Trap".** Training often improves early and then collapses. The early warning signs
  are a collapse of reward variability and a drop in entropy. Gradient-norm spikes mark the
  irreversible point.
- **The stabilized variant, StarPO-S,** adds three things:
  - **Variance filtering.** Keep only the prompts whose rollouts' rewards vary most. Keeping 75%
    of prompts extended stable training on FrozenLake from 100 to 140 steps, and keeping 50%
    avoided collapse there entirely.
  - **A critic baseline.**
  - **No KL term, and asymmetric clipping.**
- **Design lessons.** Rollouts should be diverse and fresh. Reasoning traces need a reward that
  values them: "models often regress to direct action selection if reasoning offers no distinct
  reward advantage". Success-only rewards produced hallucinated reasoning.

**Hook (our hypothesis; C1, C2, C5).**
- **Variance filtering is another form of Step 1.** It again shows that removing zero-variance
  groups helps multi-turn training.
- **Their warning signs are already in our logs.** Our runs log the batch reward spread, entropy
  and gradient norm. The gradient norm already tracks the reward spread (correlation 0.70 in E4
  and 0.82 in E6). These are worth plotting in E6 as collapse warnings once the policy starts to
  move.
- **A note for a future design.** Our 4-token actions leave no room for reasoning. If the team
  ever allows a short "think" field, RAGEN's finding says it needs per-move credit to be useful.

#### [15] VinePPO: Refining Credit Assignment in RL Training of LLMs
- **Authors:** Amirhossein Kazemnejad, Milad Aghajohari, Eva Portelance, Alessandro Sordoni, Siva
  Reddy, Aaron Courville, Nicolas Le Roux
- **Venue:** ICML 2025
- **Link:** https://arxiv.org/abs/2410.01679

**Summary.** The paper argues that PPO's learned value network is a poor credit-assignment tool
for LLM reasoning: when comparing alternative steps, it barely beats a random baseline.
- **The method.** VinePPO replaces the value network with Monte Carlo estimates. From each
  intermediate state, it samples a few completions and averages their rewards. That gives an
  unbiased value for the state, and so an advantage for each step.
- **Results.** On math reasoning benchmarks it outperforms PPO and the critic-free baselines
  (including GRPO and RLOO). It reaches their peak accuracy with up to 3× less wall-clock time,
  even though each iteration is slower because of the extra sampling.

**Hook (our hypothesis; C2).**
- **Better values buy speed, despite costing more per step.** Our environment is free; the cost
  is LLM rollouts from intermediate states.
- **Two cases in our game need no rollouts at all.**
  - The value of a **guess** is known exactly: it wins with probability 1/|C| under the uniform
    posterior. Step 0c uses this to remove the coin-flip luck from the return.
  - The value of a **state** under a fixed efficient player (the greedy controller) can be
    computed on CPU ([16]).
- **Short Monte Carlo rollouts** are needed only for values under the current policy. They
  would be short (1–3 moves) when started from late states.

#### [16] Rewarding Progress: Scaling Automated Process Verifiers for LLM Reasoning
- **Authors:** Amrith Setlur, Chirag Nagpal, Adam Fisch, Xinyang Geng, Jacob Eisenstein, Rishabh
  Agarwal, et al. (9 authors)
- **Venue:** ICLR 2025
- **Link:** https://arxiv.org/abs/2410.08146

**Summary.** The paper asks what a per-step ("process") reward should measure. Its answer is
*progress*: the change in the probability of eventually succeeding, before and after the step.
- **Progress is measured under a "prover" policy** that differs from the policy being trained.
  The paper analyses which provers give useful signal: a step's advantage under the prover must
  tell good steps from bad ones in a way the base policy's own values do not.
- **Process advantage verifiers (PAVs)** are trained to predict this progress.
- **Results.** In test-time search they are more accurate than outcome reward models (the arXiv
  abstract says over 6%) and 1.5–5× more compute-efficient. As dense rewards in online RL, they
  give about 5–6× better sample efficiency.

**Hook (our hypothesis; C2, C6).** We have an exact, free prover: the greedy controller.
- **A prover value.** Its expected number of remaining moves from any candidate set,
  V_greedy(C), can be computed on CPU.
- **A dense per-move progress reward**, r_t = V_greedy(C_before) − V_greedy(C_after), would:
  - be 0 for a zero-EIG question, which leaves the set unchanged (the move cost still applies);
  - be large for the question that splits the last two candidates;
  - be potential-based ([26]), so it would not change which policy is optimal.
- **A third measure of "information".** Beside ΔH and EIG, it measures moves saved for an
  efficient player.
- **The condition for it to help.** It only helps if it is given per move, as reward-to-go.
  Summed into one return it telescopes to a function of the final state ([26]).

#### [17] ArCHer: Training Language Model Agents via Hierarchical Multi-Turn RL
- **Authors:** Yifei Zhou, Andrea Zanette, Jiayi Pan, Sergey Levine, Aviral Kumar
- **Venue:** ICML 2024 (PMLR 235)
- **Link:** https://arxiv.org/abs/2402.19446

**Summary.** ArCHer combines two levels:
- **A high-level critic.** An off-policy, value-based critic over whole utterances (turns),
  trained by temporal differences.
- **A low-level policy.** A token-level policy gradient inside each turn, using the critic's
  turn-level advantage as its reward.
- **Twenty Questions setup.** A small fine-tuned FLAN-T5 oracle answers; −1 per question, 0 for a
  correct guess; at most 20 questions.
- **Results.** ArCHer was about 100× more sample-efficient than on-policy methods. PPO needed
  "more than 100k samples" to reach an average return just above −17, and ArCHer "fewer than
  1000".
  - **Offline,** ArCHer scored −14.1, against −15.4 for filtered behaviour cloning and −16.8 for
    behaviour cloning.
- **Model size.** Most experiments used GPT-2-sized models, because of compute. The method
  scaled to 7B.

**Hook (our hypothesis; C2).**
- **Direct evidence on our task.** On Twenty Questions, trajectory-level on-policy policy
  gradient (PPO) is very sample-inefficient, and turn-level values are the fix.
- **ArCHer itself does not fit our hardware.** A trained off-policy critic means another model,
  or a value head, in a T4's memory, and a large code change.
- **We may not need to learn the values.** In our game they can largely be computed: the exact
  guess value, and the greedy prover's value ([16]).

#### [18] LMRL Gym: Benchmarks for Multi-Turn Reinforcement Learning with Language Models
- **Authors:** Marwa Abdulhai, Isadora White, Charlie Snell, Charles Sun, Joey Hong, Yuexiang
  Zhai, Kelvin Xu, Sergey Levine
- **Venue:** ICML 2025 (PMLR 267); arXiv 2023
- **Link:** https://arxiv.org/abs/2311.18232

**Summary.** LMRL-Gym offers 8 multi-turn language tasks with a shared toolkit.
- **Twenty Questions.** 158 objects in 17 categories. A fine-tuned model answers yes/no; −1 per
  turn, 0 for a correct guess, at most 20 questions.
- **Twenty Questions results** (normalized score):

  | Method | Score |
  |---|---|
  | Behaviour cloning | 57.1 |
  | Filtered behaviour cloning | 77.1 |
  | Monte Carlo returns | 87.1 |
  | ILQL | 82.9 |
  | Online PPO | 72.9 |
  | Online filtered behaviour cloning | 55.2 |
  | GPT-4 | 95.7 |

- **PPO's stability.** The authors observed PPO instabilities, where performance rose and then
  collapsed, mainly in the maze task.

**Hook (our hypothesis; C2, C7).**
- **Online PPO was not the strongest learner here.** On Twenty Questions, simple value-aware
  offline methods (Monte Carlo returns, ILQL) beat it.
- **Their reward is our arm B without the success term, per turn.** −1 per question is the move
  cost alone.
- **A cheap baseline for us: filter the policy's own fastest wins.** Fine-tuning on them is
  filtered behaviour cloning, also called expert iteration. It needs no new rollouts beyond E4's
  siblings. It also tests whether the policy's own samples hold learnable efficiency (Step 0b).

### Theme C: step size, LoRA and the KL anchor (C3, C4)

#### [19] LoRA Without Regret (technical blog post; not counted among the 34 papers)
- **Authors:** John Schulman and Thinking Machines Lab
- **Venue:** Thinking Machines Lab blog ("Connectionism"), 29 September 2025
- **Link:** https://thinkingmachines.ai/blog/lora/

**Summary.** The post compares LoRA with full fine-tuning (FullFT) across supervised learning and
RL.
- **The learning-rate rule.** The optimal learning rate for LoRA is consistently about 10× that
  of FullFT (a fitted ratio of 9.8), for both supervised learning and RL.
- **Parametrization.** It uses W' = W + (α/r)·BA with α = 32. With this 1/r scaling, the optimal
  rate barely depends on the rank, though rank 1 prefers a somewhat lower one.
- **RL needs little capacity.** For policy-gradient RL, LoRA "fully matches" FullFT, down to rank
  1 (Llama-3.1-8B on GSM8K and MATH; Qwen3-8B-Base on DeepMath).
  - **The argument.** Policy gradients deliver about O(1) bits of information per episode,
    against O(tokens) bits in supervised learning. So a tiny adapter has enough capacity.
- **Other advice.** LoRA is less tolerant of large batch sizes than FullFT (shown for supervised
  learning). Apply LoRA to all layers, especially the MLPs.

**Hook (our hypothesis; C3).**
- **Rank is not our bottleneck.** Rank 8 on every projection, including the MLPs, is more than
  RL needs.
- **Our learning rate is not obviously too small (our arithmetic).**
  - Our α/r is 16/8 = 2, against 32/8 = 4 in the post's setup at rank 8. Adam moves A and B by
    roughly the learning rate, so the change in W scales with (α/r)·lr. Our 2e-5 therefore
    corresponds to about 1e-5 in the post's parametrization.
  - The full fine-tuning RL recipes in this review use 1e-6 ([1], [3], [12]). Ten times that is
    1e-5.
  - So by this rule our rate is about right. That fits E4's finding that the step size alone
    cannot explain the flat curve (ρ₈'s upper bound is 0.32).
- **The O(1)-bits argument also explains C1 (our arithmetic).** A game won with probability 0.93
  carries at most H(0.93) ≈ 0.37 bits of outcome information, against 1 bit at p = 0.5. So 32
  games carry about 12 bits per update, against 32.

#### [20] Tina: Tiny Reasoning Models via LoRA
- **Authors:** Shangshang Wang, Julian Asilis, Ömer Faruk Akgül, Enes Burak Bilgin, Ollie Liu,
  Willie Neiswanger
- **Venue:** ICLR 2026 (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2504.15777

**Summary.** Tina applies LoRA during GRPO-style RL to a 1.5B model, DeepSeek-R1-Distill-Qwen-1.5B.
- **Results.** The resulting models match, and sometimes beat, fully fine-tuned RL models built on
  the same base. The best reaches 43.33% Pass@1 on AIME 2024, for an estimated $9 of compute
  (about 260× less).
- **The authors' hypothesis.** LoRA quickly adapts the model to the *structure* of reasoning that
  the RL reward favours, while largely preserving the base model's knowledge.

**Hook (our hypothesis; C3).**
- **LoRA and model size are not the problem in themselves.** LoRA GRPO on a 1.5B Qwen-family
  model learns, and cheaply.
- **What does differ is the outcome mix.** Tina's math problems give mixed outcomes, unlike our
  93% win rate.
- **The behaviour we need is structural.** "Guess only when one candidate remains", or "ask the
  question that splits the last two", is the kind of structure the authors expect LoRA to pick
  up quickly, once a signal rewards it.

#### [21] ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models
- **Authors:** Mingjie Liu, Shizhe Diao, Ximing Lu, Jian Hu, Xin Dong, Yejin Choi, Jan Kautz, Yi
  Dong
- **Venue:** NeurIPS 2025 (conference listing); arXiv 2025
- **Link:** https://arxiv.org/abs/2505.24864

**Summary.** ProRL trains a 1.5B model (Nemotron-Research-Reasoning-Qwen-1.5B) with RL for much
longer than usual.
- **Stability.** It addresses entropy collapse and instability with a KL penalty plus *periodic
  resets of the reference policy* to the current policy.
- **New strategies.** The authors argue that prolonged RL can find strategies the base model
  cannot reach even with extensive sampling.
- **Mixed by domain.** On some math benchmarks the reasoning capacity did not grow, while more
  complex tasks such as coding kept improving.

**Hook (our hypothesis; C4, C5).** The KL anchor is not today's brake.
- **The flat-curve report's estimate.** The penalty's push-back is about 1% of a mixed group's
  advantage.
- **It may bind once something else is fixed.** Once the policy moves (Steps 1–2), the anchor at
  β = 0.04 could become the limit.
- **The choice then.** Recent recipes either drop the KL term ([2], [3], [9], [12]) or keep it
  and re-anchor it periodically (this paper, and DeepSeekMath's iterative RL [1]).
- **Re-anchoring keeps the safety role.** It keeps the KL alarm that E4's learning-rate rule
  relies on, while letting the policy travel further than one fixed anchor allows.

### Theme D: warm start, exploration and entropy (C5)

#### [22] Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?
- **Authors:** Yang Yue, Zhiqi Chen, Rui Lu, Andrew Zhao, Zhaokai Wang, Yang Yue, Shiji Song, Gao
  Huang (the arXiv listing names Yang Yue twice)
- **Venue:** NeurIPS 2025 (oral)
- **Link:** https://arxiv.org/abs/2504.13837

**Summary.** The paper measures pass@k at large k, the share of problems a model solves at least
once in k samples, as a measure of what it can solve at all.
- **Pass@k.** RL-trained models beat their base models at small k (for example k = 1). The base
  models score higher at large k.
- **Coverage.** Coverage and perplexity analyses suggest the reasoning paths of the RL-trained
  models already exist in the base model's distribution.
- **The authors' reading.** RL with verifiable rewards mostly improves *sampling efficiency*: it
  makes good answers more likely, but does not add new reasoning ability. Distillation from a
  stronger model, by contrast, can add new knowledge.

**Hook (our hypothesis; C5).** This turns "is there headroom for RL?" into a question about the
start's own samples (Step 0b).
- **The check.** Per dev game, compare the best of E4's 8 siblings with their mean (8.80 moves).
- **If the best of 8 is near the greedy controller** (about 5 moves), efficient play is inside the
  start's distribution, and GRPO can sharpen toward it.
- **If all 8 waste questions,** GRPO has little to amplify, and the warm start is the lever
  (Step 5).
- **What E4 already shows.** Iteration 3's samples include play that resolves two candidates with
  the right question: 25.5% of the questions asked with two candidates left had non-zero EIG.
  That is partial evidence of headroom.

#### [23] Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs
- **Authors:** Kanishk Gandhi, Ayush Chakravarthy, Anikait Singh, Nathan Lile, Noah D. Goodman
- **Venue:** COLM 2025; arXiv 2025
- **Link:** https://arxiv.org/abs/2503.01307

**Summary.** The paper asks why some models improve under RL and others plateau.
- **Four behaviors matter:** verification, backtracking, subgoal setting and backward chaining.
- **The contrast.** Qwen-2.5-3B already shows these behaviors and improves under RL, while
  Llama-3.2-3B largely lacks them and plateaus.
- **Priming fixes it.** Priming Llama with synthetic examples that contain these behaviors,
  especially backtracking, lets it match Qwen's improvement. So does continued pretraining on
  data filtered to contain them.
- **Behavior over correctness.** *Containing* the behaviors mattered more than the priming
  examples' answers being correct.

**Hook (our hypothesis; C5).** RL amplifies behaviors the start already shows.
- **The behavior we want.** "With two candidates left, ask the question that splits them; guess
  only when one remains". The greedy-controller demonstrations always do this.
- **The hint start often does not.** E4 iteration 3: of 1,157 questions asked with two candidates
  left, 74.5% had zero EIG. It also made 67 guesses with two left, which won 43%.
- **The priming result suggests an SFT change.** An SFT set that over-samples endgame states
  (two or three candidates left), even inside imperfect games, may matter more than whole-game
  imitation.
- **Ownership and isolation.** That is an E3 change, shared by all arms, so isolation holds
  (Step 5). It would also shrink the headroom that H1 needs, which E3's headroom check would have
  to confirm.

#### [24] The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models
- **Authors:** Ganqu Cui, Yuchen Zhang, Jiacheng Chen, Lifan Yuan, Zhi Wang, Yuxin Zuo, et al.
  (16 authors)
- **Venue:** arXiv preprint, 2025
- **Link:** https://arxiv.org/abs/2505.22617

**Summary.**
- **An empirical law.** Without entropy intervention, performance R and policy entropy H follow
  R = −a·e^H + b. Performance is "bought" with entropy, and once entropy is used up, performance
  saturates.
- **Theory.** For softmax policies, the change in entropy is driven by the covariance between an
  action's log-probability and its change in logit. In policy gradient, that change is
  proportional to the advantage.
  - A likely action with a positive advantage *lowers* entropy.
  - A rare action with a positive advantage raises it.
  - The covariance is mostly positive in practice.
- **Two methods** restrain the few tokens with the highest covariance:
  - **Clip-Cov** detaches their gradients.
  - **KL-Cov** adds a KL penalty on them.
- **Results.** Both keep entropy higher and improve results. On Qwen2.5-32B, AIME 2024 rose from
  21.8 (GRPO) to 36.8 (KL-Cov).

**Hook (our hypothesis; C5).**
- **The mechanism at our start.** At 93% wins, most positive advantages fall on actions that are
  already likely: the start's habitual play, including its wasted questions. By this mechanism,
  that lowers entropy without improving play.
- **Our logs fit, weakly.** Entropy fell from 0.59 to 0.55 over E4's 80 updates.
- **What to watch.** If the step size is raised (Step 4), entropy collapse is the risk to watch.
- **Clip-Cov is not ruled out by our setup.** It works by detaching gradients, not through the
  clipped ratio, so it is compatible with our on-policy trainer if needed later.
- **Not a first lever.**

#### [25] SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training
- **Authors:** Tianzhe Chu, Yuexiang Zhai, Jihan Yang, Shengbang Tong, Saining Xie, Dale
  Schuurmans, et al. (9 authors)
- **Venue:** ICML 2025 (PMLR 267)
- **Link:** https://arxiv.org/abs/2501.17161

**Summary.** The paper compares supervised fine-tuning (SFT) and RL with outcome rewards. It uses
an arithmetic card game (GeneralPoints) and a real-world navigation task (V-IRL), each with
unseen rule and visual variants.
- **RL generalizes.** RL, especially with an outcome-based reward, generalizes to the unseen
  variants.
- **SFT memorizes.** SFT tends to memorize the training data and struggles out of distribution.
- **But SFT is still needed before RL.** It stabilizes the model's output format, which makes the
  RL training effective.

**Hook (our hypothesis; C5).**
- **Our SFT has done that job.** E3's SFT gives 99–100% valid actions, so the format role is
  done.
- **What we want from RL is transfer.** Better question choice on unseen rosters and on the
  abstract's 16 reserved animals.
- **What to avoid if E3 is revisited (Step 5).** This paper suggests not over-training SFT into
  memorized whole-game scripts. It also suggests the unseen-animal test is where an SFT-only
  policy and an RL policy should differ most.
- **The paper does not say how much SFT is too much.** That part is our inference.

### Theme E: information seeking and reward design (C6)

#### [26] Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping
- **Authors:** Andrew Y. Ng, Daishi Harada, Stuart Russell
- **Venue:** ICML 1999, pp. 278–287
- **Link:** https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html (bibliographic
  record)

**Summary.**
- **The problem.** Adding a "shaping" reward F to a task's reward can speed up learning, but it
  can also change which policy is optimal. A classic example is an agent that learns to ride in
  circles because it is paid for approaching the goal and never charged for moving away.
- **The result.** Shaping of the *potential-based* form, F(s, a, s') = γΦ(s') − Φ(s), leaves the
  optimal policy unchanged in every MDP. Without further knowledge of the MDP, it is the only form
  that guarantees this.
- **What a good potential is.** A good Φ is close to the optimal value function, and then shaping
  makes learning much easier.
- **The "bugs".** The paper shows that well-known shaping failures come from non-potential terms.

**Hook (our hypothesis; C6). This paper explains why arm I cannot separate from arm B as
designed.**

1. **Arm U is potential-based shaping, delivered at the end of the game.**
   - With Φ(s) = −λ·H(s)/H0 and γ = 1, the summed bonus telescopes to λ(H0 − H_end)/H0.
   - Siblings share the start state, so in a group advantage only H_end matters: a function of
     the final state alone.
   - At the hint start the final state is "fully resolved" in 93.9% of wins. So the bonus
     repeats the outcome, as the arm-separation report measured.
   - Arm I's discount (δ = 0.95) breaks the potential form only mildly. It adds a preference for
     early information, which correlates 0.65 with fewer moves.
2. **Per-move credit changes what a potential-based term does.** In a policy-gradient update with
   per-move reward-to-go, it becomes Φ(s_end) − Φ(s_t). The −Φ(s_t) part acts as a per-state
   baseline, which lowers variance when Φ is close to the value. So potential-based shaping can
   speed learning, but cannot change what is optimal.
3. **The summed EIG reward of iteration 1 is not potential-based.** E2 found that a stalling loss
   could score 1.70 under it, more than any win: the paper's "riding in circles" failure in small
   form.
4. **A consequence for H1 and H2.** Arm B's return already pays for what M measures: winning, and
   fewer moves.
   - A bonus that *changes* B's optimum moves it away from low M.
   - A bonus that does *not* change it can only change the speed of learning.
   - So "I beats B on M" (H1) can only come from learning dynamics within a fixed budget. H2's
     learning-curve area is its natural test.

   This sharpens, rather than replaces, README §5.2. The design implication: give arm I's
   information *per move*, so that it has a mechanism to speed learning (Step 2).

#### [27] Probing the Multi-turn Planning Capabilities of LLMs via 20 Question Games
- **Authors:** Yizhe Zhang, Jiarui Lu, Navdeep Jaitly
- **Venue:** ACL 2024; arXiv 2023 (first titled "The Entity-Deduction Arena")
- **Link:** https://arxiv.org/abs/2310.01468

**Summary.** The paper uses Twenty Questions to measure multi-turn planning and deduction.
- **Datasets.** "Things" and "Celebrities", with GPT-3.5 as the judge that answers.
- **Model comparison.** Strong models (GPT-4) beat human players. Weaker models fail by "early
  enumeration", "redundancy" and "inconsistency", and are drawn to an "absorbing state of
  repetition".
- **Training Vicuna.** The authors first used behaviour cloning on successful games, then PPO.
  - **The PPO reward.** S = 1 − 0.02·max(turns − 5, 0) for a win and 0 for a loss, given at the
    final turn.
  - **Results.** On Things, success rose only from 0.23 to 0.26 at 7B, and from 0.25 to 0.27 at
    13B. Those are small gains over the imitation start.

**Hook (our hypothesis; C1, C2, C5).** This is the closest earlier result to ours.
- **Same recipe.** Outcome RL from an imitation start, with a reward almost identical to our arm
  B: success, minus a per-turn cost beyond 5 turns.
- **Same outcome.** It barely moved play, and redundancy, which is our zero-EIG questions,
  persisted.
- **Our flat curve is not unusual.** It is the expected result of trajectory-level outcome RL on
  this task. That supports changing the signal (Steps 1–3) over tuning the step size.

#### [28] Uncertainty of Thoughts: Uncertainty-Aware Planning Enhances Information Seeking in Large Language Models (UoT)
- **Authors:** Zhiyuan Hu, Chumin Liu, Xidong Feng, Yilun Zhao, See-Kiong Ng, Anh Tuan Luu, et al.
  (9 authors)
- **Venue:** NeurIPS 2024
- **Link:** https://arxiv.org/abs/2402.03271

**Summary.** UoT is a training-free method for choosing questions. It combines three parts:
- an uncertainty-aware simulation of possible future answers and their likelihoods;
- rewards based on information gain;
- reward propagation through the simulated tree, to pick the question with the highest expected
  reward.

The authors focus on yes/no answers, where the uncertainty measures are well defined. Across
medical diagnosis, troubleshooting and Twenty Questions, UoT raised the task success rate by
38.1% on average over direct prompting, across several LLMs, and needed fewer questions.

**Hook (our hypothesis; C6).**
- **What made it work.** UoT's gains come from computing information *outside* the model, with
  explicit candidate sets and simulated answers, and from looking more than one question ahead.
- **We already do the first.** Our candidate hint moved belief tracking out of the model, and win
  rates jumped from 6% to 93%.
- **The second is what a per-move value adds.** The greedy prover's value ([16]) is such a
  lookahead. One-step EIG is 0 for a wasted question, but a lookahead also tells *which* of
  several useful questions leads to the shortest game.

#### [29] Learning to Ask Informative Questions: Enhancing LLMs with Preference Optimization and Expected Information Gain
- **Authors:** Davide Mazzaccara, Alberto Testoni, Raffaella Bernardi
- **Venue:** Findings of EMNLP 2024
- **Link:** https://aclanthology.org/2024.findings-emnlp.291/ (arXiv: https://arxiv.org/abs/2406.17453)

**Summary.** The paper improves the questions of Llama-2-chat-7B in Twenty Questions, without
outside annotation.
- **Scoring questions.** The model samples several questions per turn. Each question's EIG over
  the candidate set is computed from yes/no answers the same model gives for each candidate.
- **Preference pairs.** Questions with EIG = 1 (an even split) are paired against questions with
  EIG < 0.8, giving 55,000 pairs, and the model is trained with DPO (LoRA).
- **Results.** On three datasets, mean EIG of the questions in successful dialogues rose (for
  example 0.29 → 0.40 on Things), success rose (for example 51.1% → 61.1% on Things), and the
  average number of questions fell (7.5 → 5.2 on Things). Gains carried over to other domains.
- **A failure mode it reduced.** After a "no" answer, the zero-shot model often asks
  zero-information "confirmation" questions. DPO reduced this.

**Hook (our hypothesis; C2, C5, C6).** This is the per-question credit assignment that
trajectory-level GRPO lacks.
- **Pairs are free for us.** Our environment gives exact EIG for every legal question at every
  state.
  - **The pairs.** The splitting question against a zero-EIG question, at the policy's own
    visited states, especially with two candidates left.
  - **The cost.** They cost CPU time only.
- **Their failure mode is our start's.** Zero-EIG questions after a negative answer are what our
  start does.
- **Iteration 1 already set this direction aside.** It retired a DPO notebook. Revisiting it has
  two uses:
  - **A shared warm start** for all arms (Step 5). This keeps isolation, but may use up the
    headroom H1 needs, so E3's headroom check must confirm it.
  - **A per-move auxiliary loss** alongside GRPO. This is a larger design change.

#### [30] BED-LLM: Intelligent Information Gathering with LLMs and Bayesian Experimental Design
- **Authors:** Deepro Choudhury, Sinead Williamson, Adam Goliński, Ning Miao, Freddie Bickford
  Smith, Michael Kirchhof, Yizhe Zhang, Tom Rainforth
- **Venue:** ICLR 2026; arXiv 2025
- **Link:** https://arxiv.org/abs/2508.21184

**Summary.** BED-LLM applies sequential Bayesian experimental design to LLMs.
- **Beliefs.** It keeps a pool of hypotheses: candidates are sampled from the LLM, and any that
  contradict the conversation so far are rejected.
- **Choosing a question.** It samples candidate questions, estimates each question's EIG by
  Monte Carlo over the hypothesis pool, asks the best one, and updates.
- **What matters.** The model formulation, the belief update and the EIG estimator all matter.
- **The diagnosis.** In-context belief updating by the LLM alone fails to fully take in the
  conversation history.
- **Results.** On Twenty Questions (animals, celebrities, things), BED-LLM raised success by
  37.4 percentage points on average over direct prompting.

**Hook (our hypothesis; C5, C6).**
- **We saw the same failure.** The hint-free start "asked good questions but ignored the answers"
  and won 6%. BED-LLM's diagnosis explains why the candidate hint worked: it does the belief
  update for the model.
- **It also bounds what the hint leaves for RL.** The remaining problem is purely *question
  choice*, which an external EIG maximizer solves.
- **So the room for improvement is narrow.** RL must close the gap between the start (8.8 moves)
  and an EIG maximizer (the greedy controller, 5.03 moves). That gap lives mostly in the endgame.

#### [31] Amortising Bayesian Experimental Design for Sequential Information Gathering in LLMs (ASIG)
- **Authors:** Jakob Hartmann, James Harvey, Jhonathan Navott, Erik Y. Wang, Luckeciano C. Melo,
  Flaviu Cipcigan, Cheng Zhang, Alessandro Abate
- **Venue:** FoGen 2026, an ICML 2026 workshop (non-archival); arXiv, July 2026
- **Link:** https://arxiv.org/abs/2607.03426

**Summary.** ASIG trains the question-asking itself, instead of running Bayesian experimental
design at test time.
- **Setting.** Qwen2.5-7B and 14B-Instruct proposers are trained with LoRA and multi-turn GRPO on
  Twenty Questions, with Qwen2.5-72B-Instruct as the answering oracle. There are 1,000 training
  entities in 20 categories.
- **The reward.** It combines:
  - an EIG term, computed for the first question of the rollout only and scaled to [0, 1];
  - a discounted outcome term, with a per-question penalty and a large reward for a correct
    guess.
- **A curriculum.** Training starts with the EIG weight at 0 and introduces it later.
- **Results.** ASIG more than doubles the 7B base model's success rate, at over 25× lower cost
  than running BED-LLM.
- **What is not tested.** The authors list separating the effects of the EIG and outcome rewards
  as future work.

**Hook (our hypothesis; C6).** This is the closest current work to our project: GRPO, LoRA, an EIG
reward and Twenty Questions. Two of its choices bear on us:
- **The EIG reward is tied to a specific question,** not summed over the game. That is per-move
  credit by construction.
- **Outcome first, information later.** It starts outcome-only and phases information in.

It reports no ablation of EIG against outcome-only, which is exactly our I-against-B question. So
our project can add that evidence, if the arms can be made to differ (Steps 0c, 2). Its base model
also starts weak, in the high-variance regime where GRPO has signal, unlike our 93% start.

#### [32] Training a Generally Curious Agent (PAPRIKA)
- **Authors:** Fahim Tajwar, Yiding Jiang, Abitha Thankaraj, Sumaita Sadia Rahman, J Zico Kolter,
  Jeff Schneider, Ruslan Salakhutdinov
- **Venue:** ICML 2025
- **Link:** https://arxiv.org/abs/2502.17543

**Summary.** PAPRIKA fine-tunes LLMs on synthetic interaction tasks that need information
gathering: 10 task groups, including Twenty Questions (1,499 training and 367 test tasks, at most
20 turns).
- **Learning from its own play.**
  1. The model plays each task several times.
  2. The best trajectory is paired with a random worse one.
  3. The model is trained with SFT on the winners, then with RPO (a DPO loss plus an SFT loss,
     α = 1).
- **A curriculum.** Tasks are chosen by their *learning potential*: the coefficient of variation
  of rewards across sampled trajectories (ν = σ/R). In Twenty Questions, the number of turns
  stands in for the reward, with a failure counted as the turn limit. A UCB bandit picks among
  task groups.
- **Result.** The trained models transfer their decision-making to entirely unseen tasks without
  further training.

**Hook (our hypothesis; C1, C5).**
- **PAPRIKA's learning potential for Twenty Questions is almost our metric M.** M counts turns,
  and a failure counts as 21 for us.
- **A ready-made score for our games (Step 0a).** The coefficient of variation of M across E4's 8
  siblings per game scores each game's learning potential.
- **Offline preference training sidesteps zero-variance groups.** Ranking a group's games by M
  gives a pair even in all-won groups, which is where efficiency differences live.
- **The cost of that alternative.** It is a learning signal *for efficiency* that does not depend
  on losses, but it changes the training method from GRPO. That is a scope change.

#### [33] Spurious Rewards: Rethinking Training Signals in RLVR
- **Authors:** Rulin Shao, Shuyue Stella Li, Rui Xin, Scott Geng, Yiping Wang, Sewoong Oh, et al.
  (14 authors)
- **Venue:** ICML 2026 (PMLR 306); arXiv 2025
- **Link:** https://arxiv.org/abs/2506.10947

**Summary.**
- **The finding.** On Qwen2.5-Math-7B, rewards that are random or even wrong raised MATH-500
  accuracy by up to 21.4 points (random), against 29.1 for the true reward.
- **The mechanism.** The authors trace it to a bias in GRPO's *clipping* term. With uninformative
  rewards, clipping still favours behaviours the model already prefers, such as "code reasoning",
  which rose from 65% to over 90%.
- **When the bias disappears.**
  - The bias exists only when the probability ratio can leave the clip range.
  - When the rollout batch is reduced so that only one gradient update is made per rollout, the
    ratio is exactly 1 and clipping is removed by construction.
  - Without clipping, random rewards "fail to yield consistent performance".
- **Other model families.** The same rewards generally fail to help Llama or OLMo models.
- **Advice.** Use spurious-reward baselines as controls, and validate across model families.

**Hook (our hypothesis; C6, C7).**
- **Arm S exists because of this paper** (README §5.2).
- **The mechanism cannot run in our trainer.** We make one update per generation batch
  (`num_iterations = 1`), so the ratio is exactly 1.
- **What S still tests.** S remains a fair control for "extra reward variation". But we should
  not expect the paper's effect, and E5's equal gains for I and S (−0.45 moves each, one seed) are
  better read as seed noise. The arm-separation report says the same.
- **A limit on our claims.** The advice to test other model families stands: our study is
  Qwen2.5-only.

### Theme F: evaluation with few runs (C7)

#### [34] Deep Reinforcement Learning at the Edge of the Statistical Precipice
- **Authors:** Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron Courville, Marc G.
  Bellemare
- **Venue:** NeurIPS 2021
- **Link:** https://arxiv.org/abs/2108.13264

**Summary.** The paper shows that deep-RL results reported from a few runs are often unreliable,
and that point estimates hide large uncertainty. It recommends:
- **Interval estimates.** Stratified bootstrap confidence intervals: resample runs within each
  task.
- **Performance profiles.** The full distribution of scores, not just a mean.
- **The interquartile mean (IQM).** The mean of the middle 50% of runs. It is robust to outliers,
  but more efficient than the median.
- **A library.** It released the `rliable` library.

**Hook (our hypothesis; C7).**
- **E8 decides how the main runs are compared.** README §6 already notes that a sign-flip test
  over 3 seeds cannot reach p < 0.05.
- **IQM and a stratified bootstrap fit our structure.** Resample games within seeds, and report
  per-seed curves.
- **Pre-registered comparisons prevent misreads.** The kind of misreading the flat-curve report
  found (E4's setback-and-recovery read as learning) is what pre-registered comparisons with
  intervals guard against.

#### [35] A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility
- **Authors:** Andreas Hochlehnert, Hardik Bhatnagar, Vishaal Udandarao, Samuel Albanie, Ameya
  Prabhu, Matthias Bethge
- **Venue:** COLM 2025
- **Link:** https://arxiv.org/abs/2504.07086

**Summary.** The authors re-evaluated recent RL-trained 1.5B reasoning models under one
standardized framework.
- **Results did not hold up.** Reported gains dropped substantially, and many improvements fell
  entirely inside the variance range of the base model (DeepSeek-R1-Distill 1.5B).
- **Why.** Results on small benchmarks are highly sensitive to seeds, decoding settings and
  hardware.
- **Advice.** Use multi-seed evaluation protocols. The authors release their code, prompts and
  outputs.

**Hook (our hypothesis; C7).**
- **Our comparisons are in the same small-model regime.** 1.5B, one seed per arm, 200 dev games.
- **E5's arm differences sit at the detection limit.** I and S were −0.45 moves, B was 0.00, and
  the detection limit is about 0.4 moves. This paper says differences of that size routinely
  vanish across seeds.
- **E8 should therefore measure the start's own spread first.** Several sampling seeds, before
  any arm difference is read.

## 4. Recommended actionable steps

The steps are ordered by value against cost. Each names:
- the papers it draws on;
- the `shared.json` key and its owner notebook;
- the re-runs that the decision tree implies (`notebooks/experiments/README.md`, "When a notebook
  finds a problem").

These are options for the team. Every prediction below is ours, and needs the check named with
it.

### What the literature agrees on

Four points recur across the papers:
1. **Groups with one outcome teach nothing, and training should be steered toward the frontier**
   where outcomes vary ([3]–[7], [14], [32]).
2. **Multi-turn agents learn much better with per-turn credit than with one trajectory-level
   advantage** ([1], [11]–[13], [15]–[18]). This holds most clearly when per-turn rewards are
   *kept* per turn, not merged into the return ([12], [13]).
3. **GRPO sharpens what the start already samples** ([1], [22], [23]). The start must contain the
   behavior we want.
4. **On Twenty Questions specifically, outcome-only RL from an imitation start barely moves play**
   ([17], [18], [27]). Our flat curve matches the literature.

### Step 0: CPU checks on data we already have (no GPU; a few hours)

These decide which of Steps 1–5 can work. They use E4's saved sibling samples (8 per dev game,
200 games) and, for 0d, E4's per-turn log.

- **0a. Learnability map** ([4], [5], [32]).
  - **Compute:** per dev game, the win rate p̂ and the coefficient of variation of M over its 8
    siblings. Count the games with 0 < p̂ < 1, and the spread of M within all-won games.
  - **Decides:** whether selecting games (Step 1a) can raise the share of mixed groups, or whether
    the difficulty itself must change (Step 3).
- **0b. Headroom inside the start's own samples** ([1], [18], [22]).
  - **Compute:** per dev game, the best-of-8 M against the mean M (8.80).
  - **Decides:** whether GRPO has efficient play to sharpen toward (go to Steps 1–2), or whether
    the warm start is the lever (Step 5).
- **0c. An expected-outcome return** (our proposal, built on [8], [13], [15], [16], [26]).
  - **The facts it rests on.** Targets are uniform and answers exact, so a guess among |C|
    remaining candidates wins with probability exactly 1/|C|. Which of two candidates was right
    is luck the policy cannot learn.
  - **The proposal.** Replace the sampled win/loss of the final guess by its expectation:
    (1/|C|)·R_win + (1 − 1/|C|)·R_loss. A guess of a candidate already ruled out has win
    probability 0, which is also exact.
  - **Why it is safe.** By the tower property, this leaves every arm's expected return, and so
    every optimum, unchanged. It only removes variance.
  - **What it fixes.** A lucky two-candidate guess no longer looks better than careful play. Today
    it does: it wins with fewer moves.
  - **Compute:** H_end is recoverable from arm U's stored term (H_end = H0·(1 − U/λ)), so this can
    be checked now. Measure:
    - the share of groups with real spread;
    - how much of today's mixed-group advantage is coin-flip luck;
    - the cosine of I against B under the new return.
  - **The hypothesis to test.** A large part of E4's gradient noise (ρ₁ = 0.112 for mixed groups)
    is this luck. Pushing up whichever guess happened to be right is noise, by construction.
- **0d. Anchor-state census** ([11]).
  - **Compute:** from E4's per-turn log `sample_turns.jsonl` (check first that the run's Drive zip
    holds it; the per-game `siblings.jsonl` does not store moves), how often siblings share a
    state, especially "two candidates left". Then compute GiGPO-style step advantages, and their
    cosine between arms I and B.
  - **Decides:** whether per-move credit is cheap (states recur) or needs Monte Carlo values
    ([15]).
- **Record:** a findings doc. No setting changes yet (decision tree steps 1–2: record, then
  diagnose).

### Step 1: raise the signal of each update without changing the task (C1)

- **What.** Train only on informative groups. There are two variants:
  - **1a. Static pre-screen** ([4], [7], [32]). Play 4 games per training game once with the warm
    start, and keep the games with mixed outcomes or a large spread of M. It costs about 80
    minutes on a T4 (our estimate). Every arm trains on the same selected games, so isolation
    holds.
  - **1b. Online filtering** ([3], [5], [6], [14]). Use dynamic sampling (drop groups with one
    outcome and refill), or PODS (play 8, keep the 2 best and 2 worst). Apply the same rule in
    every arm.
- **Expected effect (our arithmetic from E4's estimates; wide interval).** About 8 mixed groups per
  update gives ρ ≈ 0.5, against 0.13 now. The cost is about 2× time per update for 1b, against
  about 5× for the same signal from 40 unfiltered groups ([3], [10]).
- **Caveat.** Filtering removes the all-won groups, where arm I's bonus differs from arm B's. Do
  it together with Step 2, or the arms may become even more alike.
- **Owner and re-runs.**
  - **1a** changes the training-game list (`data.*`, all notebooks). The selection can be fixed
    once from the warm start, so E1, E2 and E7 could be argued unaffected.
  - **1b** is new trainer code: E4 (audit, new rule, then the gradient check re-measures ρ₈), then
    E1 (time per update), E5, E6 and E8.

### Step 2: give credit per move (C2 and C6)

The literature's most consistent recommendation for multi-turn agents ([1], [11]–[13], [15]–[17]).
Options, from cheapest to most expensive:
1. **The expected-outcome return** (Step 0c). This changes the return in all arms, with no new
   rollouts, and leaves the objective unchanged.
2. **Anchor-state step advantages** (GiGPO [11]). No new rollouts. A = A_episode + ω·A_step.
3. **Per-move rewards with reward-to-go** ([1], [12], [13], [16]). The per-move quantity can be
   ΔH, EIG, Δ(1/|C|) (IGPO with exact beliefs), or the greedy prover's progress. For arm I this is
   the version where information acts on the move that produced it, and where it can speed
   learning ([26]).
4. **Monte Carlo values from intermediate states** ([15]). Needs extra short rollouts.

**What it needs, and who owns it.**
- **Code:** per-token advantages in `GameGRPOTrainer`. The completion mask already isolates each
  move's action tokens.
- **Owner and re-runs:** advantage and loss code → E4 audits it (invariants, then the gradient
  check), then E5, E6 and E8. Options 3 and 4 also change `reward.*` → E2 first (exploit checks),
  as the decision tree's reward path requires.
- **Hypotheses to restate.** Under [26], a per-move information term that is potential-based
  tests learning speed (H2) more directly than final M (H1). The team should decide which claim
  the main runs make before the arms are fixed.

### Step 3: move the start toward a 50% win rate (C1, C5, C6)

- **What** ([4], [5], [14], [32]). Make wasted questions cost wins, so that outcome, efficiency
  and information line up. Options:
  - **A tighter move limit.** The greedy controller wins every dev game within 8 moves, and the
    start averages 8.8.
  - **32 candidates.** The abstract allowed 16 or 32.
  - **A partial hint.** For example, the *number* of remaining candidates without their IDs.
    Untested.
- **Expected effect (our arithmetic).** At p = 0.5, about 87.5% of groups of 4 are mixed, against
  25% at p = 0.93 ([4]). The room to improve, p(1−p), is about 4× larger ([5]).
- **Costs.** It changes the task, and with it H1's success@20 framing. It is the most expensive
  option.
- **Owner and re-runs.** `data.*` or `environment.*` (design decision) → E1, then E2–E8, as in the
  decision tree's "design change" and "32 candidates" paths.
- **Cheap check first:** Step 0a, and a short sibling sample under the new limit.

### Step 4: step size and KL, only together with Steps 1–2 (C3, C4)

- **What** ([2], [3], [10], [19], [20], [21]).
  - Write E4's new pre-registered learning-rate rule: a short sweep, for example 2e-5, 5e-5 and
    1e-4, with its KL and entropy checks. Entropy is the collapse risk to watch at a larger step
    ([24]).
  - Add β ∈ {0.04, 0.01, 0} as an option. Many recent recipes use β = 0 ([2], [3], [9], [12]).
    Use reference resets ([1], [21]) if the KL anchor starts to bind.
- **Why only with Steps 1–2.**
  - By the LoRA rule of [19], our rate is already about right.
  - E4's ρ₈ upper bound (0.32) rules out step size as the only cause.
  - With low agreement, a larger step mostly adds drift ([10]).
- **Owner and re-runs.** `grpo.learning_rate` and `grpo.beta` → E4 → E5, E6 and E8. A change of β
  also re-runs E1 (the reference pass).

### Step 5: a warm start that contains the endgame behavior (C5)

- **When.** If Step 0b shows little headroom inside the start's samples ([22], [23]).
- **What.**
  - **An SFT set that over-samples endgame states** (two or three candidates left) with the
    splitting question ([23]).
  - **Or DPO on exact-EIG pairs** at the policy's own visited states, as a shared start ([29]).
    This revisits the retired DPO notebook.
  - **A prompt option:** show the rows of the remaining candidates when four or fewer remain.
    These rows are public, derived from the answers, and short at that point. This makes the
    splitting attribute visible, following the external-belief findings of [28] and [30]. It
    lengthens the context, so E1 must re-check memory.
- **Costs.** It may use up H1's headroom, so E3's headroom check must still pass ([25]).
- **Owner and re-runs.**
  - `sft.start` and E3's artifacts → E4–E8.
  - A prompt change is a design decision → E1, E3–E8.

### Step 6: measure what the steps are meant to change (C7)

- **Add endgame measures to E5 and E6's dev evaluation:**
  - the share of zero-EIG questions with two candidates left;
  - the share of guesses made with two candidates left.

  Probe EIG uses early-game states (depth 0–4) and cannot see late-game change (flat-curve
  report).
- **Plot RAGEN's early warnings in E6** ([14]): the reward spread, entropy and gradient norm.
- **Report IQM and a stratified bootstrap over games within seeds,** and measure the start's own
  seed spread first: E8 ([34], [35]).
- **Keep arm S,** but read it knowing that the clipping mechanism of [33] cannot run on-policy.

### What the literature does not support

- **Raising the LoRA rank.** Rank 1 suffices for RL ([19]).
- **Per-group reward scaling.** It up-weights near-constant groups ([2]); our arm-separation check
  found ρ₈ falls to 0.05 under it.
- **G = 8 alone.** It does not separate the arms (arm-separation report §5). Sampling more games
  but training on fewer ([6]) gets its benefit for the signal more cheaply.
- **Clip-higher or other clipping changes.** Clipping is inactive in our on-policy trainer ([3],
  [33]).
- **A larger learning rate alone.** See Step 4.

### What the literature does not settle

- **Whether per-move credit separates arms I and B in our game.** Every per-turn result here
  compares against outcome-only training, not against a speed-aware arm like B. Steps 0c and 0d
  are the first checks.
- **Whether an information bonus helps beyond a speed reward at all.** ASIG ([31]) leaves this
  untested, and [26] says it can only act through learning speed. Our project would add the
  evidence.
- **How much the transfer caveats matter.** Most results use larger models, full fine-tuning,
  single-turn reasoning, or two-turn tasks.

## 5. References

[1] Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., et al. (2024). DeepSeekMath: Pushing the
Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300.
https://arxiv.org/abs/2402.03300

[2] Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., and Lin, M. (2025).
Understanding R1-Zero-Like Training: A Critical Perspective. arXiv:2503.20783.
https://arxiv.org/abs/2503.20783

[3] Yu, Q., Zhang, Z., Zhu, R., Yuan, Y., Zuo, X., Yue, Y., et al. (2025). DAPO: An Open-Source LLM
Reinforcement Learning System at Scale. NeurIPS 2025. arXiv:2503.14476.
https://arxiv.org/abs/2503.14476

[4] Foster, T., Sims, A., Forkel, J., Fellows, M., and Foerster, J. (2025). Learning to Reason at
the Frontier of Learnability (LILO). NeurIPS 2025. arXiv:2502.12272.
https://arxiv.org/abs/2502.12272

[5] Bae, S., Hong, J., Lee, M. Y., Kim, H., Nam, J., and Kwak, D. (2026). Online Difficulty
Filtering for Reasoning Oriented Reinforcement Learning. EACL 2026. arXiv:2504.03380.
https://arxiv.org/abs/2504.03380

[6] Xu, Y. E., Savani, Y., Fang, F., and Kolter, J. Z. (2026). Not All Rollouts are Useful:
Down-Sampling Rollouts in LLM Reinforcement Learning. Transactions on Machine Learning Research.
arXiv:2504.13818. https://arxiv.org/abs/2504.13818

[7] Zheng, H., Zhou, Y., Bartoldson, B. R., Kailkhura, B., Lai, F., Zhao, J., and Chen, B. (2025).
Act Only When It Pays: Efficient Reinforcement Learning for LLM Reasoning via Selective Rollouts.
NeurIPS 2025. arXiv:2506.02177. https://arxiv.org/abs/2506.02177

[8] Zhu, X., Xia, M., Wei, Z., Chen, W.-L., Chen, D., and Meng, Y. (2025). The Surprising
Effectiveness of Negative Reinforcement in LLM Reasoning. NeurIPS 2025. arXiv:2506.01347.
https://arxiv.org/abs/2506.01347

[9] Yan, J., Li, Y., Hu, Z., Wang, Z., Cui, G., Qu, X., et al. (2025). Learning to Reason under
Off-Policy Guidance (LUFFY). NeurIPS 2025. arXiv:2504.14945. https://arxiv.org/abs/2504.14945

[10] McCandlish, S., Kaplan, J., Amodei, D., and OpenAI Dota Team (2018). An Empirical Model of
Large-Batch Training. arXiv:1812.06162. https://arxiv.org/abs/1812.06162

[11] Feng, L., Xue, Z., Liu, T., and An, B. (2025). Group-in-Group Policy Optimization for LLM Agent
Training. NeurIPS 2025. arXiv:2505.10978. https://arxiv.org/abs/2505.10978

[12] Zeng, S., Wei, Q., Brown, W., Frunza, O., Nevmyvaka, Y., and Hong, M. (2025). Reinforcing
Multi-Turn Reasoning in LLM Agents via Turn-Level Credit Assignment. arXiv:2505.11821 (later
versions: "…via Turn-Level Reward Design", Wei, Q., Zeng, S., et al.).
https://arxiv.org/abs/2505.11821

[13] Wang, G., Dai, S., Ye, G., Gan, Z., Yao, W., Deng, Y., Wu, X., and Ying, Z. (2025). Information
Gain-based Policy Optimization: A Simple and Effective Approach for Multi-Turn LLM Agents. ICLR 2026.
arXiv:2510.14967. https://arxiv.org/abs/2510.14967

[14] Wang, Z., Wang, K., Wang, Q., Zhang, P., Li, L., Yang, Z., et al. (2025). RAGEN: Understanding
Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning. arXiv:2504.20073.
https://arxiv.org/abs/2504.20073

[15] Kazemnejad, A., Aghajohari, M., Portelance, E., Sordoni, A., Reddy, S., Courville, A., and
Le Roux, N. (2025). VinePPO: Refining Credit Assignment in RL Training of LLMs. ICML 2025.
arXiv:2410.01679. https://arxiv.org/abs/2410.01679

[16] Setlur, A., Nagpal, C., Fisch, A., Geng, X., Eisenstein, J., Agarwal, R., et al. (2025).
Rewarding Progress: Scaling Automated Process Verifiers for LLM Reasoning. ICLR 2025.
arXiv:2410.08146. https://arxiv.org/abs/2410.08146

[17] Zhou, Y., Zanette, A., Pan, J., Levine, S., and Kumar, A. (2024). ArCHer: Training Language
Model Agents via Hierarchical Multi-Turn RL. ICML 2024, PMLR 235. arXiv:2402.19446.
https://arxiv.org/abs/2402.19446

[18] Abdulhai, M., White, I., Snell, C., Sun, C., Hong, J., Zhai, Y., Xu, K., and Levine, S. (2025).
LMRL Gym: Benchmarks for Multi-Turn Reinforcement Learning with Language Models. ICML 2025, PMLR 267.
arXiv:2311.18232. https://arxiv.org/abs/2311.18232

[19] Schulman, J., and Thinking Machines Lab (2025). LoRA Without Regret. Thinking Machines Lab:
Connectionism (blog), 29 September 2025. https://thinkingmachines.ai/blog/lora/ (technical blog
post; not counted among the papers)

[20] Wang, S., Asilis, J., Akgül, Ö. F., Bilgin, E. B., Liu, O., and Neiswanger, W. (2025). Tina:
Tiny Reasoning Models via LoRA. ICLR 2026. arXiv:2504.15777. https://arxiv.org/abs/2504.15777

[21] Liu, M., Diao, S., Lu, X., Hu, J., Dong, X., Choi, Y., Kautz, J., and Dong, Y. (2025). ProRL:
Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models. NeurIPS 2025.
arXiv:2505.24864. https://arxiv.org/abs/2505.24864

[22] Yue, Y., Chen, Z., Lu, R., Zhao, A., Wang, Z., Yue, Y., Song, S., and Huang, G. (2025). Does
Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?
NeurIPS 2025 (oral). arXiv:2504.13837. https://arxiv.org/abs/2504.13837

[23] Gandhi, K., Chakravarthy, A., Singh, A., Lile, N., and Goodman, N. D. (2025). Cognitive
Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs. COLM 2025.
arXiv:2503.01307. https://arxiv.org/abs/2503.01307

[24] Cui, G., Zhang, Y., Chen, J., Yuan, L., Wang, Z., Zuo, Y., et al. (2025). The Entropy Mechanism
of Reinforcement Learning for Reasoning Language Models. arXiv:2505.22617.
https://arxiv.org/abs/2505.22617

[25] Chu, T., Zhai, Y., Yang, J., Tong, S., Xie, S., Schuurmans, D., et al. (2025). SFT Memorizes,
RL Generalizes: A Comparative Study of Foundation Model Post-training. ICML 2025, PMLR 267.
arXiv:2501.17161. https://arxiv.org/abs/2501.17161

[26] Ng, A. Y., Harada, D., and Russell, S. (1999). Policy Invariance Under Reward Transformations:
Theory and Application to Reward Shaping. In Proceedings of the 16th International Conference on
Machine Learning (ICML 1999), pp. 278–287. Morgan Kaufmann.
https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html

[27] Zhang, Y., Lu, J., and Jaitly, N. (2024). Probing the Multi-turn Planning Capabilities of LLMs
via 20 Question Games. ACL 2024. arXiv:2310.01468. https://arxiv.org/abs/2310.01468

[28] Hu, Z., Liu, C., Feng, X., Zhao, Y., Ng, S.-K., Luu, A. T., et al. (2024). Uncertainty of
Thoughts: Uncertainty-Aware Planning Enhances Information Seeking in Large Language Models.
NeurIPS 2024. arXiv:2402.03271. https://arxiv.org/abs/2402.03271

[29] Mazzaccara, D., Testoni, A., and Bernardi, R. (2024). Learning to Ask Informative Questions:
Enhancing LLMs with Preference Optimization and Expected Information Gain. Findings of EMNLP 2024.
https://aclanthology.org/2024.findings-emnlp.291/ (arXiv:2406.17453)

[30] Choudhury, D., Williamson, S., Goliński, A., Miao, N., Bickford Smith, F., Kirchhof, M., Zhang,
Y., and Rainforth, T. (2026). BED-LLM: Intelligent Information Gathering with LLMs and Bayesian
Experimental Design. ICLR 2026. arXiv:2508.21184. https://arxiv.org/abs/2508.21184

[31] Hartmann, J., Harvey, J., Navott, J., Wang, E. Y., Melo, L. C., Cipcigan, F., Zhang, C., and
Abate, A. (2026). Amortising Bayesian Experimental Design for Sequential Information Gathering in
LLMs. FoGen 2026 workshop at ICML 2026 (non-archival). arXiv:2607.03426.
https://arxiv.org/abs/2607.03426

[32] Tajwar, F., Jiang, Y., Thankaraj, A., Rahman, S. S., Kolter, J. Z., Schneider, J., and
Salakhutdinov, R. (2025). Training a Generally Curious Agent. ICML 2025. arXiv:2502.17543.
https://arxiv.org/abs/2502.17543

[33] Shao, R., Li, S. S., Xin, R., Geng, S., Wang, Y., Oh, S., et al. (2025). Spurious Rewards:
Rethinking Training Signals in RLVR. ICML 2026, PMLR 306. arXiv:2506.10947.
https://arxiv.org/abs/2506.10947

[34] Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., and Bellemare, M. G. (2021). Deep
Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021. arXiv:2108.13264.
https://arxiv.org/abs/2108.13264

[35] Hochlehnert, A., Bhatnagar, H., Udandarao, V., Albanie, S., Prabhu, A., and Bethge, M. (2025).
A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility.
COLM 2025. arXiv:2504.07086. https://arxiv.org/abs/2504.07086

## Project sources quoted

- `docs/findings-2026-12-13-flat-curve.md`: the flat curve, causes (a)–(d), and the
  endgame and entropy numbers.
- `docs/findings-2026-12-13-arm-separation.md`: I against B, group scaling, λ, and arm Q.
- `results/experiments/iteration-3-memory-and-curve/E4-20261214T025334Z-82bfe64-pilot/`:
  - `decision.md`: ρ₈, B_noise, ρ₁ by group type, timing;
  - `play_by_candidates_left.csv`: 1,157 questions with two candidates left (74.5% zero
    EIG), and 67 guesses that won 43%.
- `notebooks/experiments/README.md`: arms, hypotheses, controller baselines, and the decision tree.
- `configs/experiments/shared.json` and `src/rl_pipeline/train.py`: the settings, including
  `num_iterations = 1`.
