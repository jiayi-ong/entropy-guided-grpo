"""Greedy rollouts of an untrained base model, and per-game summaries of any rollouts.

This measures the starting point before GRPO: the same public prompt, parser, environment
rules, and token protocol as training (rl_pipeline.rollout.play_games), but with greedy
decoding so a rerun reproduces the same games. It is a pre-training baseline, not the
final evaluation protocol, which the evaluation owner defines.
"""

from collections import Counter
from pathlib import Path
from typing import Any

from contracts import GameSpec, Predicate, Trajectory
from integration.artifacts import append_json
from parser.base import QuestionParser
from reward_design.rewards import EIGReward, TaskReward
from rl_pipeline.models import PolicyBackend
from rl_pipeline.rollout import check_token_limits, play_games

# Environment feedback strings that mean "the question was executed and answered".
ANSWERED = {"yes", "no"}


def load_base_policy(
    model_name: str, revision: str, *, device: str, dtype: Any
) -> tuple[Any, Any, str]:
    """Load a pretrained causal LM without any adapter.

    Args:
        model_name: Hugging Face model repository.
        revision: Branch, tag, or commit to resolve to an exact commit.
        device: Device to load the model on, such as "cpu".
        dtype: Torch dtype of the model weights.

    Returns:
        The model in eval mode, its tokenizer (left padding, as the rollout code expects),
        and the resolved commit hash of the model repository, for the run record.

    Raises:
        AssertionError: If no commit can be resolved or the tokenizer has no pad token.
    """
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved = HfApi().model_info(model_name, revision=revision).sha
    assert resolved, f"Could not resolve a commit for {model_name}@{revision}."
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=resolved)
    assert tokenizer.pad_token_id is not None, "Tokenizer has no pad token; choose one explicitly."
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=resolved, dtype=dtype, device_map=device
    )
    model.eval()
    return model, tokenizer, resolved


def run_rollouts(
    games: list[GameSpec],
    policy: PolicyBackend,
    parser: QuestionParser,
    tokenizer: Any,
    *,
    label: str,
    out_dir: Path,
    batch_size: int,
    max_action_tokens: int,
    max_context_tokens: int,
    max_completion_tokens: int,
    catalog: list[Predicate] | None = None,
) -> list[Trajectory]:
    """Play every game once, in batches, saving raw records as they complete.

    Writes out_dir/<label>-turns.jsonl (every turn, including generated tokens and the
    private transition) and out_dir/<label>-games.jsonl (one complete trajectory per game).

    Args:
        games: Games to play, one rollout each.
        policy: Generates the actions.
        parser: Turns action text into environment actions.
        tokenizer: Tokenizer that matches the policy.
        label: Prefix for output files and rollout IDs, such as the name variant.
        out_dir: Output directory, created if missing. Existing logs are appended to.
        batch_size: Number of games played at once.
        max_action_tokens: Token limit for each action.
        max_context_tokens: Token limit for the prompt plus the transcript.
        max_completion_tokens: Token limit for the transcript (actions and feedback).
        catalog: The Q-ID parser's question catalog, listed in the prompt so its
            Q-numbers match the parser's. Required for Zoo games; None only works on
            all-Boolean tables (the CI fixture).

    Returns:
        One trajectory per game, in the order of games.

    Raises:
        ValueError: If a token limit is below the worst-case game (check_token_limits),
            or if catalog is None and a game has a non-Boolean attribute.
        RuntimeError: If the parser itself fails.
    """
    check_token_limits(
        games,
        tokenizer,
        max_action_tokens=max_action_tokens,
        max_context_tokens=max_context_tokens,
        max_completion_tokens=max_completion_tokens,
        catalog=catalog,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    games_log = out_dir / f"{label}-games.jsonl"
    traces: list[Trajectory] = []
    for start in range(0, len(games), batch_size):
        batch = games[start : start + batch_size]
        played = play_games(
            batch,
            policy,
            parser,
            tokenizer,
            group_ids=[f"{label}-{game.game_id}" for game in batch],
            rollout_ids=[f"{label}-{game.game_id}-0" for game in batch],
            max_action_tokens=max_action_tokens,
            max_context_tokens=max_context_tokens,
            max_completion_tokens=max_completion_tokens,
            turn_log=out_dir / f"{label}-turns.jsonl",
            catalog=catalog,
        )
        for trace in played:
            append_json(
                games_log,
                {
                    "game_id": trace.game_id,
                    "rollout_id": trace.rollout_id,
                    "action_texts": trace.action_texts,
                    "transitions": trace.transitions,
                    "end_reason": trace.end_reason,
                    "success": trace.success,
                },
            )
        traces.extend(played)
    return traces


def summarize(
    traces: list[Trajectory],
    games: list[GameSpec],
    *,
    move_cost: float,
    information_weight: float,
) -> dict[str, Any]:
    """Aggregate metrics over complete games. Every denominator is named in the key.

    Definitions:
        win_rate: games ending in a confirmed correct guess / games.
        mean_charged_moves: moves used when won, max_moves when not (TaskReward's charge).
        *_per_action: share of all policy actions with that environment feedback. A
            repeated question gets "repeated" feedback and no answer, so it is never
            an answered question.
        mean_eig_per_answered / mean_entropy_drop_per_answered: bits, over answered
            questions. EIG is the expected drop before the answer; the entropy drop is the
            realized one.

    Args:
        traces: Complete trajectories, exactly one per game.
        games: The games that were played. Their IDs must be unique.
        move_cost: Reward subtracted per charged move, for both rewards.
        information_weight: Reward per bit of EIG, for the EIG reward.

    Returns:
        Metrics by name. A mean over no items (for example, no answered questions) is None.

    Raises:
        AssertionError: If traces and games differ in length, or there are no actions.
    """
    assert len(traces) == len(games), "Each game needs exactly one trajectory."
    by_id = {game.game_id: game for game in games}
    transitions = [t for trace in traces for t in trace.transitions]
    answered = [t for t in transitions if t.feedback in ANSWERED]
    feedback = Counter(t.feedback for t in transitions)
    assert transitions, "There are no actions to summarize."
    actions = len(transitions)
    eig_reward = EIGReward(move_cost=move_cost, weight=information_weight)
    task_reward = TaskReward(move_cost=move_cost)
    wins = [trace for trace in traces if trace.success]

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        "games": len(traces),
        "win_rate": len(wins) / len(traces),
        "mean_charged_moves": mean(
            [float(len(t.transitions) if t.success else by_id[t.game_id].max_moves) for t in traces]
        ),
        "mean_moves_when_won": mean([float(len(t.transitions)) for t in wins]),
        "actions": actions,
        "feedback_counts": dict(sorted(feedback.items())),
        "answered_question_per_action": len(answered) / actions,
        "invalid_per_action": feedback["invalid"] / actions,
        "unsupported_per_action": feedback["unknown"] / actions,
        "ambiguous_per_action": feedback["rephrase"] / actions,
        "wrong_guess_per_action": feedback["incorrect"] / actions,
        "repeat_per_action": feedback["repeated"] / actions,
        "mean_eig_per_answered": mean([t.expected_information_gain for t in answered]),
        "mean_entropy_drop_per_answered": mean(
            [t.entropy_before - t.entropy_after for t in answered]
        ),
        "mean_final_entropy": mean(
            [t.transitions[-1].entropy_after for t in traces if t.transitions]
        ),
        "end_reasons": dict(sorted(Counter(str(t.end_reason) for t in traces).items())),
        "mean_task_reward": mean([task_reward.score(t, by_id[t.game_id]).total for t in traces]),
        "mean_eig_reward": mean([eig_reward.score(t, by_id[t.game_id]).total for t in traces]),
    }
