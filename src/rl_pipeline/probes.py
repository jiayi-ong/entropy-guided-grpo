"""Probe states and exact probe metrics (spec §5.3).

A probe state is a fixed game position: the prompt plus the first d moves of a scripted
demonstration, cut just before the next action. At that position we know every legal
action ("Q{i}" for each unasked catalog question, "G{j}" for each candidate) and each
action's expected information gain (EIG) over the candidates still possible.

Instead of sampling, we score every legal action exactly. With p(a) = exp(log p(a)), the
probability that the policy writes action a (its tokens followed by EOS):

    probe_eig             = sum_a p(a) * EIG(a)           (guesses have EIG 0)
    question_mass         = sum over questions of p(a)
    conditional_probe_eig = probe_eig / question_mass      (expected EIG of a question)
    regret                = max_a EIG(a) - conditional_probe_eig
    action_entropy        = -sum_a p(a) ln p(a)            (nats, over legal actions)
    invalid_mass          = 1 - sum_a p(a)                 (probability of anything else)

Because every action ends with EOS, no action's tokens are a prefix of another's, so the
actions are disjoint events and their probabilities add up to at most 1.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from baselines_sft.controllers import predicate_answer
from contracts import GameSpec, Predicate, Trajectory
from game_environment.beliefs import expected_information_gain_bits
from visualization.rollout_tables import model_moves, replay_survivors


@dataclass(frozen=True)
class ProbeState:
    """One fixed position to score the policy on.

    Attributes:
        game_id: The game the position comes from.
        source: Which demonstrations produced it (for example "greedy").
        depth: How many questions were already answered.
        prefix_ids: Prompt and completion tokens up to the end of the last feedback.
        actions: The legal action texts: unasked "Q{i}" in catalog order, then every "G{j}".
        action_eig: Each action's EIG in bits over the surviving candidates (guesses: 0).
    """

    game_id: str
    source: str
    depth: int
    prefix_ids: list[int]
    actions: list[str]
    action_eig: list[float]


def _action_starts(policy_mask: list[int]) -> list[int]:
    """Completion positions where an action's tokens begin (a 0 -> 1 change, or position 0)."""
    return [
        i for i, flag in enumerate(policy_mask) if flag == 1 and (i == 0 or policy_mask[i - 1] == 0)
    ]


def build_probe_states(
    demos: list[Trajectory],
    games: dict[str, GameSpec],
    catalog: list[Predicate],
    *,
    source: str,
    count: int,
    max_depth: int,
) -> list[ProbeState]:
    """Cut probe states out of demonstrations, cycling through depths 0..max_depth.

    Demonstrations are visited in order. The k-th accepted state has depth
    k % (max_depth + 1); a demonstration that cannot give that depth (its first d actions
    are not all questions, or it has no (d+1)-th action) is skipped.

    Args:
        demos: Scripted demonstrations (`controller_demonstrations`).
        games: Game ID to game.
        catalog: The question catalog that defines the Q-numbers.
        source: A label stored on every state.
        count: How many states to build.
        max_depth: The deepest position.

    Returns:
        count probe states.

    Raises:
        ValueError: If the demonstrations give fewer than count states.
    """
    states: list[ProbeState] = []
    for demo in demos:
        if len(states) == count:
            break
        depth = len(states) % (max_depth + 1)
        texts = demo.action_texts
        if len(texts) <= depth or not all(text.startswith("Q") for text in texts[:depth]):
            continue
        game = games[demo.game_id]
        cut = _action_starts(demo.policy_mask)[depth]
        moves = model_moves(demo.turns)[:depth]
        survivors = replay_survivors(game, moves)[-1] if depth else tuple(game.candidates)
        asked = set(texts[:depth])
        actions: list[str] = []
        eigs: list[float] = []
        for index, predicate in enumerate(catalog):
            if f"Q{index}" in asked:
                continue
            answers = [predicate_answer(predicate, game.candidates[c]) for c in survivors]
            actions.append(f"Q{index}")
            eigs.append(expected_information_gain_bits(answers))
        for index in range(len(game.candidates)):
            actions.append(f"G{index}")
            eigs.append(0.0)
        states.append(
            ProbeState(
                demo.game_id,
                source,
                depth,
                demo.prompt_ids + demo.completion_ids[:cut],
                actions,
                eigs,
            )
        )
    if len(states) < count:
        raise ValueError(f"Only {len(states)} of {count} probe states could be built.")
    return states


def save_probe_states(states: list[ProbeState], path: Path) -> None:
    """Write one JSON object per line."""
    path.write_text("".join(json.dumps(asdict(s)) + "\n" for s in states), encoding="utf-8")


def load_probe_states(path: Path) -> list[ProbeState]:
    """Read states written by `save_probe_states`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ProbeState(**json.loads(line)) for line in lines if line]


def action_logprobs(model: Any, prefix_ids: list[int], action_ids: list[list[int]]) -> list[float]:
    """Log-probability of each whole action after the prefix, sharing one prefix pass.

    The prefix is run once with the key/value cache on. Its last logits give every
    action's first token. The cache is then copied once per action
    (`batch_repeat_interleave`) and the remaining tokens of all actions are scored in one
    batched pass. Actions are right-padded; padding sits after the real tokens, so with
    causal attention it cannot change them, and padded positions are not summed.

    Args:
        model: A causal language model in eval mode.
        prefix_ids: The shared prefix.
        action_ids: The token IDs of each action (each ends with EOS in probes).

    Returns:
        One log-probability (natural log) per action.
    """
    device = next(model.parameters()).device
    count = len(action_ids)
    with torch.no_grad():
        prefix = torch.tensor([prefix_ids], device=device)
        output = model(input_ids=prefix, use_cache=True)
        first = output.logits[0, -1].float().log_softmax(-1)
        totals = [first[tokens[0]].item() for tokens in action_ids]
        width = max(len(tokens) for tokens in action_ids) - 1
        if width == 0:
            return totals
        cache = output.past_key_values
        cache.batch_repeat_interleave(count)
        # Feed all but each action's last token; position j predicts token j + 1.
        inputs = [tokens[:-1] + [0] * (width - len(tokens) + 1) for tokens in action_ids]
        real = [[1] * (len(tokens) - 1) + [0] * (width - len(tokens) + 1) for tokens in action_ids]
        attention = torch.cat(
            [torch.ones(count, len(prefix_ids), device=device, dtype=torch.long),
             torch.tensor(real, device=device)],
            dim=1,
        )  # fmt: skip
        rest = model(
            input_ids=torch.tensor(inputs, device=device),
            attention_mask=attention,
            past_key_values=cache,
            use_cache=True,
        )
        logprobs = rest.logits.float().log_softmax(-1)
        for row, tokens in enumerate(action_ids):
            for j in range(len(tokens) - 1):
                totals[row] += logprobs[row, j, tokens[j + 1]].item()
    return totals


def probe_metrics(
    logprobs: list[float], action_eig: list[float], actions: list[str]
) -> dict[str, float]:
    """The §5.3 probe metrics for one state (see the module docstring for formulas)."""
    p = [math.exp(value) for value in logprobs]
    probe_eig = sum(pi * eig for pi, eig in zip(p, action_eig, strict=True))
    question_mass = sum(pi for pi, a in zip(p, actions, strict=True) if a.startswith("Q"))
    conditional = probe_eig / question_mass if question_mass > 0 else math.nan
    return {
        "probe_eig": probe_eig,
        "question_mass": question_mass,
        "conditional_probe_eig": conditional,
        "regret": max(action_eig) - conditional,
        "action_entropy": -sum(pi * math.log(pi) for pi in p if pi > 0),
        "invalid_mass": 1 - sum(p),
    }


def probe_policy(model: Any, tokenizer: Any, states: list[ProbeState]) -> list[dict[str, Any]]:
    """Score every legal action at every state; one row of metrics per state.

    Each action is tokenized as its text followed by EOS, exactly as plain-transcript-v2
    trains it. The model is put in eval mode for scoring and its previous mode restored.
    """
    was_training = model.training
    model.eval()
    try:
        rows = []
        for state in states:
            action_ids = [
                [*tokenizer.encode(action, add_special_tokens=False), tokenizer.eos_token_id]
                for action in state.actions
            ]
            logprobs = action_logprobs(model, state.prefix_ids, action_ids)
            rows.append(
                {
                    "game_id": state.game_id,
                    "source": state.source,
                    "depth": state.depth,
                    **probe_metrics(logprobs, state.action_eig, state.actions),
                    "logprobs": logprobs,
                }
            )
        return rows
    finally:
        model.train(was_training)
