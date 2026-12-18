"""The cached decoding loop gives the log probabilities a plain forward pass gives.

Tolerance: 1e-5 on log probabilities in fp32, and identical tokens for greedy decoding.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM

from contracts import GameSpec, Observation, ParseResult, Scalar, Trajectory
from parser.base import QuestionParser
from parser.deterministic import QuestionIDParser
from rl_pipeline.baseline import run_rollouts
from rl_pipeline.models import CachedTransformersPolicy, PolicyBackend, TransformersPolicy
from rl_pipeline.rollout import play_games

TOLERANCE = 1e-5


class UnsupportedParser(QuestionParser):
    """Reads every action as unsupported, so each game runs to its move limit."""

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        return [ParseResult("unsupported") for _ in texts]


class FailOnSecondCall(QuestionParser):
    """Fails as a parser (not as a game action) on its second call."""

    def __init__(self) -> None:
        self.calls = 0

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        self.calls += 1
        status = "failed" if self.calls == 2 else "unsupported"
        return [ParseResult(status, message="parser down") for _ in texts]  # type: ignore[arg-type]


class EndRowZero(CachedTransformersPolicy):
    """Greedy, except that the first row of every call ends its turn at once.

    The other rows keep decoding, so the first row's later slots are blank (masked).
    """

    def _pick(self, log_probs: torch.Tensor) -> torch.Tensor:
        picks = log_probs.argmax(-1)
        picks[0] = self.tokenizer.eos_token_id
        return picks


@pytest.fixture
def rows() -> dict[str, dict[str, Scalar]]:
    loaded: dict[str, dict[str, Scalar]] = json.loads(
        (Path(__file__).parent / "fixtures" / "animals.json").read_text()
    )
    return loaded


def games_of(rows: dict[str, dict[str, Scalar]], moves: tuple[int, ...]) -> list[GameSpec]:
    return [GameSpec(f"g{m}", rows, "animal-31", m) for m in moves]


def play(
    tmp_path: Path,
    policy: PolicyBackend,
    tokenizer: Any,
    games: list[GameSpec],
    *,
    parser: QuestionParser | None = None,
    max_action_tokens: int = 3,
) -> list[Trajectory]:
    return play_games(
        games,
        policy,
        parser or UnsupportedParser(),
        tokenizer,
        group_ids=["g"] * len(games),
        rollout_ids=[f"r{i}" for i in range(len(games))],
        max_action_tokens=max_action_tokens,
        max_context_tokens=2048,
        max_completion_tokens=256,
        turn_log=tmp_path / "turns.jsonl",
    )


def full_forward(model: Any, trace: Trajectory) -> list[float]:
    """Log probabilities of the policy's tokens from one uncached pass over the transcript."""
    ids = trace.prompt_ids + trace.completion_ids
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0].float()
    log_probs = logits.log_softmax(-1)
    start = len(trace.prompt_ids)
    return [
        log_probs[start + j - 1, token].item()
        for j, (token, mask) in enumerate(zip(trace.completion_ids, trace.policy_mask, strict=True))
        if mask
    ]


def stored(trace: Trajectory) -> list[float]:
    return [p for p, m in zip(trace.logprobs, trace.policy_mask, strict=True) if m]


def fed_tokens(turn_log: Path) -> int:
    records = [json.loads(line) for line in turn_log.read_text().splitlines()]
    return sum(r["fed_tokens"] for r in records if r.get("event") == "rollout_wave")


def assert_close(a: list[float], b: list[float]) -> None:
    assert len(a) == len(b)
    assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=TOLERANCE, rtol=0)


def test_sampled_logprobs_match_a_full_forward_pass(
    tmp_path: Path, assets: Path, tokenizer: Any, rows: dict[str, dict[str, Scalar]]
) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    torch.manual_seed(0)
    # Different lengths, so rows finish in different waves; g4 twice, as identical siblings.
    traces = play(
        tmp_path,
        CachedTransformersPolicy(model, tokenizer),
        tokenizer,
        games_of(rows, (1, 2, 4, 4, 6)),
    )
    for trace in traces:
        assert_close(stored(trace), full_forward(model, trace))


def test_rows_that_end_early_still_match_a_full_forward_pass(
    tmp_path: Path, assets: Path, tokenizer: Any, rows: dict[str, dict[str, Scalar]]
) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    traces = play(
        tmp_path,
        EndRowZero(model, tokenizer, greedy=True),
        tokenizer,
        games_of(rows, (1, 2, 4, 6)),
    )
    # Row 0 of every call ended its turn after one token, so blank slots were used.
    assert traces[0].completion_ids == [tokenizer.eos_token_id]
    for trace in traces:
        assert_close(stored(trace), full_forward(model, trace))


def test_greedy_cached_and_reference_games_are_identical(
    tmp_path: Path, assets: Path, tokenizer: Any, rows: dict[str, dict[str, Scalar]]
) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    games = games_of(rows, (1, 2, 4, 6))
    (tmp_path / "reference").mkdir()
    (tmp_path / "cached").mkdir()
    reference = play(
        tmp_path / "reference", TransformersPolicy(model, tokenizer, greedy=True), tokenizer, games
    )
    cached = play(
        tmp_path / "cached",
        CachedTransformersPolicy(model, tokenizer, greedy=True),
        tokenizer,
        games,
    )
    for old, new in zip(reference, cached, strict=True):
        assert new.completion_ids == old.completion_ids
        assert new.action_texts == old.action_texts
        assert_close(stored(new), stored(old))
    assert fed_tokens(tmp_path / "cached" / "turns.jsonl") < fed_tokens(
        tmp_path / "reference" / "turns.jsonl"
    )


def test_a_game_scores_the_same_alone_or_batched(
    tmp_path: Path, assets: Path, tokenizer: Any, rows: dict[str, dict[str, Scalar]]
) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    policy = CachedTransformersPolicy(model, tokenizer, greedy=True)
    (alone,) = play(tmp_path, policy, tokenizer, games_of(rows, (6,)))
    batched = play(tmp_path, policy, tokenizer, games_of(rows, (1, 6, 4)))[1]
    assert batched.completion_ids == alone.completion_ids
    assert_close(stored(batched), stored(alone))


def test_one_policy_serves_several_play_games_calls_and_releases_on_error(
    tmp_path: Path, assets: Path, tokenizer: Any, rows: dict[str, dict[str, Scalar]]
) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    policy = CachedTransformersPolicy(model, tokenizer, greedy=True)
    # Two play_games calls (batches of 2 and 1) with different rollout IDs: the second
    # would fail with "unknown rollout" if the first call's cache had survived.
    traces = run_rollouts(
        [GameSpec(f"g{i}", rows, f"animal-{i:02d}", 3) for i in range(3)],
        policy,
        QuestionIDParser(),
        tokenizer,
        label="named",
        out_dir=tmp_path / "rollouts",
        batch_size=2,
        max_action_tokens=1,
        max_context_tokens=2048,
        max_completion_tokens=128,
    )
    assert len(traces) == 3
    with pytest.raises(RuntimeError, match="parser down"):
        play(tmp_path, policy, tokenizer, games_of(rows, (4,)), parser=FailOnSecondCall())
    pad, eos = tokenizer.pad_token_id, tokenizer.eos_token_id
    (turn,) = policy.generate_batch([[pad, eos]], max_new_tokens=1, rollout_ids=["new"])
    assert len(turn.token_ids) == 1


def test_changed_prefix_and_duplicate_ids_are_rejected(assets: Path, tokenizer: Any) -> None:
    model = AutoModelForCausalLM.from_pretrained(assets)
    policy = CachedTransformersPolicy(model, tokenizer, greedy=True)
    q0, q1 = (tokenizer.convert_tokens_to_ids(token) for token in ("Q0", "Q1"))
    first = policy.generate_batch([[q0, q1], [q1]], max_new_tokens=2, rollout_ids=["a", "b"])
    a_continued = [q0, q1] + first[0].token_ids + [q0]
    b_changed = [q0] + first[1].token_ids + [q0]  # does not start with b's cached [q1]
    with pytest.raises(ValueError, match="prefix"):
        policy.generate_batch([a_continued, b_changed], max_new_tokens=1, rollout_ids=["a", "b"])
    with pytest.raises(ValueError, match="duplicate"):
        policy.generate_batch([a_continued, a_continued], max_new_tokens=1, rollout_ids=["a", "a"])
    policy.release()
