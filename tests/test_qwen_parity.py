"""Opt-in checks on the real policy model and tokenizer.

Skipped unless RUN_QWEN_PARITY=1 and the Zoo manifest exists (run 01_data.ipynb). The two
model tests load Qwen2.5-1.5B-Instruct in fp32 on CPU, which needs about 7 GB of free memory
and takes minutes. Tolerances are the same as the tiny-model tests: identical tokens for
greedy decoding, and 1e-5 on log probabilities.

The model tests play long games on purpose: every action is read as unsupported, so each
game runs to its move limit and the cache is kept across many waves. With the real parser
the base model often guesses at its first move, which would leave the cache barely used.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines_sft.catalog import question_catalog
from contracts import GameSpec, Observation, ParseResult, Trajectory
from game_environment.manifests import load_manifest, to_game_spec
from game_environment.profiles import load_audit
from parser.base import QuestionParser
from rl_pipeline.models import CachedTransformersPolicy, PolicyBackend, TransformersPolicy
from rl_pipeline.rollout import check_token_limits, play_games

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "uci_zoo" / "games.jsonl"
AUDIT = ROOT / "data" / "processed" / "uci_zoo" / "profile_audit.json"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# The revision the saved baselines resolved to; a commit hash also loads offline.
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MAX_ACTION_TOKENS = 4
TOLERANCE = 1e-5
# The Zoo limits for 16 candidates written in notebooks 03 and 06, as
# (MAX_COMPLETION_TOKENS, MAX_CONTEXT_TOKENS).
ZOO_C16_LIMITS = (560, 1640)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_QWEN_PARITY") != "1" or not MANIFEST.is_file(),
    reason="set RUN_QWEN_PARITY=1 and build the Zoo manifest to run the real-model check",
)

Setup = tuple[Any, Any, list[GameSpec], tuple[int, int]]


class UnsupportedParser(QuestionParser):
    """Reads every action as unsupported, so each game runs to its move limit."""

    def parse_batch(self, texts: list[str], contexts: list[Observation]) -> list[ParseResult]:
        return [ParseResult("unsupported") for _ in texts]


class SampleEndRowZero(CachedTransformersPolicy):
    """Samples, except that the first row of every call ends its turn at once.

    Its next chunk is then shorter than the other rows' (which also hold the rest of their
    action and a closing <|im_end|>), so it is left-padded: masked columns in the middle of
    that row's cache, after tokens it has already read.
    """

    def _pick(self, log_probs: torch.Tensor) -> torch.Tensor:
        picks = super()._pick(log_probs)
        picks[0] = self.tokenizer.eos_token_id
        return picks


@pytest.fixture(scope="module")
def setup() -> Setup:
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    profiles, schema = load_audit(AUDIT)
    rows = [
        g for g in load_manifest(MANIFEST) if g["split"] == "dev" and g["candidate_count"] == 16
    ][:2]
    # Different move limits: the games leave the batch at different waves, and their
    # "Moves remaining" numbers have different token counts, so chunks differ in width.
    games = [
        to_game_spec(row, profiles, schema, variant="named", max_moves=moves)
        for row, moves in zip(rows, (6, 12), strict=True)
    ]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, dtype=torch.float32
    )
    model.eval()
    limits = check_token_limits(
        games,
        tokenizer,
        max_action_tokens=MAX_ACTION_TOKENS,
        max_context_tokens=10**6,
        max_completion_tokens=10**6,
        catalog=question_catalog(schema),
    )
    return model, tokenizer, games, limits


def play(
    tmp_path: Path, policy: PolicyBackend, setup: Setup, *, max_action_tokens: int
) -> list[Trajectory]:
    _, tokenizer, games, (completion, context) = setup
    _, schema = load_audit(AUDIT)
    return play_games(
        games,
        policy,
        UnsupportedParser(),
        tokenizer,
        group_ids=["g"] * len(games),
        rollout_ids=[f"r{i}" for i in range(len(games))],
        max_action_tokens=max_action_tokens,
        max_context_tokens=context,
        max_completion_tokens=completion,
        turn_log=tmp_path / "turns.jsonl",
        catalog=question_catalog(schema),
    )


def test_greedy_cached_and_reference_games_are_identical_on_qwen(
    tmp_path: Path, setup: Setup
) -> None:
    model, tokenizer = setup[0], setup[1]
    (tmp_path / "reference").mkdir()
    (tmp_path / "cached").mkdir()
    reference = play(
        tmp_path / "reference",
        TransformersPolicy(model, tokenizer, greedy=True),
        setup,
        max_action_tokens=MAX_ACTION_TOKENS,
    )
    cached = play(
        tmp_path / "cached",
        CachedTransformersPolicy(model, tokenizer, greedy=True),
        setup,
        max_action_tokens=MAX_ACTION_TOKENS,
    )
    assert [len(trace.transitions) for trace in cached] == [6, 12]
    for old, new in zip(reference, cached, strict=True):
        assert new.completion_ids == old.completion_ids


def test_sampled_logprobs_match_a_full_forward_pass_on_qwen(tmp_path: Path, setup: Setup) -> None:
    model, tokenizer = setup[0], setup[1]
    torch.manual_seed(0)
    # A 2-token cap: an action that does not end its turn is closed by the environment.
    traces = play(tmp_path, SampleEndRowZero(model, tokenizer), setup, max_action_tokens=2)
    records = [json.loads(line) for line in (tmp_path / "turns.jsonl").read_text().splitlines()]
    waves = [r for r in records if r.get("event") == "rollout_wave"]
    # The run must have used the cache the way training does: many waves, masked columns,
    # and turns closed by the environment (mask 0 <|im_end|>).
    assert len(waves) == 12
    assert sum(wave["blank_tokens"] for wave in waves) > 0
    eos = tokenizer.eos_token_id
    assert any(
        token == eos and not mask
        for trace in traces
        for token, mask in zip(trace.completion_ids, trace.policy_mask, strict=True)
    )
    worst = 0.0
    for trace in traces:
        ids = trace.prompt_ids + trace.completion_ids
        with torch.inference_mode():
            log_probs = model(torch.tensor([ids])).logits[0].float().log_softmax(-1)
        start = len(trace.prompt_ids)
        for j, (token, mask, stored) in enumerate(
            zip(trace.completion_ids, trace.policy_mask, trace.logprobs, strict=True)
        ):
            if mask:
                worst = max(worst, abs(stored - log_probs[start + j - 1, token].item()))
    print(f"largest log-probability difference: {worst:.2e}")
    assert worst <= TOLERANCE


def test_documented_zoo_limits_cover_every_c16_game() -> None:
    """Loads only the tokenizer. Every 16-candidate game, of every split and variant, fits."""
    profiles, schema = load_audit(AUDIT)
    catalog = question_catalog(schema)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    rows = [g for g in load_manifest(MANIFEST) if g["candidate_count"] == 16]
    completion, context = ZOO_C16_LIMITS
    for variant in ("named", "anonymous"):
        games = [to_game_spec(g, profiles, schema, variant=variant, max_moves=20) for g in rows]
        check_token_limits(
            games,
            tokenizer,
            max_action_tokens=MAX_ACTION_TOKENS,
            max_context_tokens=context,
            max_completion_tokens=completion,
            catalog=catalog,
        )
