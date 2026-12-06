"""Opt-in check of the cached decoding loop on the real policy model.

Skipped unless RUN_QWEN_PARITY=1 and the Zoo manifest exists (run 01_data.ipynb). Loads
Qwen2.5-1.5B-Instruct in fp32 on CPU, which needs about 7 GB of free memory and takes
minutes. Tolerances are the same as the tiny-model tests: identical tokens for greedy
decoding, and 1e-5 on log probabilities.
"""

import os
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines_sft.catalog import question_catalog
from contracts import GameSpec, Predicate, Trajectory
from game_environment.manifests import load_manifest, to_game_spec
from game_environment.profiles import load_audit
from parser.deterministic import QuestionIDParser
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

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_QWEN_PARITY") != "1" or not MANIFEST.is_file(),
    reason="set RUN_QWEN_PARITY=1 and build the Zoo manifest to run the real-model check",
)


@pytest.fixture(scope="module")
def setup() -> tuple[Any, Any, list[GameSpec], list[Predicate], tuple[int, int]]:
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    profiles, schema = load_audit(AUDIT)
    rows = [
        g for g in load_manifest(MANIFEST) if g["split"] == "dev" and g["candidate_count"] == 16
    ][:2]
    games = [to_game_spec(g, profiles, schema, variant="named", max_moves=20) for g in rows]
    catalog = question_catalog(schema)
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
        catalog=catalog,
    )
    return model, tokenizer, games, catalog, limits


def play(
    tmp_path: Path,
    policy: PolicyBackend,
    setup: tuple[Any, Any, list[GameSpec], list[Predicate], tuple[int, int]],
) -> list[Trajectory]:
    _, tokenizer, games, catalog, (completion, context) = setup
    return play_games(
        games,
        policy,
        QuestionIDParser(catalog),
        tokenizer,
        group_ids=["g"] * len(games),
        rollout_ids=[f"r{i}" for i in range(len(games))],
        max_action_tokens=MAX_ACTION_TOKENS,
        max_context_tokens=context,
        max_completion_tokens=completion,
        turn_log=tmp_path / "turns.jsonl",
        catalog=catalog,
    )


def test_greedy_cached_and_reference_games_are_identical_on_qwen(
    tmp_path: Path, setup: tuple[Any, Any, list[GameSpec], list[Predicate], tuple[int, int]]
) -> None:
    model, tokenizer = setup[0], setup[1]
    (tmp_path / "reference").mkdir()
    (tmp_path / "cached").mkdir()
    reference = play(
        tmp_path / "reference", TransformersPolicy(model, tokenizer, greedy=True), setup
    )
    cached = play(
        tmp_path / "cached", CachedTransformersPolicy(model, tokenizer, greedy=True), setup
    )
    for old, new in zip(reference, cached, strict=True):
        assert new.completion_ids == old.completion_ids


def test_sampled_logprobs_match_a_full_forward_pass_on_qwen(
    tmp_path: Path, setup: tuple[Any, Any, list[GameSpec], list[Predicate], tuple[int, int]]
) -> None:
    model, tokenizer = setup[0], setup[1]
    torch.manual_seed(0)
    traces = play(tmp_path, CachedTransformersPolicy(model, tokenizer), setup)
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
