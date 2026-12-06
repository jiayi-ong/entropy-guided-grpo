"""Diagnostic probe (throwaway): sampled games (temperature 1, full vocabulary), in groups.

What GRPO would see from the untrained base model: for each game, GROUP independent
sampled rollouts that share the prompt (processed once, then copied per sample).
Raw formats follow play_games (3 action tokens, raw feedback). Chat formats put the same
feedback wording in a user turn, allow 4 action tokens so "Q10<|im_end|>" fits, and
append <|im_end|> as an environment token if the model does not end its turn.
Args: repo out_jsonl n_games group_size seed format_name [format_name ...]
"""

import copy
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
N, GROUP, SEED = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
CHOSEN = sys.argv[6:]
sys.path.insert(0, str(REPO / "src"))

from baselines_sft.catalog import question_catalog  # noqa: E402
from contracts import GameSpec  # noqa: E402
from game_environment.environment import TableGameEnvironment  # noqa: E402
from game_environment.manifests import load_manifest, to_game_spec  # noqa: E402
from game_environment.profiles import load_audit  # noqa: E402
from parser.deterministic import QuestionIDParser  # noqa: E402
from reward_design.rewards import TaskReward  # noqa: E402
from contracts import Trajectory  # noqa: E402
from rl_pipeline.rollout import _question_label, public_prompt  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32)
model.eval()
profiles, schema = load_audit(REPO / "data/processed/uci_zoo/profile_audit.json")
catalog = question_catalog(schema)
parser = QuestionIDParser(catalog)
scorer = TaskReward(move_cost=0.02)
manifest = list(load_manifest(REPO / "data/manifests/uci_zoo/games.jsonl"))
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
assert IM_END == tok.eos_token_id

SYSTEM = (
    "You are playing an animal deduction game. Reply to every message with exactly one "
    "action ID and nothing else: Q followed by a question number asks that question; "
    "G followed by a candidate number is your one guess."
)


def structured(game: GameSpec) -> str:
    questions = "\n".join(f"Q{i}: {_question_label(p)}" for i, p in enumerate(catalog))
    rows = "\n".join(
        f"G{i}: name={name} " + " ".join(f"{k}={v}" for k, v in attrs.items())
        for i, (name, attrs) in enumerate(game.candidates.items())
    )
    return (
        "## Game\n"
        f"Animal deduction game {game.game_id}. You have {game.max_moves} moves.\n\n"
        "## Rules\n"
        "Each question may be asked only once; a repeated question uses a move and gets no answer.\n"
        "You get one guess, using exactly G plus the listed number. A correct guess wins and a "
        "wrong guess loses; either ends the game.\n"
        "Output exactly one action, with no explanation. Feedback will follow between actions.\n\n"
        f"## Questions\n{questions}\n\n"
        f"## Candidates\n{rows}\n\n"
        "## Your action\nReply with one action ID only: Q followed by a question number, "
        "or G followed by a candidate number.\n"
    )


def chat(user: str, system: str | None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


FORMATS = {
    "R0 raw, current text": ("raw", lambda g: public_prompt(g, catalog=catalog)),
    "C1 chat, custom system, current text": ("chat", lambda g: chat(public_prompt(g, catalog=catalog), SYSTEM)),
    "C2 chat, custom system, headers + end instruction": ("chat", lambda g: chat(structured(g), SYSTEM)),
    "C3 chat, default system, headers + end instruction": ("chat", lambda g: chat(structured(g), None)),
}


def feedback_text(kind: str, feedback: str, remaining: int) -> str:
    body = f"Environment: {feedback}. Moves remaining: {remaining}.\nNext action:"
    if kind == "raw":
        return f"\n{body}\n"
    return f"\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"


def forward(ids: list[int], cache):
    out = model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1].float(), out.past_key_values


def play(game: GameSpec, kind: str, prompt_logits: torch.Tensor, prompt_cache, rng: torch.Generator) -> dict:
    env = TableGameEnvironment()
    observation = env.reset(game)
    cache = copy.deepcopy(prompt_cache)
    logits = prompt_logits
    limit = 3 if kind == "raw" else 4
    moves, trace = [], Trajectory(game.game_id, "g", "r")
    while True:
        tokens: list[int] = []
        while True:
            # Temperature 1, no top-k/top-p: the distribution GRPO samples from.
            nxt = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=rng))
            tokens.append(nxt)
            if len(tokens) == limit or nxt == IM_END:
                break
            logits, cache = forward([nxt], cache)
        text = tok.decode(tokens, skip_special_tokens=True)
        parsed = parser.parse_batch([text], [observation])[0]
        result = env.step(parsed)
        observation = result.observation
        t = result.transition
        trace.transitions.append(t)
        moves.append({"text": text, "ended_turn": tokens[-1] == IM_END, "status": parsed.status,
                      "feedback": t.feedback, "surviving_after": t.surviving_after})
        if t.done:
            return {"end_reason": t.end_reason, "success": t.success, "moves": moves,
                    "reward": scorer.score(trace, game).total}
        closing = [] if tokens[-1] == IM_END or kind == "raw" else [IM_END]
        pending = [tokens[-1]] + closing + tok.encode(
            feedback_text(kind, t.feedback, observation.moves_remaining), add_special_tokens=False
        )
        logits, cache = forward(pending, cache)


with torch.no_grad():
    for name in CHOSEN:
        kind, build = FORMATS[name]
        for variant in ("named", "anonymous"):
            started = time.perf_counter()
            rows = [r for r in manifest if r["split"] == "dev" and r["candidate_count"] == 16][:N]
            for index, row in enumerate(rows):
                game = to_game_spec(row, profiles, schema, variant=variant, max_moves=20)
                ids = tok.encode(build(game), add_special_tokens=False)
                prompt_logits, prompt_cache = forward(ids, None)
                for sample in range(GROUP):
                    # One seeded stream per (game, sample), identical across formats.
                    rng = torch.Generator().manual_seed(SEED + 1000 * index + sample)
                    record = play(game, kind, prompt_logits, prompt_cache, rng)
                    record |= {"format": name, "variant": variant, "game_id": game.game_id, "sample": sample}
                    with OUT.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                del prompt_cache
            print(f"{name} | {variant} | {time.perf_counter() - started:.0f}s", flush=True)
