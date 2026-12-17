"""Diagnostic probe (throwaway): full greedy games of the base model under prompt formats.

Same environment, parser, catalog and feedback wording as play_games. Raw formats follow
the pipeline exactly (3 action tokens, feedback appended as raw text). Chat formats put the
same feedback text in a user turn; the action may use 4 tokens so "Q10<|im_end|>" fits, and
if the model does not end its turn, <|im_end|> is appended as an environment token.
One game at a time; the KV cache is kept across moves (greedy is exact either way up to
floating-point rounding).
Args: repo out_jsonl n_games format_name [format_name ...]
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO, OUT, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
CHOSEN = sys.argv[4:]
sys.path.insert(0, str(REPO / "src"))

from baselines_sft.catalog import question_catalog  # noqa: E402
from contracts import GameSpec  # noqa: E402
from game_environment.environment import TableGameEnvironment  # noqa: E402
from game_environment.manifests import load_manifest, to_game_spec  # noqa: E402
from game_environment.profiles import load_audit  # noqa: E402
from parser.deterministic import QuestionIDParser  # noqa: E402
from rl_pipeline.rollout import _question_label, public_prompt  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32)
model.eval()
profiles, schema = load_audit(REPO / "data/processed/uci_zoo/profile_audit.json")
catalog = question_catalog(schema)
parser = QuestionIDParser(catalog)
manifest = list(load_manifest(REPO / "data/manifests/uci_zoo/games.jsonl"))
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
assert IM_END == tok.eos_token_id

SYSTEM = (
    "You are playing an animal deduction game. Reply to every message with exactly one "
    "action ID and nothing else: Q followed by a question number asks that question; "
    "G followed by a candidate number is your one guess."
)


def structured(game: GameSpec, end_instruction: bool) -> str:
    questions = "\n".join(f"Q{i}: {_question_label(p)}" for i, p in enumerate(catalog))
    rows = "\n".join(
        f"G{i}: name={name} " + " ".join(f"{k}={v}" for k, v in attrs.items())
        for i, (name, attrs) in enumerate(game.candidates.items())
    )
    text = (
        "## Game\n"
        f"Animal deduction game {game.game_id}. You have {game.max_moves} moves.\n\n"
        "## Rules\n"
        "Each question may be asked only once; a repeated question uses a move and gets no answer.\n"
        "You get one guess, using exactly G plus the listed number. A correct guess wins and a "
        "wrong guess loses; either ends the game.\n"
        "Output exactly one action, with no explanation. Feedback will follow between actions.\n\n"
        f"## Questions\n{questions}\n\n"
        f"## Candidates\n{rows}\n\n"
    )
    if end_instruction:
        return text + (
            "## Your action\nReply with one action ID only: Q followed by a question number, "
            "or G followed by a candidate number.\n"
        )
    return text + "## Next action\n"


def chat(user: str, system: str | None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


FORMATS = {
    "R0 raw, current text": ("raw", lambda g: public_prompt(g, catalog=catalog)),
    "R1 raw, headers only": ("raw", lambda g: structured(g, False)),
    "R2 raw, headers + end instruction": ("raw", lambda g: structured(g, True)),
    "C0 chat, default system, current text": ("chat", lambda g: chat(public_prompt(g, catalog=catalog), None)),
    "C1 chat, custom system, current text": ("chat", lambda g: chat(public_prompt(g, catalog=catalog), SYSTEM)),
    "C2 chat, custom system, headers + end instruction": ("chat", lambda g: chat(structured(g, True), SYSTEM)),
    "C3 chat, default system, headers + end instruction": ("chat", lambda g: chat(structured(g, True), None)),
}


def feedback_text(kind: str, feedback: str, remaining: int) -> str:
    body = f"Environment: {feedback}. Moves remaining: {remaining}.\nNext action:"
    if kind == "raw":
        return f"\n{body}\n"  # exactly play_games' feedback string
    return f"\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"


# The hand-built chat turn must equal what the chat template renders.
_probe = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Q5"}]
_rendered = tok.apply_chat_template(
    _probe + [{"role": "user", "content": "Environment: yes. Moves remaining: 19.\nNext action:"}],
    tokenize=False, add_generation_prompt=True,
)
_built = tok.apply_chat_template(_probe[:1], tokenize=False, add_generation_prompt=True) + "Q5<|im_end|>" + feedback_text("chat", "yes", 19)
assert _rendered == _built, (_rendered, _built)


def step(ids: list[int], cache):
    out = model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return int(out.logits[0, -1].argmax()), out.past_key_values


def play(game: GameSpec, name: str) -> dict:
    kind, build = FORMATS[name]
    env = TableGameEnvironment()
    observation = env.reset(game)
    pending = tok.encode(build(game), add_special_tokens=False)
    prompt_tokens = len(pending)
    cache = None
    moves = []
    limit = 3 if kind == "raw" else 4
    while True:
        tokens: list[int] = []
        while len(tokens) < limit and (not tokens or tokens[-1] != IM_END):
            nxt, cache = step(pending, cache)
            tokens.append(nxt)
            pending = [nxt]
        # The last sampled token is not yet in the cache; it is fed with the feedback.
        pending = []
        text = tok.decode(tokens, skip_special_tokens=True)
        parsed = parser.parse_batch([text], [observation])[0]
        result = env.step(parsed)
        observation = result.observation
        t = result.transition
        moves.append({"text": text, "ended_turn": tokens[-1] == IM_END, "status": parsed.status,
                      "feedback": t.feedback, "surviving_after": t.surviving_after})
        if t.done:
            return {"format": name, "game_id": game.game_id, "prompt_tokens": prompt_tokens,
                    "end_reason": t.end_reason, "success": t.success, "moves": moves}
        closing = [] if tokens[-1] == IM_END or kind == "raw" else [IM_END]
        pending = [tokens[-1]] + closing + tok.encode(
            feedback_text(kind, t.feedback, observation.moves_remaining), add_special_tokens=False
        )


with torch.no_grad():
    for name in CHOSEN:
        for variant in ("named", "anonymous"):
            started = time.perf_counter()
            rows = [r for r in manifest if r["split"] == "dev" and r["candidate_count"] == 16][:N]
            for row in rows:
                game = to_game_spec(row, profiles, schema, variant=variant, max_moves=20)
                record = play(game, name) | {"variant": variant}
                with OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            print(f"{name} | {variant} | {time.perf_counter() - started:.0f}s", flush=True)
