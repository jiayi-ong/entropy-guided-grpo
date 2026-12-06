"""Diagnostic probe (throwaway): first-move behaviour of the base model under prompt formats.

For each game and prompt format it records:
  - p_valid: exact probability that one temperature-1 sample is a valid action under the
    pipeline's rule (3 tokens, text.strip() must be exactly Q<n> or G<n> in range). A lower
    bound: forms that start with a whitespace token (e.g. "\nQ5") are not counted;
    p_first_whitespace reports their maximum possible share.
  - p_question / p_guess: the same mass split into valid Q-IDs and valid G-IDs.
  - top_valid: the most likely valid action and its probability.
  - greedy: the greedy continuation (up to 8 tokens, stops at an end token), as the
    pipeline would see it (first 3 tokens) and in full.
One game at a time (batch 1, no padding) to keep memory low.
"""

import copy
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
N = int(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))

from baselines_sft.catalog import question_catalog  # noqa: E402
from contracts import GameSpec, Observation  # noqa: E402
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
END_IDS = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

# Token IDs used by the exact computation.
def single(text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids) == 1, (text, ids)
    return ids[0]

FIRST = {("Q", single("Q")), ("Q", single(" Q")), ("G", single("G")), ("G", single(" G"))}
DIGIT = [single(str(d)) for d in range(10)]
vocab = model.config.vocab_size
# A third token keeps a two-token ID valid if it decodes to nothing after strip() (whitespace
# or a special token, which skip_special_tokens removes).
TERM = torch.zeros(vocab, dtype=torch.bool)
for i in range(len(tok)):
    if tok.decode([i], skip_special_tokens=True).strip() == "":
        TERM[i] = True
WHITESPACE = torch.zeros(vocab, dtype=torch.bool)
for i in range(len(tok)):
    text = tok.decode([i])
    if text and text.strip() == "":
        WHITESPACE[i] = True

SYSTEM = (
    "You are playing an animal deduction game. Reply to every message with exactly one "
    "action ID and nothing else: Q followed by a question number asks that question; "
    "G followed by a candidate number is your one guess."
)


def structured(game: GameSpec, end_instruction: bool) -> str:
    """Same content and wording as public_prompt, with headers, blank lines, one question
    per line, and the name column labelled."""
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
    "R0 raw, current text": lambda g: public_prompt(g, catalog=catalog),
    "C0 chat, default system, current text": lambda g: chat(public_prompt(g, catalog=catalog), None),
    "C1 chat, custom system, current text": lambda g: chat(public_prompt(g, catalog=catalog), SYSTEM),
    "R2 raw, headers + end instruction": lambda g: structured(g, True),
    "C2 chat, custom system, headers + end instruction": lambda g: chat(structured(g, True), SYSTEM),
    "R1 raw, headers only": lambda g: structured(g, False),
    "C3 chat, default system, headers + end instruction": lambda g: chat(structured(g, True), None),
}
PLAN = [(name, 16) for name in FORMATS] + [("C2 chat, custom system, headers + end instruction", 32)]


def forward(ids: list[list[int]], cache) -> tuple[torch.Tensor, object]:
    out = model(input_ids=torch.tensor(ids), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1].float().log_softmax(-1), out.past_key_values


def exact_valid(prompt_cache, logp0: torch.Tensor, candidates: int) -> dict[str, float]:
    """Probability of each valid action under the 3-token rule, by walking the ID tree."""
    limits = {"Q": len(catalog), "G": candidates}
    mass: dict[str, float] = {}
    for letter, first in FIRST:
        p_first = float(logp0[first].exp())
        if p_first < 1e-6:
            continue
        logp1, cache1 = forward([[first]], copy.deepcopy(prompt_cache))
        logp1 = logp1[0]
        for chunk in (range(0, 5), range(5, 10)):
            rows = list(chunk)
            cache2 = copy.deepcopy(cache1)
            cache2.batch_repeat_interleave(len(rows))
            logp2, _ = forward([[DIGIT[d]] for d in rows], cache2)
            del cache2
            for r, d in enumerate(rows):
                base = p_first * float(logp1[DIGIT[d]].exp())
                p2 = logp2[r].exp()
                if d < limits[letter]:
                    key = f"{letter}{d}"
                    mass[key] = mass.get(key, 0.0) + base * float(p2[TERM].sum())
                for e in range(10):
                    # parse_id reads int(), so "Q05" is Q5; three tokens are always cut there.
                    index = int(f"{d}{e}")
                    if index < limits[letter]:
                        key = f"{letter}{index}"
                        mass[key] = mass.get(key, 0.0) + base * float(p2[DIGIT[e]])
        del cache1
    return mass


def greedy(prompt_cache, logp0: torch.Tensor, steps: int = 8) -> list[int]:
    tokens = [int(logp0.argmax())]
    cache = prompt_cache
    while len(tokens) < steps and tokens[-1] not in END_IDS:
        logp, cache = forward([[tokens[-1]]], cache)
        tokens.append(int(logp[0].argmax()))
    return tokens


def games_for(size: int, variant: str) -> list[GameSpec]:
    rows = [r for r in manifest if r["split"] == "dev" and r["candidate_count"] == size][:N]
    return [to_game_spec(r, profiles, schema, variant=variant, max_moves=20) for r in rows]


checked = False
# Resume: skip games already recorded by an earlier, interrupted run.
done = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done.add((r["format"], r["rows"], r["variant"], r["game_id"]))
with torch.no_grad():
    for name, size in PLAN:
        for variant in ("named", "anonymous"):
            started = time.perf_counter()
            for game in games_for(size, variant):
                if (name, size, variant, game.game_id) in done:
                    continue
                ids =tok.encode(FORMATS[name](game), add_special_tokens=False)
                logp0, cache = forward([ids], None)
                logp0 = logp0[0]
                mass = exact_valid(cache, logp0, len(game.candidates))
                check = {}
                if not checked:
                    # Independent check of the tree walk: score G13 with one full forward pass
                    # over prompt + "G13" (no cache) and compare with the walk's value.
                    target = [single("G"), DIGIT[1], DIGIT[3]]
                    logits = model(input_ids=torch.tensor([ids + target]), logits_to_keep=4).logits[0, :-1]
                    picked = logits.float().log_softmax(-1).gather(-1, torch.tensor(target)[:, None])
                    check = {"check_G13_full_forward": float(picked.sum().exp()), "check_G13_tree": mass.get("G13", 0.0)}
                    print(f"check: {check}", flush=True)
                    checked = True
                tokens = greedy(cache, logp0)
                del cache
                three = tok.decode(tokens[:3], skip_special_tokens=True)
                obs = Observation(game.game_id, game.candidates, (), game.max_moves)
                q = sum(v for k, v in mass.items() if k.startswith("Q"))
                g = sum(v for k, v in mass.items() if k.startswith("G"))
                top = max(mass.items(), key=lambda kv: kv[1]) if mass else ("", 0.0)
                record = {
                    "format": name, "rows": size, "variant": variant, "game_id": game.game_id,
                    "prompt_tokens": len(ids),
                    "p_valid": q + g, "p_question": q, "p_guess": g,
                    "top_valid": top[0], "top_valid_p": top[1],
                    "p_first_whitespace": float(logp0[WHITESPACE].exp().sum()),
                    "greedy_first3": three,
                    "greedy_first3_status": parser.parse_batch([three], [obs])[0].status,
                    "greedy_full": tok.decode(tokens, skip_special_tokens=False),
                    "greedy_ended": tokens[-1] in END_IDS,
                    **check,
                }
                with OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            print(f"{name} | {size} rows | {variant} | {time.perf_counter() - started:.0f}s", flush=True)
