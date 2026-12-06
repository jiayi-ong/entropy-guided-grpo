"""Diagnostic probe (throwaway): does restating the question in the feedback help the model use answers?

The untrained model asks at most one question before guessing, so ordinary games cannot show
whether it uses the answers. Here the history is forced instead: K informative questions,
asked as clean actions "Q<i><|im_end|>", each followed by a feedback user turn. Then the
model's next-action distribution is computed exactly, by walking the ID tree over clean
actions "<ID><|im_end|>" (a lower bound on all valid actions; the chat-format model ended its
turn after every one of 62 sampled actions).

Questions: greedy expected information gain over the candidates still consistent with the
true answers, ties to the lowest Q number (what a good player would ask).

Factors, all crossed:
  wording  "current":  Environment: yes. Moves remaining: 17.
           "restated": Environment: Q3 (is milk true?) yes. Moves remaining: 17.
  answers  "true" (from the environment) or "flipped" (every yes/no inverted; same questions)
  K        1, 3 or 5 forced questions
  variant  named or anonymous candidates
Format: C2 (chat template, custom system message, headers and closing instruction).

If the model uses the answers, its guesses should favour the candidates consistent with the
true answers more when it is shown the true answers than when it is shown flipped ones.
Args: repo out_jsonl n_games
"""

import copy
import json
import sys
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO, OUT, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))

from baselines_sft.catalog import question_catalog  # noqa: E402
from contracts import GameSpec, Predicate  # noqa: E402
from game_environment.beliefs import expected_information_gain_bits  # noqa: E402
from game_environment.environment import TableGameEnvironment  # noqa: E402
from game_environment.manifests import load_manifest, to_game_spec  # noqa: E402
from game_environment.profiles import load_audit  # noqa: E402
from parser.deterministic import QuestionIDParser  # noqa: E402
from rl_pipeline.rollout import _question_label  # noqa: E402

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


def single(text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids) == 1, (text, ids)
    return ids[0]


FIRST = [("Q", single("Q")), ("Q", single(" Q")), ("G", single("G")), ("G", single(" G"))]
DIGIT = [single(str(d)) for d in range(10)]
SKIP_BELOW = 1e-4  # first-token branches below this are not walked; their mass is recorded

SYSTEM = (
    "You are playing an animal deduction game. Reply to every message with exactly one "
    "action ID and nothing else: Q followed by a question number asks that question; "
    "G followed by a candidate number is your one guess."
)


def structured(game: GameSpec) -> str:
    """C2's user message: identical to sampled_groups_probe.py."""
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


def feedback_body(wording: str, question: int, answer: str, remaining: int) -> str:
    if wording == "current":
        said = answer
    else:
        said = f"Q{question} ({_question_label(catalog[question])}) {answer}"
    return f"Environment: {said}. Moves remaining: {remaining}.\nNext action:"


def holds(attrs: dict, predicate: Predicate) -> bool:
    return (attrs[predicate.attribute] == predicate.value) ^ predicate.negated


def forced_questions(game: GameSpec, k: int) -> tuple[list[int], list[str], list[int], list[str]]:
    """Ask k questions in the real environment; return them, the true answers, the G indices
    still consistent after the last answer, and the moves remaining after each question."""
    env = TableGameEnvironment()
    observation = env.reset(game)
    names = list(game.candidates)
    asked: list[int] = []
    answers: list[str] = []
    remaining: list[int] = []
    for _ in range(k):
        survivors = sorted(env.remaining)
        gains = [
            -1.0 if i in asked else expected_information_gain_bits(
                [holds(game.candidates[c], q) for c in survivors]
            )
            for i, q in enumerate(catalog)
        ]
        best = max(range(len(catalog)), key=lambda i: (gains[i], -i))
        parsed = parser.parse_batch([f"Q{best}"], [observation])[0]
        assert parsed.status == "valid"
        step = env.step(parsed)
        observation = step.observation
        assert step.transition.feedback in ("yes", "no")
        asked.append(best)
        answers.append(step.transition.feedback)
        remaining.append(observation.moves_remaining)
    survivors_g = sorted(names.index(c) for c in env.remaining)
    return asked, answers, survivors_g, remaining


def transcript(game: GameSpec, asked, shown, remaining, wording) -> tuple[list[int], list[int]]:
    """Token IDs as play_games would build them (prompt, then per move the action tokens,
    <|im_end|> and the encoded feedback turn), checked against the chat template."""
    prompt = tok.encode(
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": structured(game)}],
            tokenize=False, add_generation_prompt=True,
        ),
        add_special_tokens=False,
    )
    history: list[int] = []
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": structured(game)}]
    for question, answer, left in zip(asked, shown, remaining, strict=True):
        body = feedback_body(wording, question, answer, left)
        action = tok.encode(f"Q{question}", add_special_tokens=False)
        assert action[0] == single("Q") and all(t in DIGIT for t in action[1:])
        history += action + [IM_END] + tok.encode(
            f"\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
        )
        messages += [{"role": "assistant", "content": f"Q{question}"}, {"role": "user", "content": body}]
    rendered = tok.encode(
        tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        add_special_tokens=False,
    )
    assert rendered == prompt + history, "transcript differs from the chat template"
    return prompt, history


def forward(rows: list[list[int]], cache):
    out = model(input_ids=torch.tensor(rows), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1].float().log_softmax(-1), out.past_key_values


def clean_action_probs(cache, logp0: torch.Tensor, n_candidates: int) -> tuple[dict[str, float], float]:
    """Exact probability of each clean action "<letter><digits><|im_end|>"."""
    limits = {"Q": len(catalog), "G": n_candidates}
    mass: dict[str, float] = {}
    skipped = 0.0
    for letter, first in FIRST:
        p_first = float(logp0[first].exp())
        if p_first < SKIP_BELOW:
            skipped += p_first
            continue
        logp1, cache1 = forward([[first]], copy.deepcopy(cache))
        logp1 = logp1[0]
        two_digit = []
        for chunk in (range(0, 5), range(5, 10)):
            ds = list(chunk)
            cache2 = copy.deepcopy(cache1)
            cache2.batch_repeat_interleave(len(ds))
            logp2, _ = forward([[DIGIT[d]] for d in ds], cache2)
            del cache2
            for r, d in enumerate(ds):
                p_d = p_first * float(logp1[DIGIT[d]].exp())
                if d < limits[letter]:
                    key = f"{letter}{d}"
                    mass[key] = mass.get(key, 0.0) + p_d * float(logp2[r, IM_END].exp())
                for e in range(10):
                    if d >= 1 and 10 * d + e < limits[letter]:
                        two_digit.append((d, e, p_d * float(logp2[r, DIGIT[e]].exp())))
        for start in range(0, len(two_digit), 5):
            chunk3 = two_digit[start : start + 5]
            cache3 = copy.deepcopy(cache1)
            cache3.batch_repeat_interleave(len(chunk3))
            logp3, _ = forward([[DIGIT[d], DIGIT[e]] for d, e, _ in chunk3], cache3)
            del cache3
            for r, (d, e, p_de) in enumerate(chunk3):
                key = f"{letter}{10 * d + e}"
                mass[key] = mass.get(key, 0.0) + p_de * float(logp3[r, IM_END].exp())
        del cache1
    return mass, skipped


LOG = OUT.with_suffix(".log")


def say(message: str) -> None:
    """Print and append to a UTF-8 log next to the output, whatever the shell does."""
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


sys.excepthook = lambda kind, value, tb: say("CRASH\n" + "".join(traceback.format_exception(kind, value, tb)))
say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
done = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done.add((r["variant"], r["game_id"], r["k"], r["wording"], r["answers"]))
checked = False
rows = [r for r in manifest if r["split"] == "dev" and r["candidate_count"] == 16][:N]
with torch.no_grad():
    for variant in ("named", "anonymous"):
        started = time.perf_counter()
        for row in rows:
            game = to_game_spec(row, profiles, schema, variant=variant, max_moves=20)
            prompt_cache = None
            for k in (1, 3, 5):
                asked, truth, survivors, remaining = forced_questions(game, k)
                flipped = ["no" if a == "yes" else "yes" for a in truth]
                for wording in ("current", "restated"):
                    for answers, shown in (("true", truth), ("flipped", flipped)):
                        if (variant, game.game_id, k, wording, answers) in done:
                            continue
                        prompt, history = transcript(game, asked, shown, remaining, wording)
                        if prompt_cache is None:
                            _, prompt_cache = forward([prompt], None)
                        logp0, cache = forward([history], copy.deepcopy(prompt_cache))
                        mass, skipped = clean_action_probs(cache, logp0[0], len(game.candidates))
                        del cache
                        check = {}
                        if not checked:
                            # Independent check of the tree walk: score the most likely action
                            # (both spellings of its letter) with full forward passes over the
                            # whole transcript, no cache.
                            top = max(mass, key=mass.get)
                            full = 0.0
                            for letter_token in (single(top[0]), single(" " + top[0])):
                                tail = [letter_token] + [DIGIT[int(c)] for c in top[1:]] + [IM_END]
                                ids = prompt + history + tail
                                logits = model(input_ids=torch.tensor([ids]), logits_to_keep=len(tail) + 1).logits[0, :-1]
                                picked = logits.float().log_softmax(-1).gather(-1, torch.tensor(tail)[:, None])
                                full += float(picked.sum().exp())
                            check = {"check_action": top, "check_full_forward": full, "check_tree": mass[top]}
                            say(f"check: {check}")
                            checked = True
                        record = {
                            "variant": variant, "game_id": game.game_id, "k": k,
                            "wording": wording, "answers": answers,
                            "asked": asked, "true_answers": truth, "shown_answers": shown,
                            "survivors_true": survivors,
                            "target": list(game.candidates).index(game.target_id),
                            "n_candidates": len(game.candidates),
                            "prompt_tokens": len(prompt), "history_tokens": len(history),
                            "skipped_first_token_mass": skipped,
                            "mass": mass, **check,
                        }
                        with OUT.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(record) + "\n")
            del prompt_cache
        say(f"{variant} | {time.perf_counter() - started:.0f}s")
say("DONE")
