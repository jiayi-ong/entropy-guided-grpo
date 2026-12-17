"""Diagnostic probe (throwaway): first-move greedy action of the base model.

Varies one factor at a time: table size (8/16/32 rows) in the current raw-text
format, and raw text vs Qwen chat template at 16 rows. Named and anonymous variants.
The 8-row tables are the same dev games cut to the target plus the first 7 others.
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
N = int(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))

from baselines_sft.catalog import question_catalog  # noqa: E402
from contracts import GameSpec, Observation  # noqa: E402
from game_environment.manifests import load_manifest, to_game_spec  # noqa: E402
from game_environment.profiles import load_audit  # noqa: E402
from parser.deterministic import QuestionIDParser  # noqa: E402
from rl_pipeline.rollout import public_prompt  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float32)
model.eval()
profiles, schema = load_audit(REPO / "data/processed/uci_zoo/profile_audit.json")
catalog = question_catalog(schema)
parser = QuestionIDParser(catalog)
rows = list(load_manifest(REPO / "data/manifests/uci_zoo/games.jsonl"))


def dev_games(count: int, variant: str) -> list[GameSpec]:
    picked = [r for r in rows if r["split"] == "dev" and r["candidate_count"] == count][:N]
    return [to_game_spec(r, profiles, schema, variant=variant, max_moves=20) for r in picked]


def cut_to_eight(game: GameSpec) -> GameSpec:
    others = [k for k in game.candidates if k != game.target_id][:7]
    keep = [k for k in game.candidates if k == game.target_id or k in others]
    return GameSpec(game.game_id, {k: game.candidates[k] for k in keep}, game.target_id, game.max_moves)


def run(fmt: str, games: list[GameSpec]) -> list[dict]:
    texts = [public_prompt(g, catalog=catalog) for g in games]
    if fmt == "chat":
        texts = [
            tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
            for t in texts
        ]
    encoded = [tok.encode(t, add_special_tokens=False) for t in texts]
    width = max(map(len, encoded))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(e)) + e for e in encoded])
    mask = torch.tensor([[0] * (width - len(e)) + [1] * len(e) for e in encoded])
    with torch.inference_mode():
        # Same explicit config as TransformersPolicy (greedy branch): nothing is inherited
        # from the model repo's generation_config.json (which sets repetition_penalty=1.1).
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            generation_config=GenerationConfig(
                do_sample=False, max_new_tokens=8, top_k=None, top_p=1.0, use_cache=True,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                return_dict_in_generate=True, output_scores=True,
            ),
        )
    first = torch.softmax(out.scores[0].float(), dim=-1)
    results = []
    for i, g in enumerate(games):
        gen = out.sequences[i, width:].tolist()
        if tok.eos_token_id in gen:
            gen = gen[: gen.index(tok.eos_token_id) + 1]
        three = tok.decode(gen[:3], skip_special_tokens=True)
        whole = tok.decode(gen, skip_special_tokens=True)
        obs = Observation(g.game_id, g.candidates, (), g.max_moves)
        top = torch.topk(first[i], 5)
        results.append({
            "game_id": g.game_id,
            "prompt_tokens": len(encoded[i]),
            "first3": three,
            "first3_status": parser.parse_batch([three], [obs])[0].status,
            "upto8": whole,
            "upto8_status": parser.parse_batch([whole], [obs])[0].status,
            "ended_with_eos": tok.eos_token_id in gen,
            "p_first_Q": float(first[i, tok.convert_tokens_to_ids("Q")]),
            "p_first_G": float(first[i, tok.convert_tokens_to_ids("G")]),
            "top5_first": [(tok.decode([t]), round(float(p), 3)) for p, t in zip(top.values, top.indices)],
        })
    return results


conditions = [("raw", 16), ("raw", 8), ("raw", 32), ("chat", 16), ("chat", 8), ("chat", 32)]
for fmt, size in conditions:
    for variant in ("named", "anonymous"):
        games = dev_games(32 if size == 32 else 16, variant)
        if size == 8:
            games = [cut_to_eight(g) for g in games]
        started = time.perf_counter()
        for r in run(fmt, games):
            r.update(format=fmt, rows=size, variant=variant)
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
        print(fmt, size, variant, f"{time.perf_counter() - started:.0f}s", flush=True)
