"""Summarize feedback_wording.jsonl: does the model use the answers, and does restating help?

Per condition (exact probabilities of clean actions):
  guess_consistency: share of the guess probability on candidates consistent with the TRUE
      answers. Chance is |consistent| / 16.
  answer_effect: guess_consistency when shown the true answers minus when shown flipped
      answers (same questions, same game). Zero means the answers are ignored.
  repeat_share: share of the question probability on questions already asked.
Paired comparison: restated minus current answer_effect, per (variant, game), with a
bootstrap 95% interval over those pairs.
Args: feedback_wording.jsonl
"""

import collections
import json
import statistics
import sys

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
check = [r for r in rows if "check_tree" in r]
if check:
    c = check[0]
    print(f"tree-walk check on {c['check_action']}: tree {c['check_tree']:.6f}, full forward {c['check_full_forward']:.6f}")


def metrics(r: dict) -> dict:
    mass = r["mass"]
    guess = sum(v for k, v in mass.items() if k.startswith("G"))
    question = sum(v for k, v in mass.items() if k.startswith("Q"))
    consistent = sum(mass.get(f"G{i}", 0.0) for i in r["survivors_true"])
    repeated = sum(mass.get(f"Q{i}", 0.0) for i in r["asked"])
    return {
        "p_valid": guess + question,
        "p_guess": guess,
        "consistency": consistent / guess if guess > 0 else float("nan"),
        "chance": len(r["survivors_true"]) / r["n_candidates"],
        "target_share": mass.get(f"G{r['target']}", 0.0) / guess if guess > 0 else float("nan"),
        "repeat_share": repeated / question if question > 0 else float("nan"),
        "skipped": r["skipped_first_token_mass"],
    }


by_key = {(r["variant"], r["game_id"], r["k"], r["wording"], r["answers"]): metrics(r) for r in rows}
variants = sorted({r["variant"] for r in rows})
ks = sorted({r["k"] for r in rows})
games = sorted({r["game_id"] for r in rows})
print(f"{len(rows)} conditions, {len(games)} games, variants {variants}, max skipped first-token mass "
      f"{max(m['skipped'] for m in by_key.values()):.4f}")


def mean(values: list[float]) -> float:
    values = [v for v in values if v == v]
    return statistics.mean(values) if values else float("nan")


def bootstrap(diffs: list[float], seed: int = 0, n: int = 10_000) -> tuple[float, float]:
    data = np.array(diffs)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), size=(n, len(data)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


for scope in [variants] + [[v] for v in variants]:
    print(f"\n== {' + '.join(scope)}")
    print(f"{'K':>2} {'wording':9} {'P(valid)':>8} {'P(guess)':>8} {'consist. true':>13} {'consist. flip':>13} "
          f"{'answer effect':>13} {'chance':>6} {'target share':>12} {'repeat share':>12}")
    for k in ks:
        for wording in ("current", "restated"):
            keys = [(v, g, k, wording) for v in scope for g in games if (v, g, k, wording, "true") in by_key]
            t = [by_key[key + ("true",)] for key in keys]
            f = [by_key[key + ("flipped",)] for key in keys if key + ("flipped",) in by_key]
            effect = [by_key[key + ("true",)]["consistency"] - by_key[key + ("flipped",)]["consistency"]
                      for key in keys if key + ("flipped",) in by_key]
            print(f"{k:>2} {wording:9} {mean([m['p_valid'] for m in t]):8.3f} {mean([m['p_guess'] for m in t]):8.3f} "
                  f"{mean([m['consistency'] for m in t]):13.3f} {mean([m['consistency'] for m in f]):13.3f} "
                  f"{mean(effect):+13.3f} {mean([m['chance'] for m in t]):6.3f} "
                  f"{mean([m['target_share'] for m in t]):12.3f} {mean([m['repeat_share'] for m in t]):12.3f}")
    for k in ks:
        diffs = []
        for v in scope:
            for g in games:
                keys = [(v, g, k, w, a) for w in ("current", "restated") for a in ("true", "flipped")]
                if all(key in by_key for key in keys):
                    effect = {w: by_key[(v, g, k, w, "true")]["consistency"] - by_key[(v, g, k, w, "flipped")]["consistency"]
                              for w in ("current", "restated")}
                    diffs.append(effect["restated"] - effect["current"])
        diffs = [d for d in diffs if d == d]
        if diffs:
            low, high = bootstrap(diffs)
            print(f"   K={k}: restated minus current answer effect {statistics.mean(diffs):+.3f} "
                  f"(95% bootstrap {low:+.3f} to {high:+.3f}), restated larger in {sum(d > 0 for d in diffs)}/{len(diffs)} pairs")

guess_totals = [sum(v for k, v in r["mass"].items() if k.startswith("G")) for r in rows]
first_rows = mean([sum(r["mass"].get(f"G{i}", 0.0) for i in range(5)) / g for r, g in zip(rows, guess_totals, strict=True)])
last_rows = mean([sum(r["mass"].get(f"G{i}", 0.0) for i in range(10, 16)) / g for r, g in zip(rows, guess_totals, strict=True)])
print(f"\nFirst-rows bias, all conditions: guess probability on G0-G4 {first_rows:.3f} (uniform 0.312), "
      f"on G10-G15 {last_rows:.3f} (uniform 0.375)")

print("\nMost likely actions, named, K=3, first 3 games (true answers):")
for g in games[:3]:
    for wording in ("current", "restated"):
        r = next((r for r in rows if (r["variant"], r["game_id"], r["k"], r["wording"], r["answers"]) == ("named", g, 3, wording, "true")), None)
        if r:
            top = sorted(r["mass"].items(), key=lambda kv: -kv[1])[:4]
            print(f"   {g} {wording:9} consistent G{r['survivors_true']} asked Q{r['asked']}: "
                  + ", ".join(f"{a} {p:.2f}" for a, p in top))
counts = collections.Counter((r["variant"], r["k"], r["wording"], r["answers"]) for r in rows)
assert len(set(counts.values())) == 1, f"unbalanced conditions: {counts}"
