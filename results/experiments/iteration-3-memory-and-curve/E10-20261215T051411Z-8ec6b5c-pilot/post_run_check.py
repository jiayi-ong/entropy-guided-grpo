"""E10 post-run checks (2026-12-15), cited in this folder's decision.md.

E10's Eq. E10.3 assumed that a loss at move 20 ran out of moves (assumption 2). E4's turn log
records each game's end reason. This script:
1. checks that assumption, and recomputes the two affected predictions with the exact end
   reasons, after reproducing the run's own values under the assumption;
2. compares arm B's advantages under the sampled and the expected outcome (cosine and size);
3. checks Eq. E10.2's chance of 1/|C| for a guess, and whether one game's siblings name the
   same candidate.

None of these numbers is printed by the E10 notebook. Check 1 and the guessed names in check 3
need E4's per-move log, which is not one of E10's inputs.

Source. Both input files come from one E4 run, E4-20261209T074737Z-163ad0f-pilot (iteration 2,
run on Colab at commit 163ad0f). Its last cell exported the whole run folder as
    egrpo-shared/E4/20261209T074737Z-163ad0f-pilot.zip
in the shared Drive folder. This zip is not registered in shared.json, so the two files are
checked by their own sha256 below. On 2026-12-15 the script read an extracted copy of that
zip on the user's machine, temp/E4-20261209T074737Z-163ad0f-pilot/ (temp/ is not tracked).
- samples/siblings.jsonl: 200 dev games x 8 samples, the rows E10 reads. Its sha256 equals
  the one in this run's inputs.json, where E10 read it from the registered e4_siblings zip.
- sample_turns.jsonl: one row per move of every sample above (with its end reason and parsed
  action), plus timing rows, which are skipped.

Run from the repository root, with the extracted E4 run folder as the argument:
    python results/explore/iteration-3-memory-and-curve/E10-20261215T051411Z-8ec6b5c-pilot/post_run_check.py temp/E4-20261209T074737Z-163ad0f-pilot
"""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

E4_RUN = Path(sys.argv[1])
SIBLINGS = E4_RUN / "samples" / "siblings.jsonl"
TURNS = E4_RUN / "sample_turns.jsonl"
SIBLINGS_SHA256 = "7a08c56bd26dcfa3cca378c294f5d6fe5d9bc8247cb1e0a710cc9069b1fa8a78"  # inputs.json
TURNS_SHA256 = "99b7ef2558ae095a3160e08975036287160af2ad58e5f3c8c63296e76dbd7b6c"
assert hashlib.sha256(SIBLINGS.read_bytes()).hexdigest() == SIBLINGS_SHA256, "Not E10's input."
assert hashlib.sha256(TURNS.read_bytes()).hexdigest() == TURNS_SHA256, "Another turn log."

# E10's settings at the run (config.json): c, lambda, groups of 4, 8 samples per game.
K, G, C, LAMBDA0, MAX_MOVES, H0 = 8, 4, 0.01, 0.2, 20, 4.0

rows = [json.loads(line) for line in SIBLINGS.open(encoding="utf-8")]
last: dict[str, dict] = {}
for line in TURNS.open(encoding="utf-8"):
    turn = json.loads(line)
    if "rollout_id" not in turn:  # timing events
        continue
    seen = last.get(turn["rollout_id"])
    if seen is None or turn["turn_index"] >= seen["turn_index"]:
        last[turn["rollout_id"]] = turn
REASON = np.array(
    [last[f"e4-{r['game_id']}-{r['sibling']}"]["transition"]["end_reason"] for r in rows]
)
WIN = np.array([r["success"] for r in rows])
MOVES = np.array([r["moves"] for r in rows])
assert (WIN == (REASON == "correct_guess")).all(), "The two files line up sample by sample."
TERM = {arm: np.array([r["components"][arm]["information"] for r in rows]) for arm in "IU"}
LEFT = np.round(2 ** (H0 * (1 - TERM["U"] / LAMBDA0)))  # Eq. E10.3

print("End reasons:", dict(Counter(REASON.tolist())))
at_20 = ~WIN & (MOVES == MAX_MOVES)
print(
    f"Losses at move {MAX_MOVES}: {int(at_20.sum())}, of which",
    dict(Counter(REASON[at_20].tolist())),
)


def mixed(blocks: np.ndarray) -> np.ndarray:
    return blocks.any(axis=1) & ~blocks.all(axis=1)


in_mixed = np.repeat(mixed(WIN.reshape(-1, G)), G)
for label, part in (("wins", WIN), ("losses", ~WIN)):
    counts = Counter(LEFT[in_mixed & part].astype(int).tolist())
    print(f"Mixed groups, {label} by candidates left at the end:", dict(sorted(counts.items())))


def s_hat(guessed: np.ndarray) -> np.ndarray:
    # Eq. E10.2: 1/|C| for a guess among the |C|; a lost guess with |C| = 1 named a ruled-out one.
    outside = ~WIN & guessed & (LEFT == 1)
    return np.where(guessed & ~outside, 1 / LEFT, 0.0)


def returns(success: np.ndarray) -> dict[str, np.ndarray]:
    speed = success * (1 - C * MOVES) - (1 - success) * C * (MAX_MOVES + 1)
    return {"B": speed, "I": speed + TERM["I"]}


def advantages(values: np.ndarray, only_mixed: bool) -> np.ndarray:
    out = np.zeros(len(values))
    blocks = np.arange(len(values)).reshape(-1, G)
    for block in blocks[mixed(WIN.reshape(-1, G))] if only_mixed else blocks:
        out[block] = values[block] - values[block].mean()
    return out


def distinct(values: dict[str, np.ndarray]) -> float:
    a, b = advantages(values["I"], False), advantages(values["B"], False)
    return 1 - float(a @ b) ** 2 / float((a @ a) * (b @ b))


def luck_share(sampled_b: np.ndarray, expected_b: np.ndarray, games: np.ndarray) -> float:
    """Eq. E10.4 over the given games (repeats allowed, for the bootstrap)."""
    idx = (games[:, None] * K + np.arange(K)).ravel()
    return float(((sampled_b - expected_b)[idx] ** 2).sum() / (sampled_b[idx] ** 2).sum())


SAMPLED = returns(WIN.astype(float))
N_GAMES = len(rows) // K
rng = np.random.default_rng(0)  # E10's seeds.bootstrap
for label, guessed in (
    ("E10 as run (assumption 2)", WIN | (MOVES < MAX_MOVES)),
    ("exact end reasons", REASON != "move_limit"),
):
    sampled_b = advantages(SAMPLED["B"], True)
    expected_b = advantages(returns(s_hat(guessed))["B"], True)
    boots = [
        luck_share(sampled_b, expected_b, rng.integers(0, N_GAMES, N_GAMES)) for _ in range(2000)
    ]
    low, high = np.percentile(boots, [2.5, 97.5])
    ratio = distinct(returns(s_hat(guessed))) / distinct(SAMPLED)
    print(f"{label}: luck share {luck_share(sampled_b, expected_b, np.arange(N_GAMES)):.3f} "
          f"[{low:.3f}, {high:.3f}], distinct-share ratio {ratio:.2f}")  # fmt: skip
assert math.isclose(distinct(SAMPLED), 0.0016369, rel_tol=1e-3), "Reproduces the run's screen row."

# How the expected outcome changes arm B's advantages, with the exact end reasons. Luck and
# decision need not add up: within groups chosen for holding a win and a loss, they point the
# same way, so the squared sizes are compared next to the cosine.
GUESSED = REASON != "move_limit"
sampled_all = advantages(SAMPLED["B"], False)
expected_all = advantages(returns(s_hat(GUESSED))["B"], False)
won_groups = np.repeat(WIN.reshape(-1, G).all(axis=1), G)
for label, part in (("mixed groups", in_mixed), ("all groups", np.ones(len(rows), bool))):
    a, b = sampled_all[part], expected_all[part]
    print(f"{label}: cos(A_B, A_B-expected) {a @ b / math.sqrt((a @ a) * (b @ b)):.3f}, "
          f"sum A_B-expected^2 / sum A_B^2 {(b @ b) / (a @ a):.3f}")  # fmt: skip
won_share = (expected_all[won_groups] ** 2).sum() / (expected_all**2).sum()
print(f"Share of the expected outcome's sum A^2 in all-won groups: {won_share:.3f}")

# Eq. E10.2 sets the chance of a guess among |C| candidates to 1/|C|. Check it over all
# samples, and check whether siblings of one game name the same candidate.
for k in (2, 3):
    at_k = GUESSED & (LEFT == k)
    print(
        f"Guesses with {k} left: {int(at_k.sum())}, won {int((at_k & WIN).sum())} (1/|C| = {1 / k:.2f})"
    )
GAME = np.array([r["game_id"] for r in rows])
NAME = np.array(
    [
        (last[f"e4-{r['game_id']}-{r['sibling']}"]["parse"].get("action") or {}).get("guess_id")
        or ""
        for r in rows
    ]
)
repeated = [g for g in np.unique(GAME) if (GUESSED & (LEFT == 2) & (GAME == g)).sum() >= 2]
same = sum(len(set(NAME[GUESSED & (LEFT == 2) & (GAME == g)])) == 1 for g in repeated)
print(
    f"Games with 2+ guesses at 2 left: {len(repeated)}; every such guess named the same animal: {same}"
)
