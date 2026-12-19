"""E11 fourth-run post-run checks (2026-12-16), cited in this folder's decision.md.

This script:
1. checks the raw files that stay in the run's zip by their sha256;
2. recomputes rho_8 and the distinct share of arms I and B (all groups) for per-game credit and
   both M4 versions, from the raw Gram matrix with the committed library code (Eq. E11.2-E11.4,
   E11.9), and checks them against the saved per_move_screen.jsonl;
3. measures the distinct share of arms I and B at the advantage level on this run's own samples
   (E10's Eq. E10.10: each move's credit, weighted by its token count), to compare with the
   gradients (step 2) and with E10's sixth run (0.083 for sv_task, 0.002 for sv_own);
4. splits arm I's update under sv_task into arm B's update plus the bonus's part, d = g_I - g_B,
   in both spaces: how large d is next to g_B (r), and the cosine between d and g_B (c). The
   distinct share follows from them: r^2 (1 - c^2) / (1 + 2 r c + r^2). In the gradients, r is
   split further into the size of each sample's part (d_i next to v_B,i) and how coherently the
   samples' parts add up (|sum|^2 / sum of |.|^2);
5. reads M4's credit for moves made with 2 candidates left on these new samples, by what the
   move did, next to per-game credit (E10's sixth run: +0.165 for a deciding question, -0.010
   for a wasted one, on its three draws);
6. tests one explanation of step 4 with the sampled tokens' log-probabilities: are the early
   questions, which carry most of the bonus, sampled almost surely (so their gradients are small)?
The notebook prints none of steps 3 to 6.

Source. All inputs come from this run's own zip, exported by its last cell to the shared Drive
folder as
    egrpo-shared/E11/20261216T180348Z-f818244-pilot.zip   (sha256 3f06de7a...)
On 2026-12-16 the script read an extracted copy on the user's machine. The repository keeps only
the run's small files; the Gram matrix, samples.jsonl, per_move.jsonl and sample_turns.jsonl stay
in the zip.

Run from the repository root, with the extracted run folder as the argument:
    uv run python results/explore/iteration-3-memory-and-curve/E11-20261216T180348Z-f818244-pilot/post_run_check.py <extracted run folder>
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from statistical_analysis.gradient_signal import agreement, group_gram

RUN = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
SHA256 = {
    "gram_T1.0.npy": "61a4973a22910733c55bf58002a2d613f144f4d73b979bf43e1f570a331aba50",
    "per_move.jsonl": "e7900a112a3eefe454b1343104e6de41d299a0606c3bd1621a4ecf90177cde34",
    "samples.jsonl": "9b532a110732a61aeeba1046fcdc2824f87e6833ba8a6a2b9a425619b24f3ffc",
    "sample_turns.jsonl": "fbe9eb991b02f61fbe0780a9790df7e8c5a0dc84b4b7774b41b3793aeb41fc9a",
}
G, K, PER_UPDATE = 4, 8, 8  # group size, samples per game, groups per update (shared.json)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# Step 1: the raw files.
for name, expected in SHA256.items():
    assert hashlib.sha256((RUN / name).read_bytes()).hexdigest() == expected, name
print(f"1. {len(SHA256)} raw files match their sha256.")

# Step 2: rho_8 and the distinct shares, from the raw Gram matrix.
H = np.load(RUN / "gram_T1.0.npy")
layout = json.loads((RUN / "gram_layout_T1.0.json").read_text(encoding="utf-8"))
samples = read_jsonl(RUN / "samples.jsonl")
moves = read_jsonl(RUN / "per_move.jsonl")
n = layout["samples"]
assert layout["blocks"] == ["h", "I_sv_own", "B_sv", "I_sv_task"] and H.shape == (4 * n, 4 * n)
assert (
    [s["rollout_id"] for s in samples] == layout["rollout_ids"] == [m["rollout_id"] for m in moves]
)
BLOCK = {name: b * n for b, name in enumerate(layout["blocks"])}
groups = list(np.arange(n).reshape(-1, G))
units = np.array([int(group[0]) // K for group in groups])  # each group's game


def weights(arm: str, credit: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    # Rows of H and their weights, per group: per-game credit weighs h_i by A_i (Eq. E11.2);
    # an M4 block holds v_i, the gradient already weighted per move (Eq. E11.9), so weight 1.
    if credit == "game":
        values = np.array([s["returns"][arm] for s in samples])
        return groups, [values[g] - values[g].mean() for g in groups]
    block = "B_sv" if arm == "B" else f"I_{credit}"
    return [BLOCK[block] + g for g in groups], [np.ones(G)] * len(groups)


def summed(rows: list[np.ndarray], advantages: list[np.ndarray]) -> np.ndarray:
    w = np.zeros(len(H))
    for r, a in zip(rows, advantages, strict=True):
        w[r] += a
    return w


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ H @ b / math.sqrt((a @ H @ a) * (b @ H @ b)))


saved = {
    (r["arm"], r["credit"]): r
    for r in read_jsonl(HERE / "per_move_screen.jsonl")
    if r["selection"] == "all"
}
GRADIENT_SHARE = {}
for credit in ("game", "sv_own", "sv_task"):
    w = {arm: summed(*weights(arm, credit)) for arm in ("I", "B")}
    GRADIENT_SHARE[credit] = 1 - cosine(w["I"], w["B"]) ** 2
    for arm in ("I", "B"):
        rho8 = agreement(
            group_gram(H, *weights(arm, credit)), np.arange(len(groups)), PER_UPDATE, units=units
        )
        assert abs(rho8 - saved[arm, credit]["rho8"]) < 1e-9, (arm, credit)
        print(f"   {credit:8s} arm {arm}: rho_8 = {rho8:.4f}")
    assert abs(GRADIENT_SHARE[credit] - saved["I", credit]["distinct_share_I_B"]) < 1e-9, credit
print("2. rho_8 and the distinct shares match the saved rows to within 1e-9.")


# Step 3: the distinct share at the advantage level, on these samples (Eq. E10.10).
def per_game_credit(arm: str) -> list[np.ndarray]:
    values = np.array([s["returns"][arm] for s in samples])
    advantage = np.concatenate([values[g] - values[g].mean() for g in groups])
    return [np.full(len(m["tokens"]), advantage[i]) for i, m in enumerate(moves)]


tokens = np.concatenate([m["tokens"] for m in moves]).astype(float)
CREDIT = {
    ("I", "game"): np.concatenate(per_game_credit("I")),
    ("B", "game"): np.concatenate(per_game_credit("B")),
    **{(arm, c): np.concatenate([m["credit"][f"{arm}_{c}"] for m in moves]) for arm in ("I", "B") for c in ("sv_own", "sv_task")},
}  # fmt: skip


def token_dot(a: np.ndarray, b: np.ndarray) -> float:
    return float((tokens * a * b).sum())


print("3. Distinct share of arms I and B: advantages (these samples) | gradients (step 2)")
for credit in ("game", "sv_own", "sv_task"):
    a, b = CREDIT["I", credit], CREDIT["B", credit]
    share = 1 - token_dot(a, b) ** 2 / (token_dot(a, a) * token_dot(b, b))
    print(f"   {credit:8s} {share:.4f} | {GRADIENT_SHARE[credit]:.4f}")

# Step 4: d = g_I - g_B under sv_task, in both spaces.
print("4. Arm I's sv_task update = arm B's + d: r = |d| / |g_B|, c = cos(d, g_B)")
w_b, w_i = summed(*weights("B", "sv_task")), summed(*weights("I", "sv_task"))
w_d = w_i - w_b
r_grad = math.sqrt((w_d @ H @ w_d) / (w_b @ H @ w_b))
c_grad = cosine(w_d, w_b)
a_b, a_d = CREDIT["B", "sv_task"], CREDIT["I", "sv_task"] - CREDIT["B", "sv_task"]
r_adv = math.sqrt(token_dot(a_d, a_d) / token_dot(a_b, a_b))
c_adv = token_dot(a_d, a_b) / math.sqrt(token_dot(a_d, a_d) * token_dot(a_b, a_b))
for space, r, c in (("advantages", r_adv, c_adv), ("gradients", r_grad, c_grad)):
    share = r**2 * (1 - c**2) / (1 + 2 * r * c + r**2)
    print(f"   {space:10s} r = {r:.3f}, c = {c:+.3f}, so the distinct share is {share:.4f}")
assert (
    abs(
        r_grad**2 * (1 - c_grad**2) / (1 + 2 * r_grad * c_grad + r_grad**2)
        - GRADIENT_SHARE["sv_task"]
    )
    < 1e-9
)
# Per sample: v_B,i is row i of block B_sv, and d_i is row i of block I_sv_task minus it.
per_b = np.array([H[BLOCK["B_sv"] + i, BLOCK["B_sv"] + i] for i in range(n)])
rows_d = [(BLOCK["I_sv_task"] + i, BLOCK["B_sv"] + i) for i in range(n)]
per_d = np.array([H[a, a] - 2 * H[a, b] + H[b, b] for a, b in rows_d])
coherence_b = (w_b @ H @ w_b) / per_b.sum()
coherence_d = (w_d @ H @ w_d) / per_d.sum()
print(f"   gradients, split: each sample's |d_i| / |v_B,i| = {math.sqrt(per_d.sum() / per_b.sum()):.3f} "
      f"(advantages: {r_adv:.3f}); coherence of the sum: arm B {coherence_b:.2f}, d {coherence_d:.2f}")  # fmt: skip

# Step 5: credit of moves made with 2 left, by what the move did.
print("5. Moves made with 2 left (arm B): count, mean and SD of the credit, M4 | per-game")
game_b = per_game_credit("B")
kinds: dict[str, list[tuple[float, float]]] = {
    "leaves 1 (deciding)": [],
    "leaves 2": [],
    "ends the game": [],
}
for m, per_game in zip(moves, game_b, strict=True):
    sizes = m["state_sizes"]
    for t, k in enumerate(sizes):
        if k != 2:
            continue
        kind = (
            "ends the game"
            if t == len(sizes) - 1
            else ("leaves 1 (deciding)" if sizes[t + 1] == 1 else "leaves 2")
        )
        kinds[kind].append((m["credit"]["B_sv_own"][t], float(per_game[t])))
for kind, pairs in kinds.items():
    m4, pg = np.array(pairs).T
    print(
        f"   {kind:20s} {len(pairs):4d}   M4 {m4.mean():+.3f} (SD {m4.std():.3f}) | per-game {pg.mean():+.3f} (SD {pg.std():.3f})"
    )

# Step 6: surprisal of the sampled move (-log-probability, summed over its tokens), by move kind
# and candidates left.
turns = [r for r in read_jsonl(RUN / "sample_turns.jsonl") if r.get("transition")]
print("6. Surprisal of the sampled move: count, mean, and the share whose every token had p > 0.99")
buckets: dict[tuple[str, str], list[tuple[float, float]]] = {}
for r in turns:
    t, logprobs = r["transition"], np.array(r["generated"]["logprobs"])
    if t["end_reason"] in ("correct_guess", "wrong_guess"):
        kind = "guess"
    else:
        kind = "question" if t["information_eligible"] else "other"
    k = t["surviving_before"]
    left = "16" if k == 16 else "9-15" if k >= 9 else "3-8" if k >= 3 else str(k)
    buckets.setdefault((kind, left), []).append((-logprobs.sum(), float(np.exp(logprobs).min())))
for (kind, left), values in sorted(
    buckets.items(), key=lambda item: (item[0][0], -int(item[0][1].split("-")[0]))
):
    v = np.array(values)
    print(
        f"   {kind:8s} k = {left:5s} {len(v):5d}   {v[:, 0].mean():.3f}   {(v[:, 1] > 0.99).mean():.2f}"
    )
