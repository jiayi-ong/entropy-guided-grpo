"""E11 post-run checks (2026-12-15), cited in this folder's decision.md.

None of these numbers is printed by the E11 notebook. This script:
1. recomputes rho_8 and its jackknife SE from the raw per-game Gram matrices, with its own
   code (Eq. E11.1-E11.3), and checks them against the run's screen.jsonl;
2. gives the uncertainty of the differences the notebook reports only as two separate numbers:
   - expected-outcome minus sampled-outcome scoring, on the same samples (paired jackknife over
     games);
   - groups with a win and a loss minus all groups, on the same games (paired);
   - T = 1.3 or 1.6 minus T = 1.0 (independent samples);
3. pools E11's rho_8 at T = 1 with E4's (inverse-variance weights), for all groups and for
   groups with a win and a loss only;
4. counts the play behind the record's reading of temperature.

Source. All inputs come from this run's own zip, exported by its last cell to the shared Drive
folder as
    egrpo-shared/E11/20261215T051847Z-8ec6b5c-pilot.zip   (sha256 20158283...)
On 2026-12-15 the script read an extracted copy on the user's machine. The repository keeps
only the run's small files; samples.jsonl (758 KB) and the three trajectory_gram_T*.npy files
(1.2 MB each) stay in the zip, so each is checked by its sha256 below.

Run from the repository root, with the extracted run folder as the argument:
    python results/explore/iteration-3-memory-and-curve/E11-20261215T051847Z-8ec6b5c-pilot/post_run_check.py <extracted run folder>
"""

import hashlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1])
SHA256 = {
    "samples.jsonl": "2985b92907df0908eb73afdd09590d203f4ee2098a9f17eae3921adfb64e73ae",
    "trajectory_gram_T1.0.npy": "ce2b2b523d763ff66f0acd2ff5b8b1ba96fa1ee65d2ec21c88354a322ce1b3f0",
    "trajectory_gram_T1.3.npy": "6dcbab3fe5a12638c852708c0266747e743dd8e9c6ac4b5ede34885c1a444074",
    "trajectory_gram_T1.6.npy": "0ce52434c11cf5bc61059f2ab6c8e0ad9ad4771521200a5bc02bb1f6f186a094",
    "screen.jsonl": "efcf51ee21c0a6d2afbf2f1f9414bd42e9db24b2a7bfb25214296b6f4a959650",
}
for name, digest in SHA256.items():
    assert hashlib.sha256((RUN / name).read_bytes()).hexdigest() == digest, f"Another {name}."

K, G, PER_UPDATE = 8, 4, 8  # samples per game, group size, groups per update (config.json)
TEMPERATURES = (1.0, 1.3, 1.6)
# E4 iteration 3 (64 games), as E10 recomputed them: gradient_signal.json in E10's record.
E4 = {"all": (0.130127, 0.18952 / 1.96), "mixed": (0.502601, 0.406083 / 1.96)}

rows = [json.loads(line) for line in (RUN / "samples.jsonl").open(encoding="utf-8")]
screen = [json.loads(line) for line in (RUN / "screen.jsonl").open(encoding="utf-8")]


def layout(t: float, arm: str, selection: str) -> tuple[np.ndarray, np.ndarray]:
    """Group Gram matrix (Eq. E11.2) and each group's game, for groups of 4."""
    part = [r for r in rows if r["temperature"] == t]
    assert [r["sibling"] for r in part] == [i % K for i in range(len(part))], "game by game"
    values = np.array([r["returns"][arm] for r in part])
    wins = np.array([r["success"] for r in part]).reshape(-1, G)
    blocks = np.arange(len(part)).reshape(-1, G)
    if selection == "mixed":
        blocks = blocks[wins.any(axis=1) & ~wins.all(axis=1)]
    weights = np.zeros((len(blocks), len(part)))
    for k, block in enumerate(blocks):
        weights[k, block] = values[block] - values[block].mean()  # no scaling (dr_grpo)
    gram = np.load(RUN / f"trajectory_gram_T{t}.npy")
    return weights @ gram @ weights.T, blocks[:, 0] // K


def rho8(gram: np.ndarray, games: np.ndarray, keep: np.ndarray) -> float:
    """Eq. E4.8, with the signal from pairs of groups of different games (Eq. E11.3)."""
    sub, unit = gram[np.ix_(keep, keep)], games[keep]
    signal = sub[unit[:, None] != unit[None, :]].mean()
    noise = np.diag(sub).mean() - signal
    return float(signal / (signal + noise / PER_UPDATE))


def jackknife(statistic: Callable[[np.ndarray], float], games: np.ndarray) -> float:
    """Delete-one-game jackknife SE of statistic(games kept)."""
    values = np.array([statistic(games[games != g]) for g in games])
    n = len(values)
    return float(math.sqrt((n - 1) / n * ((values - values.mean()) ** 2).sum()))


def estimate(t: float, arm: str, selection: str) -> tuple[float, float]:
    gram, games = layout(t, arm, selection)

    def stat(kept: np.ndarray) -> float:
        return rho8(gram, games, np.isin(games, kept))

    return stat(np.unique(games)), jackknife(stat, np.unique(games))


# 1. Recompute, and compare with the run's screen.
print("1. rho_8 recomputed (groups of 4), against screen.jsonl")
for t in TEMPERATURES:
    for arm in ("I", "B", "I_expected", "B_expected"):
        for selection in ("all", "mixed"):
            value, se = estimate(t, arm, selection)
            [saved] = [s for s in screen if (s["temperature"], s["arm"], s["G"], s["selection"])
                       == (t, arm, G, selection)]  # fmt: skip
            assert math.isclose(value, saved["rho8"], abs_tol=1e-6), (t, arm, selection)
            assert math.isclose(se, saved["rho8_se"], abs_tol=1e-6), (t, arm, selection)
print("   all 24 rows match (rho_8 and SE within 1e-6)")


def paired(t: float, left: tuple[str, str], right: tuple[str, str]) -> tuple[float, float]:
    """rho_8(left) - rho_8(right) on the same games, with a paired jackknife over games."""
    a, b = layout(t, *left), layout(t, *right)

    def stat(kept: np.ndarray) -> float:
        return rho8(a[0], a[1], np.isin(a[1], kept)) - rho8(b[0], b[1], np.isin(b[1], kept))

    games = np.intersect1d(a[1], b[1])  # the games both layouts train on
    return stat(games), jackknife(stat, games)


print("2. Differences (value, 95% interval)")
for t in TEMPERATURES:
    for arm in ("I", "B"):
        for selection in ("all", "mixed"):
            d, se = paired(t, (f"{arm}_expected", selection), (arm, selection))
            print(f"   T = {t}, {arm}_expected - {arm}, {selection}: {d:+.3f} "
                  f"[{d - 1.96 * se:+.3f}, {d + 1.96 * se:+.3f}]")  # fmt: skip
    d, se = paired(t, ("I", "mixed"), ("I", "all"))
    print(f"   T = {t}, arm I, mixed - all: {d:+.3f} [{d - 1.96 * se:+.3f}, {d + 1.96 * se:+.3f}]")
base, base_se = estimate(1.0, "I", "all")
for t in TEMPERATURES[1:]:
    for selection in ("all", "mixed"):
        value, se = estimate(t, "I", selection)
        d, se_d = value - base, math.sqrt(se**2 + base_se**2)
        print(f"   arm I, T = {t} {selection} - T = 1.0 all: {d:+.3f} "
              f"[{d - 1.96 * se_d:+.3f}, {d + 1.96 * se_d:+.3f}]")  # fmt: skip

print("3. T = 1, arm I, groups of 4: E11 pooled with E4 (inverse-variance weights)")
for selection in ("all", "mixed"):
    e4, e4_se = E4[selection]
    e11, e11_se = estimate(1.0, "I", selection)
    w = np.array([1 / e4_se**2, 1 / e11_se**2])
    pooled = float(w @ np.array([e4, e11]) / w.sum())
    pooled_se = float(1 / math.sqrt(w.sum()))
    z = (e4 - e11) / math.hypot(e4_se, e11_se)
    print(f"   {selection}: E4 {e4:.3f} (SE {e4_se:.3f}), E11 {e11:.3f} (SE {e11_se:.3f}), z = {z:.2f}; "
          f"pooled {pooled:.3f} [{pooled - 1.96 * pooled_se:.3f}, {pooled + 1.96 * pooled_se:.3f}]")  # fmt: skip
    if selection == "all":
        # Eq. E4.8: rho_8 = 1 / (1 + B_noise / 8), so B_noise = 8 (1 / rho_8 - 1) groups.
        for label, value in (("pooled", pooled), ("upper 95% end", pooled + 1.96 * pooled_se)):
            print(f"   B_noise at the {label} rho_8: {8 * (1 / value - 1):.0f} groups per update")

# 4. Play counts behind the record's reading of temperature (samples.jsonl). "Other" moves are
# neither a new valid question nor a guess: invalid, unparsed or repeated moves.
print("4. Play by temperature")
for t in TEMPERATURES:
    part = [r for r in rows if r["temperature"] == t]
    lost = [r for r in part if not r["success"]]
    with_other = sum(r["other_moves"] > 0 for r in lost)
    at_two = sum(r["questions_at_two_left"] for r in part)
    zero = sum(r["zero_eig_at_two_left"] for r in part)
    print(f"   T = {t}: {with_other} of {len(lost)} lost games hold an other move; at 2 left, "
          f"{zero} of {at_two} new questions had zero EIG ({zero / len(part):.2f} per game)")  # fmt: skip
