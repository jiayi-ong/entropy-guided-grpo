"""E11 second-run post-run checks (2026-12-15), cited in this folder's decision.md.

This script:
1. checks that each Gram matrix has its own row map (gram_layout_T*.json), whose rows are that
   temperature's samples in order, with 5 blocks of 384 rows;
2. recomputes section 7 (the per-move credit screen) from the raw Gram matrices, with its own
   code (Eq. E11.2-E11.4, E11.9 and E11.10), and checks every row of per_move_screen.jsonl;
3. measures how far each per-move method turns the update away from per-game credit: the
   cosine between the two batch gradients of one arm on the same samples (Eq. E11.4 with the
   method's weights against the per-game weights). The notebook does not print this;
4. compares per-game rho_8 (arm I, groups of 4) with E11's first run, which played the same 48
   games at the same temperatures with another sampler seed, and with E4 at T = 1.

Source. All inputs come from this run's own zip, exported by its last cell to the shared Drive
folder as
    egrpo-shared/E11/20261215T203138Z-ac4acad-pilot.zip   (sha256 616da220...)
On 2026-12-15 the script read an extracted copy on the user's machine. The repository keeps only
the run's small files; samples.jsonl (0.5 MB) and the two gram_T*.npy files (29 MB each) stay in
the zip, so each is checked by its sha256 below. The first run's numbers come from its committed
screen.jsonl, in the sibling folder.

Run from the repository root, with the extracted run folder as the argument:
    python results/explore/iteration-3-memory-and-curve/E11-20261215T203138Z-ac4acad-pilot/post_run_check.py <extracted run folder>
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
    "samples.jsonl": "7b80e6788803b69c9f0a6ac50bfedfbf7d52f64a53ec902f8a7443f846b5c0c4",
    "gram_T1.0.npy": "e3e388eadabf9b1b7718872edd9fa4fdb0e3b777348d5687dd6a4a1ee9c29b18",
    "gram_T1.3.npy": "6f3197e77c03a8bc9f6eae0ca9dee4bb5e122e600e76e6e4f672f245bd192484",
    "per_move_screen.jsonl": "0b5ab7625f2cfb0b9ec9fe40e6d429994f3dc8b6437894bb85c1918d466acbca",
}
for name, digest in SHA256.items():
    assert hashlib.sha256((RUN / name).read_bytes()).hexdigest() == digest, f"Another {name}."
FIRST_RUN = Path(__file__).resolve().parent.parent / "E11-20261215T051847Z-8ec6b5c-pilot"

K, G, PER_UPDATE = 8, 4, 8  # samples per game, group size, groups per update (config.json)
TEMPERATURES = (1.0, 1.3)
BLOCKS = ["h", "I_m1", "B_m1", "I_m2", "B_m2"]  # rows of the Gram matrix, 384 per block
# E4 iteration 3 (64 games, T = 1), as E10 recomputed them: gradient_signal.json in E10's record.
E4 = {"all": (0.130127, 0.18952 / 1.96), "mixed": (0.502601, 0.406083 / 1.96)}

samples = [json.loads(line) for line in (RUN / "samples.jsonl").open(encoding="utf-8")]
saved = [json.loads(line) for line in (RUN / "per_move_screen.jsonl").open(encoding="utf-8")]


def rho8(gram: np.ndarray, games: np.ndarray, keep: np.ndarray) -> float:
    """Eq. E4.8, with the signal from pairs of groups of different games (Eq. E11.3)."""
    sub, unit = gram[np.ix_(keep, keep)], games[keep]
    signal = sub[unit[:, None] != unit[None, :]].mean()
    noise = np.diag(sub).mean() - signal
    return float(signal / (signal + noise / PER_UPDATE))


def b_noise(gram: np.ndarray, games: np.ndarray) -> float:
    """Noise over signal per group, B_noise (Eq. E4.7)."""
    signal = gram[games[:, None] != games[None, :]].mean()
    return float((np.diag(gram).mean() - signal) / signal)


def jackknife(statistic: Callable[[np.ndarray], float], games: np.ndarray) -> float:
    """Delete-one-game jackknife SE of statistic(games kept)."""
    values = np.array([statistic(games[games != g]) for g in games])
    n = len(values)
    return float(math.sqrt((n - 1) / n * ((values - values.mean()) ** 2).sum()))


def cosine(gram: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of the batch gradients with sample weights a and b (Eq. E11.4)."""
    return float(a @ gram @ b / math.sqrt((a @ gram @ a) * (b @ gram @ b)))


print("1. Row maps of the Gram matrices")
GRAMS, PARTS = {}, {}
for t in TEMPERATURES:
    part = [s for s in samples if s["temperature"] == t]
    assert [s["sibling"] for s in part] == [i % K for i in range(len(part))], "game by game"
    layout = json.loads((RUN / f"gram_layout_T{t}.json").read_text(encoding="utf-8"))
    assert layout["blocks"] == BLOCKS and layout["samples"] == len(part) == 384
    assert layout["rollout_ids"] == [s["rollout_id"] for s in part], f"T = {t}: rows differ"
    gram = np.load(RUN / f"gram_T{t}.npy")
    assert gram.shape == (len(BLOCKS) * len(part),) * 2 and np.isfinite(gram).all()
    assert np.allclose(gram, gram.T, rtol=0, atol=1e-9 * np.abs(gram).max()), "not symmetric"
    GRAMS[t], PARTS[t] = gram, part
    print(f"   T = {t}: {len(part)} samples x {len(BLOCKS)} blocks; ids match; symmetric, finite")


def weights(t: float, arm: str, credit: str, groups: np.ndarray) -> np.ndarray:
    """Each group's weights on the Gram matrix's rows (Eq. E11.2 per game, Eq. E11.9 per move)."""
    part, n = PARTS[t], len(PARTS[t])
    w = np.zeros((len(groups), len(BLOCKS) * n))
    for k, group in enumerate(groups):
        if credit == "game":
            values = np.array([part[i]["returns"][arm] for i in group])
            w[k, group] = values - values.mean()  # no scaling (dr_grpo); block "h"
        else:
            w[k, BLOCKS.index(f"{arm}_{credit}") * n + group] = 1.0  # v_i already holds A_{i,t}
    return w


def layout(t: float, selection: str) -> np.ndarray:
    """Groups of 4 (consecutive samples of one game); "mixed" keeps those with a win and a loss."""
    wins = np.array([s["success"] for s in PARTS[t]]).reshape(-1, G)
    groups = np.arange(len(PARTS[t])).reshape(-1, G)
    if selection == "mixed":
        groups = groups[wins.any(axis=1) & ~wins.all(axis=1)]
    return groups


def with_se(statistic: Callable[[np.ndarray], float], games: np.ndarray) -> tuple[float, float]:
    """A statistic of the games kept, on all games, and its jackknife SE over games."""
    units = np.unique(games)
    return statistic(units), jackknife(statistic, units)


def find(rows: list[dict], **keys: object) -> dict:
    """The one row whose fields equal keys."""
    [match] = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    return match


print("2. Section 7 recomputed, against per_move_screen.jsonl")
TURN = {}  # (t, arm, credit) -> cosine with per-game credit, all groups
checked = 0
for t in TEMPERATURES:
    for selection in ("all", "mixed"):
        groups = layout(t, selection)
        games = groups[:, 0] // K
        W = {(arm, c): weights(t, arm, c, groups) for arm in "IB" for c in ("game", "m1", "m2")}
        Gk = {key: w @ GRAMS[t] @ w.T for key, w in W.items()}
        for (arm, credit), gram in Gk.items():
            saved_row = find(saved, temperature=t, selection=selection, arm=arm, credit=credit)
            value, se = with_se(lambda kept, g=gram, u=games: rho8(g, u, np.isin(u, kept)), games)
            share = 1 - cosine(GRAMS[t], W["I", credit].sum(0), W["B", credit].sum(0)) ** 2
            assert math.isclose(value, saved_row["rho8"], abs_tol=1e-6), (t, selection, arm, credit)
            assert math.isclose(se, saved_row["rho8_se"], abs_tol=1e-6), (t, selection, arm, credit)
            assert math.isclose(b_noise(gram, games), saved_row["B_noise"], rel_tol=1e-6)
            assert math.isclose(share, saved_row["distinct_share_I_B"], abs_tol=1e-6)
            if credit != "game":
                # Eq. E11.10: rho_8(method) - rho_8(per-game) on the same groups, paired.
                gain, gain_se = with_se(
                    lambda kept, a=gram, b=Gk[arm, "game"], u=games: (
                        rho8(a, u, np.isin(u, kept)) - rho8(b, u, np.isin(u, kept))
                    ),
                    games,
                )
                assert math.isclose(gain, saved_row["rho8_gain"], abs_tol=1e-6)
                assert math.isclose(gain_se, saved_row["rho8_gain_se"], abs_tol=1e-6)
                if selection == "all":
                    method, game = W[arm, credit].sum(0), W[arm, "game"].sum(0)
                    TURN[t, arm, credit] = cosine(GRAMS[t], method, game)
            checked += 1
print(f"   all {checked} rows match (rho_8, SE, B_noise, distinct share, gain and its SE)")

print("3. How far each method turns the batch update away from per-game credit (all groups)")
for (t, arm, credit), c in TURN.items():
    print(f"   T = {t}, arm {arm}, {credit}: cosine {c:.4f}; new direction {1 - c**2:.3f}")

print("4. Per-game rho_8, arm I, groups of 4: this run against E11's first run (same games)")
first = [json.loads(line) for line in (FIRST_RUN / "screen.jsonl").open(encoding="utf-8")]
for t in TEMPERATURES:
    for selection in ("all", "mixed"):
        a = find(first, temperature=t, arm="I", G=G, selection=selection)
        b = find(saved, temperature=t, arm="I", credit="game", selection=selection)
        d, se = b["rho8"] - a["rho8"], math.hypot(a["rho8_se"], b["rho8_se"])
        print(f"   T = {t}, {selection}: first {a['rho8']:.3f} (SE {a['rho8_se']:.3f}, "
              f"{a['groups']} groups), second {b['rho8']:.3f} (SE {b['rho8_se']:.3f}, "
              f"{b['groups']} groups); difference {d:+.3f} "
              f"[{d - 1.96 * se:+.3f}, {d + 1.96 * se:+.3f}]")  # fmt: skip
print("   within this run, arm I, T = 1.3 minus T = 1.0 all groups (independent samples):")
base = find(saved, temperature=1.0, arm="I", credit="game", selection="all")
for selection in ("all", "mixed"):
    hot = find(saved, temperature=1.3, arm="I", credit="game", selection=selection)
    d, se = hot["rho8"] - base["rho8"], math.hypot(hot["rho8_se"], base["rho8_se"])
    print(f"     T = 1.3 {selection}: {d:+.3f} [{d - 1.96 * se:+.3f}, {d + 1.96 * se:+.3f}]")
print("   T = 1, arm I: E4, the first run and this run, pooled (inverse-variance weights)")
for selection in ("all", "mixed"):
    a = find(first, temperature=1.0, arm="I", G=G, selection=selection)
    b = find(saved, temperature=1.0, arm="I", credit="game", selection=selection)
    values = np.array([E4[selection][0], a["rho8"], b["rho8"]])
    w = 1 / np.array([E4[selection][1], a["rho8_se"], b["rho8_se"]]) ** 2
    pooled, pooled_se = float(w @ values / w.sum()), float(1 / math.sqrt(w.sum()))
    print(f"     {selection}: E4 {values[0]:.3f}, first {values[1]:.3f}, second {values[2]:.3f}; "
          f"pooled {pooled:.3f} [{pooled - 1.96 * pooled_se:.3f}, {pooled + 1.96 * pooled_se:.3f}]; "
          f"plain mean {values.mean():.3f}")  # fmt: skip
