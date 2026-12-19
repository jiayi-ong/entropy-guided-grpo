"""E10 fourth-run post-run checks (2026-12-16), cited in this folder's decision.md.

The run's trainability check (section 6, Eq. E10.16) found that the linear move-cost family fails
at T = 1.0 and the discounted family passes. These checks ask whether the verdicts come from the
move cost itself or from how the check combines the draws. Draw 3 (E11's third run) played 96
games: the 48 that draws 1 and 2 played, and 48 more.

This script:
1. checks that draws 1 and 2 give the same per-draw rho_8 as in E10's third run (sibling folder);
2. recomputes the trainability cross-fit at T = 1.0 with the committed src functions, and checks
   it against this folder's exchange_base_crossfit.csv. This shows the run's numbers come from
   the committed code, although the Colab copy of the repository reported git_dirty: true;
3. shows each fold's share of the pooled held-out sums (Eq. E10.13): the pair sums and the
   squared norms of each fold's pick, on its held-out draw;
4. splits draw 3 into its 48 shared games and its 48 new games, and gives rho_8 and the waste
   tilt (Eq. E10.15) of every base on each part, and on draws 1 and 2;
5. repeats the cross-fit with draw 3 cut to the 48 shared games, so that every draw covers the
   same games, as the pooled check assumes.

Source. The three E11 zips, as listed in config.json (e11_draws) and checked by sha256 here.
They are on the shared Drive folder (egrpo-shared/E11/). On 2026-12-16 the script read copies on
the user's machine.

Run from the repository root, with the folder holding the three zips as the argument:
    uv run python results/explore/iteration-3-memory-and-curve/E10-20261216T052915Z-8e08f69-pilot/post_run_check.py <zip folder>
"""

import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rl_pipeline.advantages import group_advantages
from statistical_analysis.cross_fit import leave_one_draw_out, pick_best
from statistical_analysis.gradient_signal import agreement, group_gram, pooled_agreement

HERE = Path(__file__).parent
ZIPS = Path(sys.argv[1])
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
G = CONFIG["grpo"]["group_size"]
PER_UPDATE = CONFIG["grpo"]["groups_per_update"]
UPDATES = 150  # E10's UPDATES: the updates of one run
PASS = CONFIG["e10"]["summed_agreement_to_pass"]
T = 1.0
LINEAR = [("linear", c) for c in CONFIG["e10"]["linear_move_costs"]]
DISCOUNTED = [("discounted", g) for g in CONFIG["e10"]["success_discounts"]]
TODAY = ("linear", 0.01)


def load_draw(entry: dict[str, Any]) -> dict[str, Any]:
    """One draw's T = 1.0 samples and per-sample Gram matrix (h . h), read from its zip."""
    path = ZIPS / entry["zip"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
    with zipfile.ZipFile(path) as archive:
        lines = archive.read("samples.jsonl").decode("utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        rows = [row for row in rows if row["temperature"] == T]
        n = len(rows)
        if entry["gram_format"] == "trajectory":
            H = np.load(io.BytesIO(archive.read("trajectory_gram_T1.0.npy")))
        else:
            full = np.load(io.BytesIO(archive.read("gram_T1.0.npy")))
            layout = json.loads(archive.read("gram_layout_T1.0.json"))
            assert layout["blocks"][0] == "h"
            assert layout["rollout_ids"] == [row["rollout_id"] for row in rows]
            H = full[:n, :n]
    assert H.shape == (n, n) and n == entry["games"] * 8
    return {
        "game": np.array([row["game_id"] for row in rows]),
        "success": np.array([float(row["success"]) for row in rows]),
        "M": np.array([float(row["M"]) for row in rows]),
        "moves": np.array([float(row["moves"]) for row in rows]),
        "waste": -np.array([float(row["zero_eig_at_two_left"]) for row in rows]),
        "B": np.array([row["returns"]["B"] for row in rows]),
        "H": H,
    }


def subset(d: dict[str, Any], games: list[str]) -> dict[str, Any]:
    keep = np.isin(d["game"], games)
    index = np.flatnonzero(keep)
    part = {key: value[keep] for key, value in d.items() if key != "H"}
    part["H"] = d["H"][np.ix_(index, index)]
    return part


def base_returns(d: dict[str, Any], base: tuple) -> np.ndarray:
    # Eq. E10.11, the bases (as in E10's base_returns).
    kind, value = base
    if kind == "linear":
        return d["success"] - value * d["M"]
    return d["success"] * value ** (d["moves"] - 1)


def tilt_sums(advantage: np.ndarray, feature: np.ndarray) -> np.ndarray:
    within = group_advantages(feature, G, "none")
    return np.array([advantage @ within, advantage @ advantage, within @ within])


def tilt(sums: np.ndarray) -> float:
    return float(sums[0] / math.sqrt(sums[1] * sums[2])) if sums[1] * sums[2] > 0 else math.nan


def summed_agreement(rho: float) -> float:
    # Eq. E10.14.
    return UPDATES * rho / (1 + (UPDATES - 1) * rho) if rho > 0 else math.nan


def base_stats(d: dict[str, Any], base: tuple, units: dict[str, int]) -> dict[str, Any]:
    advantage = group_advantages(base_returns(d, base), G, "none")
    groups = list(np.arange(len(advantage)).reshape(-1, G))
    return {
        "gram": group_gram(d["H"], groups, [advantage[g] for g in groups]),
        "units": np.array([units[game] for game in d["game"][::G]]),
        "waste": tilt_sums(advantage, d["waste"]),
    }


def crossfit(draws: dict[str, dict[str, Any]], family: list[tuple]) -> dict[str, Any]:
    """E10's base_crossfit (cell 35) for one family at T = 1.0."""
    games = sorted({game for d in draws.values() for game in d["game"]})
    units = {game: i for i, game in enumerate(games)}
    stats = {(b, k): base_stats(d, b, units) for k, d in draws.items() for b in [*family, TODAY]}

    def metrics(base: tuple, chosen: list[str]) -> dict[str, float]:
        parts = [stats[base, k] for k in chosen]
        rho = pooled_agreement([p["gram"] for p in parts], [np.arange(len(p["gram"])) for p in parts],
                               PER_UPDATE, units=[p["units"] for p in parts])  # fmt: skip
        return {"summed": summed_agreement(rho), "waste": tilt(sum(p["waste"] for p in parts))}

    def score(base: tuple, chosen: list[str]) -> float:
        return metrics(base, chosen)["waste"]

    def eligible(base: tuple, chosen: list[str]) -> bool:
        return metrics(base, chosen)["summed"] >= PASS

    names = list(draws)
    folds = leave_one_draw_out(family, names, score, eligible)
    final = pick_best(family, names, score, eligible)
    held = [(f, stats[f["pick"], f["held_out"]]) for f in folds if f["pick"] is not None]
    every = len(held) == len(folds)
    rho = math.nan
    waste = math.nan
    if every:
        rho = pooled_agreement([p["gram"] for _, p in held], [np.arange(len(p["gram"])) for _, p in held],
                               PER_UPDATE, units=[p["units"] for _, p in held])  # fmt: skip
        waste = tilt(sum(p["waste"] for _, p in held))
    gain = waste - metrics(TODAY, names)["waste"]
    summed = summed_agreement(rho) if every else math.nan
    return {
        "final": final, "held": held, "held_out_rho8": rho, "held_out_summed": summed, "gain": gain,
        "passes": bool(final is not None and every and summed >= PASS and gain > 0),
    }  # fmt: skip


def label(base: tuple | None) -> str:
    if base is None:
        return "none"
    return f"s - {base[1]:g} M" if base[0] == "linear" else f"s {base[1]:g}^(m-1)"


entries = CONFIG["e10"]["e11_draws"]
draws = {f"draw{i + 1}": load_draw(entry) for i, entry in enumerate(entries)}
d3 = draws["draw3"]
assert np.allclose(
    group_advantages(d3["B"], G, "none"), group_advantages(base_returns(d3, TODAY), G, "none")
)
shared = list(dict.fromkeys(draws["draw1"]["game"]))
assert list(dict.fromkeys(draws["draw2"]["game"])) == shared == list(dict.fromkeys(d3["game"]))[:48]
new = list(dict.fromkeys(d3["game"]))[48:]

print("1. Draws 1 and 2 against E10's third run (per-draw rho_8 of every base):")
third = HERE.parent / "E10-20261216T024151Z-12802a7-pilot" / "exchange_bases.csv"
old, now = pd.read_csv(third), pd.read_csv(HERE / "exchange_bases.csv")
both = old.merge(now, on=["temperature", "family", "base"], suffixes=("_old", "_new"))
for column in ("rho8_draw1", "rho8_draw2"):
    difference = (both[f"{column}_old"] - both[f"{column}_new"]).abs().max()
    print(f"   {column}: {len(both)} rows, largest difference {difference:.1e}")
    assert difference < 1e-12

print("\n2. The trainability cross-fit at T = 1.0, recomputed against the run's table:")
saved = (
    pd.read_csv(HERE / "exchange_base_crossfit.csv").query("temperature == 1.0").set_index("family")
)
results = {}
for name, family in (("linear", LINEAR), ("discounted", DISCOUNTED)):
    results[name] = r = crossfit(draws, family)
    s = saved.loc[name]
    print(
        f"   {name}: final pick {label(r['final'])} (saved {s.final_pick}); held-out rho_8 "
        f"{r['held_out_rho8']:.6f} (saved {s.held_out_rho8:.6f}); passes {r['passes']} (saved {s.passes})"
    )
    assert label(r["final"]) == s.final_pick and abs(r["held_out_rho8"] - s.held_out_rho8) < 1e-9
    assert r["passes"] == bool(s.passes)

print("\n3. Each fold's share of the pooled held-out sums (Eq. E10.13):")
for name, r in results.items():
    print(f"   {name}:")
    for fold, part in r["held"]:
        keep = part["units"][:, None] != part["units"][None, :]
        pairs, pair_sum = int(keep.sum()), float(part["gram"][keep].sum())
        squares = float(np.diag(part["gram"]).sum())
        print(
            f"      held out {fold['held_out']}, pick {label(fold['pick'])}: pair sum {pair_sum:.3e} over "
            f"{pairs} pairs; squared norms {squares:.3e} over {len(part['units'])} groups"
        )

print("\n4. rho_8 and the waste tilt of every base; draw 3 split into its shared and new games:")
parts = {"draw1": draws["draw1"], "draw2": draws["draw2"], "draw3 shared": subset(d3, shared),
         "draw3 new": subset(d3, new)}  # fmt: skip
table = {}
for base in [*LINEAR, *DISCOUNTED]:
    row = {}
    for name, d in parts.items():
        units = {game: i for i, game in enumerate(dict.fromkeys(d["game"]))}
        s = base_stats(d, base, units)
        row[f"rho8 {name}"] = agreement(
            s["gram"], np.arange(len(s["gram"])), PER_UPDATE, units=s["units"]
        )
        row[f"tilt {name}"] = tilt(s["waste"])
    table[label(base)] = row
print(pd.DataFrame(table).T.round(3).to_string())

print("\n5. The cross-fit with draw 3 cut to the 48 shared games:")
cut = {"draw1": draws["draw1"], "draw2": draws["draw2"], "draw3": subset(d3, shared)}
for name, family in (("linear", LINEAR), ("discounted", DISCOUNTED)):
    r = crossfit(cut, family)
    picks = "; ".join(label(fold["pick"]) for fold, _ in r["held"])
    print(
        f"   {name}: final pick {label(r['final'])}; fold picks {picks}; held-out rho_8 "
        f"{r['held_out_rho8']:.4f}; summed agreement {r['held_out_summed']:.3f}; waste-tilt gain "
        f"{r['gain']:.3f}; passes {r['passes']}"
    )
