import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
R = "results/experiments/iteration-3-memory-and-curve"
e15 = pd.read_csv(glob.glob(R + "/E15*/test_games.csv")[0])
e14 = pd.read_csv(glob.glob(R + "/E14*/test_games_M.csv")[0]).set_index("game_id")
print(e15.item.unique(), len(e14))
W = e15.pivot(index="game_id", columns="item", values="M")


def succ(M, k):
    return 100 * (M <= k).mean()  # a loss is 21 > k


def arm(df, prefix, cols):
    return {k: np.mean([succ(df[c], k) for c in cols]) for k in (5, 8, 12, 20)}


for name, df, cols in (
    [("start E15", W, [c for c in W if c.startswith("start")]), ("start E14", e14, ["start"])]
    + [(f"E15 {a}", W, [c for c in W if c.startswith(a + "-")]) for a in "BIU"]
    + [(f"E14 {a}", e14, [c for c in e14 if c.startswith(a + "-")]) for a in "BI"]
):
    s = arm(df, name, cols)
    M = [df[c].mean() for c in cols]
    print(
        name,
        len(cols),
        "M",
        round(np.mean(M), 3),
        "sd",
        round(np.std(M, ddof=1), 3) if len(M) > 1 else "",
        {k: round(v, 1) for k, v in s.items()},
    )
# both experiments evaluate the same start model on the same games
st = [c for c in W if c.startswith("start")][0]
print("start identical:", (W[st].reindex(e14.index) == e14["start"]).all())
# success@k contrasts, E15 pooled over 3 arms, 7 df; E14 paired
for k in (5, 8, 12, 20):
    g = {a: np.array([succ(W[c], k) for c in W if c.startswith(a + "-")]) for a in "BIU"}
    sp = np.sqrt(sum(((x - x.mean()) ** 2).sum() for x in g.values()) / 7)
    d = g["I"].mean() - g["B"].mean()
    h = stats.t.ppf(0.975, 7) * sp * np.sqrt(0.5)
    dd = np.array([succ(e14["I" + c[1:]], k) - succ(e14[c], k) for c in e14 if c.startswith("B-")])
    h2 = stats.t.ppf(0.975, 9) * dd.std(ddof=1) / np.sqrt(10)
    print(
        f"success@{k} I-B: E15 {d:+.1f} ({d - h:+.1f},{d + h:+.1f}); E14 {dd.mean():+.1f} ({dd.mean() - h2:+.1f},{dd.mean() + h2:+.1f})"
    )
# change from start by arm, t over runs
for lab, df, arms in (("E15", W, "BIU"), ("E14", e14, "BI")):
    s0 = df[st].mean() if lab == "E15" else df["start"].mean()
    for a in arms:
        x = np.array([df[c].mean() for c in df if c.startswith(a + "-")]) - s0
        n = len(x)
        h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        print(lab, a, n, f"{x.mean():+.3f} ({x.mean() - h:+.3f},{x.mean() + h:+.3f})")
# p values against zero and Holm over the four contrasts
f = json.load(open(glob.glob(R + "/E15*/final.json")[0]))
res = f["results"] if "results" in f else f
p = {}
for n, r in res.items():
    if isinstance(r, dict) and "se" in r:
        p["E15 " + n] = 2 * stats.t.sf(abs(r["mean"] / r["se"]), r["df"])
p["E14 H1"] = 0.6493336891146679
o = sorted(p, key=p.get)
m = len(o)
run = 0
for i, n in enumerate(o):
    run = max(run, min(1, (m - i) * p[n]))
    print(f"{n}: p={p[n]:.2g} Holm={run:.2g}")
# E13 and E12 arm B
