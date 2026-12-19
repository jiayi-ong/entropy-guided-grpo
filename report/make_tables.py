"""LaTeX rows of the appendix's full-results tables, generated from the committed records.

Run from the repository root; pass the output folder. The rows are pasted into report/main.tex.
"""

import csv
import glob
import json
import sys
from pathlib import Path

R = "results/experiments/iteration-3-memory-and-curve"
out = Path(sys.argv[1])


def f(x: float | str, n: int = 2) -> str:
    return f"${float(x):.{n}f}$"


def sg(x: float | str, n: int = 2) -> str:
    return f"${float(x):+.{n}f}$"


cmp = list(
    csv.DictReader(open(glob.glob(f"{R}/E14*/analysis/*/comparison.csv")[0], encoding="utf-8"))
)
rows = []
for r in cmp:
    if r["phase"] != "search":
        continue
    score = sg(r["score"]) if r["score"] else "--"
    rows.append(
        f"{r['run'][7:9]} & {f(r['move_cost'], 3)} & ${float(r['learning_rate']) * 1e5:.2f}$ & {f(r['beta'], 3)} & {f(r['temperature'])} & {r['gpu']} & {r['status']} & {score} & {int(float(r['dev_wins'])) if r['dev_wins'] else '--'} \\\\"
    )
(out / "search.tex").write_text("\n".join(rows))

rows = []
for r in csv.DictReader(open(glob.glob(f"{R}/E14*/pairs.csv")[0], encoding="utf-8")):
    rows.append(
        f"{r['pair']} & {r['gpu']} & {f(r['M_B'], 3)} & {f(r['M_I'], 3)} & {sg(r['moves_saved'], 3)} & {sg(100 * float(r['success_change']), 1)} \\\\"
    )
(out / "pairs.tex").write_text("\n".join(rows))

rows = []
for arm in "BIU":
    for p in sorted(glob.glob(f"{R}/E15*/runs/{arm}-s*/summary.json")):
        s = json.loads(Path(p).read_text(encoding="utf-8"))
        e, o = s["endpoints"], s["observed"]
        rows.append(
            f"{arm}, {s['seed']} & {f(e['test_M'], 3)} & {f(100 * e['test_success'], 1)} & {f(e['area'], 3)} & {sg(o['dev_M_change_last'], 3)} & {f(o['kl_last_third'], 3)} & {f(o['probe_eig_last'], 3)} \\\\"
        )
(out / "e15.tex").write_text("\n".join(rows))


def pts(p):
    return {q["step"]: q for q in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines())}


rows = []
for p in sorted(glob.glob(f"{R}/E12-2026*/points.jsonl")):
    key = json.loads((Path(p).parent / "config.json").read_text(encoding="utf-8"))["run_setting"]
    q = pts(p)
    c, lr = key.split("_")
    rows.append(
        (key, f"E12, arm B, $c={c[1:]}$, {'$10^{-4}$' if '1e-4' in lr else '$2\\times10^{-5}$'}", q)
    )
for p in sorted(glob.glob(f"{R}/E13*/runs/*/points.jsonl")):
    n = Path(p).parent.name
    rows.append((n, f"E13, arm {n[0]}, seed {n[-1]}", pts(p)))
(out / "pilots.tex").write_text(
    "\n".join(
        f"{lab} & "
        + " & ".join(sg(q[s]["dev_M"] - q[0]["dev_M"]) for s in (20, 40, 60))
        + f" & {int(q[60]['dev_wins'])} \\\\"
        for _, lab, q in rows
    )
)

play = json.loads(Path(glob.glob(f"{R}/E14*/summary.json")[0]).read_text(encoding="utf-8"))["play"]
for a in ("start", "B", "I"):
    v = [x["questions at 2 left per game"] * x["share useless"] for x in play if x["arm"] == a]
    print("E14 wasted with 2 left", a, round(sum(v) / len(v), 3))
for n in ("search", "pairs", "e15", "pilots"):
    print((out / f"{n}.tex").read_text()[:400], "\n")
