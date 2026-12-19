"""Compute and serving numbers for Section 7, from E14's and E15's committed records.

Run from the repository root. Prices are constants with their source and date (18 December 2026).
"""

import glob

import pandas as pd

R = "results/experiments/iteration-3-memory-and-curve"
cmp = pd.read_csv(glob.glob(f"{R}/E14*/analysis/*/comparison.csv")[0])
T4_VM = 0.35 + 0.19  # T4 attachment (Google) + n1-standard-4 (secondary source), USD per hour
L4_VM = 0.706832276  # g2-standard-4, us-central1, on demand (Google)
COLAB = {"T4": 1.19 * 0.0999, "L4": 1.71 * 0.0999}  # configs/experiments/search.json
CLOUD_RUN = 3600 * (0.0001867 + 4 * 0.000018 + 16 * 0.000002)  # L4 + 4 vCPU + 16 GiB, per hour

print(
    cmp.groupby(["phase", "gpu", "status"])
    .agg(
        n=("run", "size"),
        hours=("minutes", lambda m: m.sum() / 60),
        mean_min=("minutes", "mean"),
        upd_s=("update_seconds", "mean"),
        dollars=("dollars", "sum"),
    )
    .round(2)
)
speed = cmp[cmp.status == "finished"].groupby(["phase", "gpu"])[
    ["games_per_second", "action_tokens_per_second", "seconds_per_move_round"]
]
print(speed.mean().round(3))
print(speed.agg(["min", "max"]).round(2).T)
print(cmp.groupby("gpu")[["peak_allocated_gib", "peak_reserved_gib"]].max())

h = cmp.assign(hours=cmp.minutes / 60).groupby("gpu").hours.sum()
e15 = 18 + 44 / 60
print(
    "E14 hours by GPU",
    h.round(1).to_dict(),
    "E15 T4 hours",
    round(e15, 2),
    "total",
    round(h.sum() + e15, 1),
)
runs = cmp[cmp.run.str.match(r"test-[BI]-")]  # without the start model's own evaluation
test = runs[runs.status == "finished"].groupby("gpu").minutes.mean()
ratio = test["T4"] / test["L4"]
l4 = h["L4"] + (h["T4"] + e15) / ratio
t4 = h["L4"] * ratio + h["T4"] + e15
print(
    f"T4/L4 run time ratio {ratio:.2f}; all main tests on L4 {l4:.1f} h = ${l4 * L4_VM:.1f}; on T4 {t4:.1f} h = ${t4 * T4_VM:.1f}"
)
print(
    f"per 60-update test run: L4 ${test['L4'] / 60 * L4_VM:.2f}, T4 ${test['T4'] / 60 * T4_VM:.2f}"
)
print(
    "as run, Colab $",
    round(h["T4"] * COLAB["T4"] + h["L4"] * COLAB["L4"] + e15 * COLAB["T4"], 2),
    "E15 $",
    round(e15 * COLAB["T4"], 2),
)
s = speed.mean().loc["test"]
for gpu, rate in (("L4", CLOUD_RUN),):
    g, tok = s.loc[gpu, "games_per_second"], s.loc[gpu, "action_tokens_per_second"]
    print(
        f"Cloud Run {gpu}: ${rate:.3f}/h, ${rate * 730:.0f}/month; {g:.2f} games/s = {g * 3600:.0f}/h; per 1,000 games ${1000 / g / 3600 * rate:.3f} "
        f"at full load, ${1000 / g / 3600 * rate / 0.05:.2f} at 5%; per million action tokens ${1e6 / tok / 3600 * rate:.2f}"
    )
