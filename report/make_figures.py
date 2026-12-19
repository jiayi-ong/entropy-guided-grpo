"""Figures of the final report, drawn from the committed run records at commit 677fab8.

Run from the repository root: python report/make_figures.py. Each figure is saved as a vector PDF at the
NeurIPS text width, so text keeps its size on the page. Every plotted value is read from a record or
recomputed from its rows; the few values typed in (fig. 3a) name their record in a comment.
"""

import csv
import glob
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path("report/figs")
R = "results/experiments/iteration-3-memory-and-curve"
BLUE, ORANGE, AQUA, YELLOW = "#1f6fd0", "#e0601f", "#009a7b", "#d99400"
INK, INK2, GRID = "#191919", "#5c5c5c", "#e3e3e3"
ARM = {"B": BLUE, "I": ORANGE, "U": AQUA}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.titlesize": 7.6,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "axes.edgecolor": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def one(pattern: str) -> Path:
    hits = glob.glob(pattern)
    assert len(hits) == 1, (pattern, hits)
    return Path(hits[0])


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def minus(text: str) -> str:
    return text.replace("-", "\u2212")


def roadmap() -> None:
    fig = plt.figure(figsize=(5.5, 2.35))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.015, 1)
    w, h, gx = 0.2275, 0.225, 0.03
    ys = [0.755, 0.42, 0.06]
    nodes = [
        ("Candidate hint", "show which animals\nare still possible", BLUE),
        ("E3 warm start", "wins 96.9% of dev\ngames; headroom 0.42", BLUE),
        ("E4 update audit", "update is exact; 80% of\ngroups win every game", BLUE),
        ("E5 arm pilot", "I = S: bonus does not\nsteer the questions", ORANGE),
        ("E6, E1 length, memory", "flat curve; memory fits\nwith micro-batch 2", ORANGE),
        ("E4 gradient check", "87% of an update is\nnoise; arms I, B alike", ORANGE),
        ("E10, E11 screens", "no cheap lever reaches\nthe signal bar", ORANGE),
        ("E12 can B learn?", "only at move cost 0.05\nand rate 2e-5", BLUE),
        ("E13 seed spread", "seeds differ by 0.36\nmoves; sizes the tests", BLUE),
    ]
    pos = []
    for i in range(9):
        row, col = divmod(i, 4)
        col = 3 - col if row == 1 else col
        pos.append((col * (w + gx), ys[row]))

    def box(x, y, bw, title, body, colour, bh=h, fill="white"):
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.004, y),
                bw - 0.008,
                bh,
                boxstyle="round,pad=0.002,rounding_size=0.012",
                fc=fill,
                ec=colour,
                lw=1.2,
            )
        )
        ax.text(
            x + bw / 2,
            y + bh - 0.05,
            title,
            ha="center",
            va="center",
            fontsize=6.1,
            fontweight="bold",
        )
        ax.text(
            x + bw / 2,
            y + (bh - 0.075) / 2,
            body,
            ha="center",
            va="center",
            fontsize=5.6,
            linespacing=1.2,
        )

    def arrow(a, b):
        ax.add_patch(
            FancyArrowPatch(
                a, b, arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.9, shrinkA=0, shrinkB=0
            )
        )

    for (t, b, c), (x, y) in zip(nodes, pos, strict=True):
        box(x, y, w, t, b, c)
    for i in range(8):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if y1 != y2:
            arrow((x1 + w / 2, y1), (x2 + w / 2, y2 + h))
        elif x2 > x1:
            arrow((x1 + w, y1 + h / 2), (x2, y2 + h / 2))
        else:
            arrow((x1, y1 + h / 2), (x2 + w, y2 + h / 2))
    xt, bw = w + 2 * gx, 1 - (w + 2 * gx)
    box(
        xt,
        0.195,
        bw,
        "Experiment 1 (per-game credit): search, then H1 on 10 pairs",
        minus("search keeps the default; H1: no gain as large as 10% (-0.06 moves saved)"),
        AQUA,
        bh=0.16,
        fill="#eef9f6",
    )
    box(
        xt,
        0.0,
        bw,
        "Experiment 2 (per-move credit): H1 and H2 on 10 runs",
        "H1: supported, just past its bar (0.89 moves saved); H2: no gain as large as 5%",
        AQUA,
        bh=0.16,
        fill="#eef9f6",
    )
    x9, y9 = pos[8]
    arrow((x9 + w, y9 + h / 2), (xt, 0.275))
    arrow((x9 + w, y9 + h / 2), (xt, 0.08))
    save(fig, "roadmap.pdf")


def e15_rows() -> dict[str, list[float]]:
    games: dict[str, list[float]] = {}
    with open(one(f"{R}/E15*/test_games.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            games.setdefault(row["item"], []).append(float(row["M"]))
    assert all(len(v) == 500 for v in games.values())
    return games


def main_results() -> None:
    games = e15_rows()
    start = st.mean(games["start-s0"])
    final = json.loads(one(f"{R}/E15*/final.json").read_text(encoding="utf-8"))
    res = final["results"]
    e14 = json.loads(one(f"{R}/E14*/analysis/*/summary.json").read_text(encoding="utf-8"))["h1"]
    with open(one(f"{R}/E14*/pairs.csv"), encoding="utf-8") as f:
        pairs = [(r["gpu"], float(r["M_B"]), float(r["M_I"])) for r in csv.DictReader(f)]
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(5.5, 2.1), gridspec_kw={"width_ratios": [1, 0.82, 1.25]}
    )

    for i, arm in enumerate("BIU"):
        ms = [st.mean(v) for k, v in games.items() if k.startswith(arm + "-")]
        offs = [(j - (len(ms) - 1) / 2) * 0.13 for j in range(len(ms))]
        a.plot([i + o for o in offs], ms, "o", color=ARM[arm], ms=4.2, mec="white", mew=0.6)
        a.hlines(st.mean(ms), i - 0.32, i + 0.32, color=ARM[arm], lw=1.5)
        a.text(i, min(ms) - 0.11, f"{st.mean(ms):.2f}", ha="center", va="top", fontsize=6.8)
    a.set_xticks(range(3), ["B\nspeed", "I\n+ info", "U\nundisc."])
    a.set_xlim(-0.55, 2.55)
    a.set_title("a. Experiment 2\n(per-move credit)", loc="left")
    a.set_ylabel("Test M (moves, lower is better)")
    for gpu, mb, mi in pairs:
        b.plot([0, 1], [mb, mi], color=INK2, lw=0.7, alpha=0.6, ls="-" if gpu == "T4" else "--")
        b.plot(0, mb, "o", color=BLUE, ms=3.6, mec="white", mew=0.5)
        b.plot(1, mi, "o", color=ORANGE, ms=3.6, mec="white", mew=0.5)
    for x, v in ((0, st.mean(p[1] for p in pairs)), (1, st.mean(p[2] for p in pairs))):
        b.text(x, 7.72, f"{v:.2f}", ha="center", va="top", fontsize=6.8)
    b.set_xticks([0, 1], ["B\nspeed", "I\n+ info"])
    b.set_xlim(-0.4, 1.4)
    b.set_title("b. Experiment 1\n(per-game credit)", loc="left")
    b.set_ylabel("Test M (moves)")
    for ax in (a, b):
        ax.set_ylim(6.85, 9.45)
        ax.axhline(start, color=INK2, lw=0.8, ls=":")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    a.text(
        2.5,
        start + 0.04,
        f"warm start {start:.2f}",
        ha="right",
        va="bottom",
        fontsize=6.3,
        color=INK2,
    )

    h1, h2a, h2b = res["H1"], res["H2 first half"], res["H2 second half"]
    rows = [
        ("H1, Exp. 2\nB \u2212 I, test M", h1["mean"], h1["low"], h1["high"], h1["bar"], ORANGE),
        (
            "H1, Exp. 1\nB \u2212 I, test M",
            e14["mean"],
            e14["low"],
            e14["high"],
            e14["threshold"],
            INK2,
        ),
        ("H2a, Exp. 2\nB \u2212 I, area", h2a["mean"], h2a["low"], h2a["high"], h2a["bar"], INK2),
        ("H2b, Exp. 2\nU \u2212 I, area", h2b["mean"], h2b["low"], h2b["high"], h2b["bar"], INK2),
    ]
    for i, (_, m, lo, hi, bar, col) in enumerate(rows):
        y = 3 - i
        c.plot([lo, hi], [y, y], color=col, lw=1.8, solid_capstyle="round")
        c.plot(m, y, "o", color=col, ms=4.4, mec="white", mew=0.6)
        c.plot([bar, bar], [y - 0.27, y + 0.27], color=INK, lw=1.1, ls=(0, (2, 1)))
        c.text(m, y + 0.16, minus(f"{m:+.2f}"), ha="center", va="bottom", fontsize=6.5)
    c.text(
        rows[0][4] - 0.02,
        3.5,
        "dashed: 10% / 5% bar",
        fontsize=6.0,
        color=INK2,
        ha="center",
        va="bottom",
    )
    c.axvline(0, color=INK2, lw=0.8)
    c.set_yticks([3, 2, 1, 0], [r[0] for r in rows])
    c.set_ylim(-0.5, 3.85)
    c.set_xlim(-0.6, 1.3)
    c.set_xlabel("Moves saved by arm I (95% CI)")
    c.set_title("c. Gain against each bar", loc="left")
    c.grid(axis="x", color=GRID, lw=0.5)
    c.set_axisbelow(True)
    fig.tight_layout(w_pad=0.8)
    save(fig, "main_results.pdf")


def points(path: Path) -> list[tuple[int, float]]:
    return sorted(
        (p["step"], p["dev_M"])
        for p in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    )


def diagnosis() -> None:
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(5.5, 2.05), gridspec_kw={"width_ratios": [1.0, 1.0, 0.9]}
    )
    # (a) Values from the decision records: E4 it. 3; central history (E10 fourth run); E11 first and fourth runs.
    levels = [
        ("per-game credit", 0.13, -0.06, 0.32),
        ("only mixed groups\n(3 draws)", 0.38, 0.13, 0.62),
        ("mixed groups,\ntemp. 1.3", 0.23, 0.06, 0.40),
    ]
    for i, (_, v, lo, hi) in enumerate(levels):
        y = len(levels) - 1 - i
        a.plot([lo, hi], [y, y], color=BLUE, lw=1.8, solid_capstyle="round")
        a.plot(v, y, "o", color=BLUE, ms=4.4, mec="white", mew=0.6)
        a.text(v, y + 0.13, f"{v:.2f}", ha="center", fontsize=6.6)
    a.axvline(0.5, color=INK, lw=1.0, ls=(0, (2, 1)))
    a.text(0.48, 2.62, "bar 0.5", fontsize=6.2, ha="right", color=INK2)
    a.axvline(0, color=INK2, lw=0.7)
    a.set_yticks([2, 1, 0], [x[0] for x in levels])
    a.set_ylim(-0.4, 2.85)
    a.set_xlim(-0.12, 0.72)
    a.set_xlabel("Update agreement \u03c1\u2088 (95% CI)")
    a.set_title("a. Updates are mostly noise", loc="left", x=-0.55)
    start = 8.84
    e12 = {}
    for f in glob.glob(f"{R}/E12-2026*/points.jsonl"):
        key = json.loads((Path(f).parent / "config.json").read_text(encoding="utf-8"))[
            "run_setting"
        ]
        e12[key] = points(Path(f))
    style = {
        "c0.05_lr2e-5": ("cost .05, 2e-5", ORANGE, "-"),
        "c0.05_lr1e-4": ("cost .05, 1e-4", YELLOW, "--"),
        "c0.01_lr2e-5": ("cost .01, 2e-5", BLUE, "-"),
        "c0.01_lr1e-4": ("cost .01, 1e-4", AQUA, "--"),
    }
    ends = []
    for key, (lab, col, ls) in style.items():
        xs, ys = zip(*e12[key], strict=True)
        ys = [y - start for y in ys]
        b.plot(xs, ys, color=col, ls=ls, lw=1.4, marker="o", ms=3, mec="white", mew=0.4)
        ends.append((ys[-1], lab, col))
    last = -9.0
    for y, lab, col in sorted(ends):
        last = max(y, last + 0.17)
        b.text(62, last, lab, fontsize=5.9, va="center", color=col)
    b.set_xlim(-2, 128)
    b.set_ylabel("Change in dev M (moves)")
    b.set_title("b. E12: one run each", loc="left")
    runs = [points(Path(f)) for f in sorted(glob.glob(f"{R}/E13*/runs/B_game-s*/points.jsonl"))] + [
        e12["c0.05_lr2e-5"]
    ]
    assert len(runs) == 4
    for r in runs:
        xs, ys = zip(*r, strict=True)
        c.plot(
            xs,
            [y - start for y in ys],
            color=BLUE,
            lw=1.1,
            marker="o",
            ms=2.8,
            mec="white",
            mew=0.4,
        )
    for f in sorted(glob.glob(f"{R}/E13*/runs/I_game-s*/points.jsonl")):
        xs, ys = zip(*points(Path(f)), strict=True)
        c.plot(
            xs,
            [y - start for y in ys],
            color=ORANGE,
            lw=1.1,
            ls="--",
            marker="s",
            ms=2.6,
            mec="white",
            mew=0.4,
        )
    c.text(30, 0.78, "arm B, 4 runs", color=BLUE, fontsize=6.2, ha="center")
    c.text(30, 0.6, "arm I, 3 runs (dashed)", color=ORANGE, fontsize=6.2, ha="center")
    c.set_xlim(-2, 62)
    c.set_title("c. E13: spread over seeds", loc="left")
    c.set_ylabel("Change in dev M (moves)")
    for ax in (b, c):
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xticks([0, 20, 40, 60])
        ax.set_xlabel("GRPO update")
        ax.set_ylim(-1.0, 1.25)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=0.6)
    save(fig, "diagnosis.pdf")


def e15_detail() -> None:
    games = e15_rows()
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.2))
    for arm in "BIU":
        runs = [points(Path(f)) for f in sorted(glob.glob(f"{R}/E15*/runs/{arm}-s*/points.jsonl"))]
        xs = [0, 20, 40, 60]
        full = [[8.84] + [dict(r)[s] for s in xs[1:]] for r in runs]
        for ys in full:
            a.plot(xs, ys, color=ARM[arm], lw=0.6, alpha=0.4)
        mean = [st.mean(y[i] for y in full) for i in range(4)]
        a.plot(xs, mean, color=ARM[arm], lw=1.8, marker="o", ms=3.6, mec="white", mew=0.5)
        a.text(
            61.5,
            mean[-1] + {"B": 0, "I": -0.06, "U": 0.07}[arm],
            f"{arm} {mean[-1]:.2f}",
            color=ARM[arm],
            fontsize=6.8,
            va="center",
        )
        ks = range(1, 21)
        items = [v for k, v in games.items() if k.startswith(arm + "-")]
        b.plot(
            ks,
            [100 * st.mean(sum(m <= k for m in v) / 500 for v in items) for k in ks],
            color=ARM[arm],
            lw=1.6,
            ls="--" if arm == "U" else "-",
            label=f"arm {arm}",
        )
    b.plot(
        range(1, 21),
        [100 * sum(m <= k for m in games["start-s0"]) / 500 for k in range(1, 21)],
        color=INK2,
        lw=1.2,
        ls=":",
        label="warm start",
    )
    a.set_xlim(-2, 73)
    a.set_xticks([0, 20, 40, 60])
    a.set_xlabel("GRPO update")
    a.set_ylabel("Greedy dev M (moves)")
    a.set_title("a. Dev curves: arm I's lead comes late", loc="left")
    b.set_xlabel("Move budget k")
    b.set_ylabel("Test games won within k (%)")
    b.set_xticks([5, 8, 12, 20])
    b.set_title("b. Test success within k moves", loc="left")
    b.legend(frameon=False, fontsize=6.6, loc="lower right")
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.2)
    save(fig, "e15_detail.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    roadmap()
    main_results()
    diagnosis()
    e15_detail()
    print(sorted(p.name for p in OUT.glob("*.pdf")))
