"""E14's tables: progress while the runs go on, and the comparison when they have ended.

The run notebook shows progress only. It hides every score of the I-vs-B runs, because people stop
those runs by hand and seeing which arm is ahead could influence when. The analysis notebook shows
everything.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from experiment_design.search_space import Config
from integration.search_store import DONE, StoreView

HIDDEN = "hidden"
SETTING_NAMES = ("move_cost", "learning_rate", "beta", "temperature")
SAME_NAME_COLUMNS = (
    "dev_M",
    "dev_wins",
    "test_M",
    "test_success",
    "update_seconds",
    "rollout_seconds",
    "eval_seconds",
    "peak_allocated_gib",
    "peak_reserved_gib",
    "gpu_utilization",
)
SPEED_COLUMNS = ("games_per_second", "action_tokens_per_second", "seconds_per_move_round")


def describe_config(config: Config) -> str:
    """A config in one short line."""
    return (
        f"move cost {config.move_cost:g}, learning rate {config.learning_rate:g}, "
        f"KL weight {config.beta:g}, temperature {config.temperature:g}"
    )


def progress_table(view: StoreView, *, now: datetime, stale_minutes: float) -> pd.DataFrame:
    """One row per run: who has it, how far it is, and when it last showed a sign of life.

    Args:
        view: The store, as just read.
        now: The time of reading.
        stale_minutes: A run silent for longer is "incomplete": any session may continue it.
    """
    active = {spec.run_id for spec in view.active(now, stale_minutes)}
    rows = []
    for row in view.results:
        score = row.get("score")
        shown = "" if score is None or row["status"] == "duplicate" else f"{score:+.2f}"
        rows.append(
            {
                "run": row["run_id"],
                "status": row["status"],
                "last update": row["last_update"],
                "dev M change": shown if row["phase"] == "search" else HIDDEN,
                "session": row["session"],
                "minutes since last sign": None,
                "hours": None if row.get("minutes") is None else round(row["minutes"] / 60, 1),
            }
        )
    for claim in view.open_claims():
        silent = (now - datetime.fromisoformat(claim["heartbeat_utc"])).total_seconds() / 60
        rows.append(
            {
                "run": claim["run_id"],
                "status": "running" if claim["run_id"] in active else "incomplete",
                "last update": claim["step"],
                "dev M change": "" if claim["phase"] == "search" else HIDDEN,
                "session": claim["session"],
                "minutes since last sign": round(silent),
                "hours": None,
            }
        )
    columns = ["run", "status", "last update", "dev M change", "session"]
    table = pd.DataFrame(rows, columns=[*columns, "minutes since last sign", "hours"])
    return table.sort_values("run", ignore_index=True)


def progress_summary(view: StoreView, settings: dict[str, Any], *, now: datetime) -> str:
    """The search and the H1 test in two or three lines, without any I-vs-B score."""
    stale = settings["store"]["stale_minutes"]
    counted = [row for row in view.counted_results() if row["phase"] == "search"]

    def count(status: str) -> int:
        return sum(row["status"] == status for row in counted)

    running = sum(spec.phase == "search" for spec in view.active(now, stale))
    waiting = sum(spec.phase == "search" for spec in view.abandoned(now, stale))
    total = settings["search"]["runs"]
    started = len({row["slot"] for row in [*view.claims, *counted] if row["phase"] == "search"})
    lines = [
        f"Search: {count('finished')} finished, {count('stopped')} stopped early, "
        f"{count('failed')} failed, {running} running, {waiting} waiting to be continued; "
        f"{max(total - started, 0)} of {total} not started"
    ]
    scores: dict[Config, list[float]] = {}
    for row in counted:
        if row["status"] == "finished":
            scores.setdefault(Config(**row["config"]), []).append(row["score"])
    if scores:
        best = min(scores, key=lambda config: sum(scores[config]) / len(scores[config]))
        mean, runs = sum(scores[best]) / len(scores[best]), len(scores[best])
        lines.append(
            f"  best average score so far: {mean:+.2f} ({runs} run{'s' if runs > 1 else ''}) at "
            f"{describe_config(best)}"
        )
    if view.choice is None:
        lines.append("H1 test: not started")
    else:
        complete = len(pair_table(view)[0])
        pairs = {
            row["slot"].rsplit("-", 1)[1]
            for row in [*view.claims, *view.results]
            if row["phase"] == "test" and row["arm"] in ("B", "I")
        }
        lines.append(
            f"H1 test at {describe_config(Config(**view.choice['config']))}: "
            f"{complete} pair{'' if complete == 1 else 's'} complete, {len(pairs) - complete} open"
        )
    return "\n".join(lines)


def comparison_table(view: StoreView) -> pd.DataFrame:
    """One row per run with its status, scores, time, memory, speed and cost.

    Only finished runs and runs stopped early have scores. Failed, duplicate and incomplete runs
    keep their row, so nobody can mistake them for completed experiments. Time and cost are shown
    for every run that ended, because a failed run costs as much per hour as any other.
    """
    rows = []
    for row in view.results:
        scored = row["status"] in DONE
        cost, speed = row.get("cost") or {}, row.get("speed") or {}
        adapter = row.get("adapter_bytes")
        rows.append(
            {
                **_identity(row),
                "status": row["status"],
                "last_update": row["last_update"],
                "reason": row.get("stop_reason") or row.get("error"),
                "score": row["score"] if scored else None,
                **{name: row.get(name) if scored else None for name in SAME_NAME_COLUMNS},
                **{name: speed.get(name) for name in SPEED_COLUMNS},
                "minutes": row.get("minutes"),
                "colab_units": cost.get("colab_units"),
                "dollars": cost.get("dollars"),
                "adapter_mb": None if adapter is None else round(adapter / 1e6, 1),
            }
        )
    for claim in view.open_claims():
        rows.append(
            {
                **_identity(claim),
                "status": "incomplete",
                "last_update": claim["step"],
                "reason": f"no result; last sign of life {claim['heartbeat_utc']}",
            }
        )
    return pd.DataFrame(rows).sort_values("run", ignore_index=True) if rows else pd.DataFrame()


def _identity(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "run": row["run_id"],
        "phase": row["phase"],
        "arm": row["arm"],
        **{name: row["config"][name] for name in SETTING_NAMES},
        "seed": row["seed"],
        "gpu": row["gpu"],
        "session": row["session"],
    }


def pair_table(view: StoreView) -> tuple[pd.DataFrame, list[str]]:
    """The complete I-vs-B pairs, and the names of finished runs without a partner.

    Returns:
        A table with columns pair, gpu, M_B, M_I, success_B and success_I (all on the test games), and
        the run names.
    """
    halves: dict[int, dict[str, dict[str, Any]]] = {}
    chosen = view.choice["config"] if view.choice else None
    for row in view.counted_results():
        is_half = row["phase"] == "test" and row["arm"] in ("B", "I")
        # If Drive was very slow, two sessions may have chosen different configs; the earliest
        # choice counts, and runs at another config are never paired.
        if is_half and row["status"] == "finished" and row["config"] == chosen:
            pair = int(row["slot"].rsplit("-p", 1)[1])
            halves.setdefault(pair, {})[row["arm"]] = row
    rows = [
        {
            "pair": pair,
            "gpu": arms["B"]["gpu"],  # a pair's number belongs to one GPU type
            "M_B": arms["B"]["test_M"],
            "M_I": arms["I"]["test_M"],
            "success_B": arms["B"]["test_success"],
            "success_I": arms["I"]["test_success"],
        }
        for pair, arms in sorted(halves.items())
        if len(arms) == 2
    ]
    unpaired = [
        row["run_id"] for arms in halves.values() if len(arms) == 1 for row in arms.values()
    ]
    columns = ["pair", "gpu", "M_B", "M_I", "success_B", "success_I"]
    return pd.DataFrame(rows, columns=columns), unpaired
