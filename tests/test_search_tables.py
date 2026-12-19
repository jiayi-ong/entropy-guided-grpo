"""E14's two tables: progress while runs go on, and the comparison at the end."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from experiment_design.search_space import Config
from experiment_design.search_tables import (
    comparison_table,
    pair_table,
    progress_summary,
    progress_table,
)
from integration.search_store import RunSpec, StoreView

NOW = datetime(2026, 12, 17, 12, tzinfo=UTC)
GOOD = Config(0.1, 3e-5, 0.03, 1.15)
OTHER = Config(0.05, 2e-5, 0.04, 1.0)
SETTINGS = {"search": {"runs": 18}, "store": {"stale_minutes": 45}}


def claim(spec: RunSpec, *, minutes_ago: float, step: int | None, session: str = "aaa") -> Any:
    then = (NOW - timedelta(minutes=minutes_ago)).isoformat()
    return {
        "run_id": spec.run_id, "slot": spec.slot, "phase": spec.phase, "arm": spec.arm,
        "config": vars(spec.config), "seed": spec.seed, "gpu": spec.gpu, "session": session, "claimed_utc": then,
        "heartbeat_utc": then, "step": step, "released": False,
    }  # fmt: skip


def result(spec: RunSpec, status: str, **values: Any) -> Any:
    done = status in ("finished", "stopped", "duplicate")
    measured = {
        "dev_M": 8.0, "dev_wins": 193, "score": -0.84, "minutes": 110.0,
        "cost": {"colab_units": 2.2, "dollars": 0.22}, "update_seconds": 90.0,
        "rollout_seconds": 30.0, "eval_seconds": 400.0, "peak_allocated_gib": 7.9,
        "peak_reserved_gib": 13.2, "gpu_utilization": 90.0, "adapter_bytes": 37_000_000,
        "speed": {"games_per_second": 1.5, "action_tokens_per_second": 45.0,
                  "seconds_per_move_round": 1.4},
        "test_M": None, "test_success": None, "stop_reason": None, "gpu_name": "Tesla T4",
    }  # fmt: skip
    row = claim(spec, minutes_ago=200, step=None)
    return {**row, "status": status, "last_update": 60, "ended_utc": NOW.isoformat(),
            **(measured if done else {"error": "OutOfMemoryError"}), **values}  # fmt: skip


SEARCH = [RunSpec.search(n, GOOD if n < 3 else OTHER, seed=100 + n, gpu="T4") for n in range(1, 7)]
B1, I1, B2 = (
    RunSpec.test(arm, n, GOOD, seed=10 + n, gpu="L4") for arm, n in (("B", 1), ("I", 1), ("B", 2))
)
VIEW = StoreView(
    claims=[
        claim(SEARCH[4], minutes_ago=7, step=25, session="bbb"),
        claim(SEARCH[5], minutes_ago=90, step=10, session="ccc"),
        claim(B2, minutes_ago=3, step=40, session="bbb"),
    ],
    results=[
        result(SEARCH[0], "finished"),
        result(SEARCH[0], "duplicate", session="ddd"),
        result(SEARCH[1], "finished", score=-0.6, dev_M=8.24),
        result(SEARCH[2], "stopped", last_update=40, score=0.9, stop_reason="too far behind"),
        result(SEARCH[3], "failed", last_update=12, minutes=30.0),
        result(B1, "finished", test_M=8.1, test_success=0.95, dev_M=7.77, score=-1.07),
        result(I1, "finished", test_M=7.4, test_success=0.96, dev_M=7.33, score=-1.51),
    ],
    choice={"config": vars(GOOD), "reason": "best", "probability": 0.9, "seeds": 2},
    end_search=False,
)


def test_table_shows_every_status() -> None:
    table = comparison_table(VIEW)
    by_status = table.groupby("status").size().to_dict()
    assert by_status == {"finished": 4, "duplicate": 1, "stopped": 1, "failed": 1, "incomplete": 3}
    scored = set(table.loc[table["score"].notna(), "status"])
    assert scored == {"finished", "stopped"}
    failed = table[table["status"] == "failed"].iloc[0]
    assert failed["last_update"] == 12 and failed["reason"] == "OutOfMemoryError"
    assert failed["minutes"] == 30.0, "Time spent on a failed run is still spent."
    assert failed["gpu"] == "T4" and set(table["gpu"]) == {"T4", "L4"}
    stopped = table[table["status"] == "stopped"].iloc[0]
    assert stopped["reason"] == "too far behind"
    first = table[table["run"] == I1.run_id].iloc[0]
    assert first["test_M"] == 7.4 and first["colab_units"] == 2.2 and first["adapter_mb"] == 37.0
    assert first["move_cost"] == 0.1 and first["games_per_second"] == 1.5


def test_empty_store() -> None:
    empty = StoreView([], [], None, False)
    assert comparison_table(empty).empty and progress_table(empty, now=NOW, stale_minutes=45).empty
    assert "0 finished" in progress_summary(empty, SETTINGS, now=NOW)
    pairs, unpaired = pair_table(empty)
    assert pairs.empty and unpaired == []


def test_progress_table() -> None:
    table = progress_table(VIEW, now=NOW, stale_minutes=45).set_index("run")
    running = table.loc[SEARCH[4].run_id]
    assert (running["status"], running["session"], running["last update"]) == ("running", "bbb", 25)
    assert running["minutes since last sign"] == 7
    assert table.loc[SEARCH[5].run_id, "status"] == "incomplete"
    assert table.loc[SEARCH[3].run_id, "status"] == "failed"


def test_progress_hides_scores_of_test_runs() -> None:
    table = progress_table(VIEW, now=NOW, stale_minutes=45)
    shown = table.set_index("run")["dev M change"]
    assert shown[B1.run_id] == shown[I1.run_id] == "hidden"
    assert shown[SEARCH[1].run_id] == "-0.60"
    everything = table.to_string() + progress_summary(VIEW, SETTINGS, now=NOW)
    for secret in ("7.77", "7.33", "-1.07", "-1.51", "8.10", "7.40", "0.96"):
        assert secret not in everything


def test_progress_counts_pairs_and_runs() -> None:
    text = progress_summary(VIEW, SETTINGS, now=NOW)
    assert "2 finished, 1 stopped early, 1 failed, 1 running, 1 waiting to be continued" in text
    assert "12 of 18 not started" in text
    assert "best average score so far: -0.72 (2 runs)" in text
    assert "1 pair complete, 1 open" in text


def test_runs_at_another_config_are_never_paired() -> None:
    # Two sessions could choose different configs if Drive is very slow; only one choice counts.
    stray = result(
        RunSpec.test("I", 2, OTHER, seed=12, gpu="L4"), "finished", test_M=1.0, test_success=1.0
    )
    partner = result(B2, "finished", test_M=8.3, test_success=0.9)
    table, unpaired = pair_table(StoreView([], [*VIEW.results, partner, stray], VIEW.choice, False))
    assert list(table["pair"]) == [1] and unpaired == [B2.run_id]


def test_pairs_need_both_arms() -> None:
    table, unpaired = pair_table(
        StoreView([], [*VIEW.results, result(B2, "finished", test_M=8.3, test_success=0.9)], VIEW.choice, False)
    )  # fmt: skip
    assert unpaired == [B2.run_id]
    expected = {
        "pair": 1,
        "gpu": "L4",
        "M_B": 8.1,
        "M_I": 7.4,
        "success_B": 0.95,
        "success_I": 0.96,
    }
    pd.testing.assert_frame_equal(table, pd.DataFrame([expected]))
