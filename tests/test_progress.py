"""The lines E14 prints while a run trains."""

from rl_pipeline.progress import measure_line, update_line

METRICS = {
    "loss": 0.0123,
    "reward": 0.612,
    "kl": 0.0081,
    "entropy": 0.43,
    "grad_norm": 1.7,
    "learning_rate": 2e-5,
    "perf/update_seconds": 91.6,
    "perf/rollout_seconds": 33.2,
    "resources/peak_allocated_gib": 7.92,
    "resources/gpu_utilization": 93.4,
}
POINT = {"dev_M": 8.31, "dev_wins": 193, "dev_valid_rate": 0.998, "eval_seconds": 131.0}


def test_update_line_fields() -> None:
    line = update_line(40, 60, METRICS, minutes_left=31.4, show_scores=True)
    assert line == (
        "update 40/60 | loss 0.0123 | reward 0.612 | KL 0.0081 | entropy 0.430 | gradient 1.70 | "
        "lr 2e-05 | 92 s/update (33 s rollout) | memory 7.9 GiB | GPU 93% | 31 min left"
    )
    sparse = update_line(5, 60, {"loss": 0.1}, minutes_left=90, show_scores=True)
    assert "KL n/a" in sparse and "GPU n/a" in sparse and "n/a s/update" in sparse


def test_measure_line_fields() -> None:
    line = measure_line(40, POINT, start_dev_M=8.84, decision=None, show_scores=True)
    assert line == (
        "measured at 40 | dev M 8.31 (-0.53 from the start) | 193 wins | valid 99.8% | 131 s | "
        "goes on"
    )
    stopped = measure_line(40, POINT, start_dev_M=8.84, decision="play broke", show_scores=True)
    assert stopped.endswith("stops: play broke")


def test_lines_hide_scores_of_test_runs() -> None:
    update = update_line(40, 60, METRICS, minutes_left=31, show_scores=False)
    measured = measure_line(40, POINT, start_dev_M=8.84, decision=None, show_scores=False)
    assert "reward hidden" in update and "0.612" not in update
    assert "scores hidden" in measured and "valid 99.8%" in measured
    # The measurement's seconds are hidden too: longer games take longer to play.
    for secret in ("8.31", "-0.53", "193", "131 s"):
        assert secret not in measured
