"""The lines a person reads while an E14 run trains: training health, speed and time left.

In the I-vs-B phase they leave out rewards and game scores. The runs are stopped by hand, and
seeing which arm is ahead could influence when that happens.
"""


def _show(metrics: dict[str, float], name: str, style: str) -> str:
    value = metrics.get(name)
    return "n/a" if value is None else format(value, style)


def update_line(
    step: int,
    total: int,
    metrics: dict[str, float],
    *,
    minutes_left: float,
    show_scores: bool,
) -> str:
    """One line about the updates since the last line.

    Args:
        step: The update just finished.
        total: The run's number of updates.
        metrics: The logged values by name, averaged since the last line. A missing one shows
            as n/a.
        minutes_left: The estimated time left in this run.
        show_scores: False leaves out the reward (I-vs-B runs).
    """
    reward = _show(metrics, "reward", ".3f") if show_scores else "hidden"
    used = metrics.get("resources/gpu_utilization")
    return " | ".join(
        [
            f"update {step}/{total}",
            f"loss {_show(metrics, 'loss', '.4f')}",
            f"reward {reward}",
            f"KL {_show(metrics, 'kl', '.4f')}",
            f"entropy {_show(metrics, 'entropy', '.3f')}",
            f"gradient {_show(metrics, 'grad_norm', '.2f')}",
            f"lr {_show(metrics, 'learning_rate', '.3g')}",
            f"{_show(metrics, 'perf/update_seconds', '.0f')} s/update "
            f"({_show(metrics, 'perf/rollout_seconds', '.0f')} s rollout)",
            f"memory {_show(metrics, 'resources/peak_allocated_gib', '.1f')} GiB",
            "GPU n/a" if used is None else f"GPU {used:.0f}%",
            f"{minutes_left:.0f} min left",
        ]
    )


def measure_line(
    step: int,
    point: dict[str, float],
    *,
    start_dev_M: float,
    decision: str | None,
    show_scores: bool,
) -> str:
    """One line about a measurement of play on the dev games.

    Args:
        step: The update after which play was measured.
        point: dev_M, dev_wins, dev_valid_rate and eval_seconds.
        start_dev_M: The start's dev M, for the change.
        decision: Why the run stops here, or None if it goes on.
        show_scores: False leaves out M, wins and the measurement's seconds (I-vs-B runs).
    """
    if show_scores:
        change = point["dev_M"] - start_dev_M
        scores = [
            f"dev M {point['dev_M']:.2f} ({change:+.2f} from the start)",
            f"{point['dev_wins']:.0f} wins",
        ]
        seconds = [f"{point['eval_seconds']:.0f} s"]
    else:
        # Longer games take longer to play, so the seconds would stand in for M. In E14 this line
        # still printed them for every I-vs-B run, and they tracked test M on the L4 (r = 0.80 over
        # 12 runs; E14's record, E14-c43aa2b-f21c0a69-pilot, "Confidence and caveats").
        scores = ["scores hidden"]
        seconds = []
    return " | ".join(
        [
            f"measured at {step}",
            *scores,
            f"valid {point['dev_valid_rate']:.1%}",
            *seconds,
            "goes on" if decision is None else f"stops: {decision}",
        ]
    )
