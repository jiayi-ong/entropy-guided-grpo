"""The loop each E14 session runs on its own, from the search to the I-vs-B pairs.

A session reads the shared folder, decides what is most useful now, claims it, runs it, exports it,
and starts over. It needs nothing from the other sessions, so people can join, stop or drop out at
any time. Every decision is made by `next_job` from what is on Drive, so the same folder always
leads to the same decision.
"""

import shutil
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from experiment_design.search_model import ScoreObservation, fit_model
from experiment_design.search_rules import choose_final, next_config, stopped_observation
from experiment_design.search_space import Config, SearchSpace
from experiment_design.search_tables import describe_config, progress_summary, progress_table
from integration.search_store import DONE, RunSpec, SearchStore, StoreView
from rl_pipeline.telemetry import run_cost

REASONS = {
    "start": "to cover the settings evenly before the model guides the search",
    "improve": "it has the highest expected improvement",
    "repeat": "it leads so far, and a new seed shows whether that was luck",
}


@dataclass(frozen=True)
class Job:
    """What a session does next.

    kind is "run" (train a run), "start_on_test_games" (measure the untrained start) or "choose"
    (end the search and fix the config of the H1 test; it has no spec).
    """

    kind: str
    spec: RunSpec | None
    resume: bool
    reason: str


def prior_observations(settings: dict[str, Any]) -> list[ScoreObservation]:
    """E12's four runs, which the search starts from."""
    return [
        ScoreObservation(Config(**run["config"]), run["score"], 0.0, run["seed"], run["run"])
        for run in settings["prior_runs"]
    ]


def search_observations(
    view: StoreView, extra: Sequence[ScoreObservation], settings: dict[str, Any]
) -> list[ScoreObservation]:
    """Every score the search may use: earlier experiments, then this search's own runs.

    Only runs of the search phase are read, and those are all arm B. The I-vs-B runs never
    influence a setting.
    """
    found = [*prior_observations(settings), *extra]
    for row in view.counted_results():
        if row["phase"] != "search" or row["status"] not in DONE:
            continue
        config = Config(**row["config"])
        if row["status"] == "stopped":
            found.append(
                stopped_observation(
                    config, row["dev_M"], row["seed"], row["run_id"], settings, gpu=row["gpu"]
                )
            )
        else:
            found.append(
                ScoreObservation(
                    config,
                    row["score"],
                    0.0,
                    row["seed"],
                    row["run_id"],
                    row["dev_wins"],
                    row["gpu"],
                )
            )
    return found


def next_job(
    view: StoreView,
    extra: Sequence[ScoreObservation],
    space: SearchSpace,
    settings: dict[str, Any],
    *,
    now: datetime,
    gpu: str,
) -> Job:
    """Decide what is most useful now for a session on this GPU type.

    Before the config is chosen: continue an abandoned search run, or start a new one; when every
    search run has been started (or someone ended the search by hand), choose. After that: continue
    an abandoned I-vs-B run, measure the start on the test games, finish an open pair, or open a
    new pair.

    A run is only continued on the GPU type it started on, and each type trains whole I-vs-B pairs
    of its own, with their own pair numbers and seeds. So a GPU's effect can never be mistaken for
    the information bonus's.

    Args:
        view: The store, as just read.
        extra: E13's results, if any.
        space: The search space.
        settings: configs/experiments/search.json.
        now: The time of reading.
        gpu: This session's GPU type, "T4" or "L4".
    """
    if view.choice is None:
        return _next_search_job(view, extra, space, settings, now, gpu)
    return _next_test_job(view, Config(**view.choice["config"]), settings, now, gpu)


def _next_search_job(
    view: StoreView,
    extra: Sequence[ScoreObservation],
    space: SearchSpace,
    settings: dict[str, Any],
    now: datetime,
    gpu: str,
) -> Job:
    stale = settings["store"]["stale_minutes"]
    if view.end_search:
        return Job("choose", None, False, "the search was ended by hand")
    busy = {spec.slot for spec in view.active(now, stale)}
    waiting = [
        spec
        for spec in view.abandoned(now, stale)
        if spec.phase == "search" and spec.gpu == gpu and spec.slot not in busy
    ]
    if waiting:
        return Job("run", waiting[0], True, "its session stopped, so it continues here")
    started = [row for row in [*view.claims, *view.results] if row["phase"] == "search"]
    number = max((int(row["slot"].split("-")[1]) for row in started), default=0) + 1
    if number > settings["search"]["runs"]:
        return Job("choose", None, False, "every run of the search has been started")
    observations = search_observations(view, extra, settings)
    proposal = next_config(
        space,
        observations,
        [*(o.config for o in observations), *(Config(**row["config"]) for row in started)],
        [spec.config for spec in view.active(now, stale) if spec.phase == "search"],
        run_number=number,
        settings=settings,
    )
    seed = settings["search"]["seed_offset"] + number
    spec = RunSpec.search(number, proposal.config, seed=seed, gpu=gpu)
    return Job("run", spec, False, proposal.reason)


def _next_test_job(
    view: StoreView, config: Config, settings: dict[str, Any], now: datetime, gpu: str
) -> Job:
    stale, attempts = settings["store"]["stale_minutes"], settings["store"]["test_attempts"]
    busy = {spec.slot for spec in view.active(now, stale)}
    finished = {row["run_id"] for row in view.results if row["status"] in DONE}
    failures = [row["run_id"] for row in view.results if row["status"] == "failed"]
    waiting = [
        spec
        for spec in view.abandoned(now, stale)
        if spec.phase == "test"
        and spec.config == config
        and spec.gpu == gpu
        and spec.slot not in busy
    ]
    if waiting:
        return _test_job(waiting[0], True, "its session stopped, so it continues here")

    def free(spec: RunSpec) -> bool:
        return spec.slot not in busy and spec.run_id not in finished

    start = RunSpec.start(config, gpu=gpu)
    if free(start) and failures.count(start.run_id) < attempts:
        return _test_job(start, False, "the test games' starting point, measured once")
    pair = settings["test"]["first_pair"][gpu] - 1
    while True:
        pair += 1
        seed = settings["test"]["seed_offset"] + pair
        halves = [RunSpec.test(arm, pair, config, seed=seed, gpu=gpu) for arm in ("B", "I")]
        if any(failures.count(spec.run_id) >= attempts for spec in halves):
            continue  # this pair can no longer be completed
        open_halves = [spec for spec in halves if free(spec)]
        if len(open_halves) == 2:
            return _test_job(open_halves[0], False, f"the first half of pair {pair}")
        if open_halves:
            return _test_job(open_halves[0], False, f"the missing half of pair {pair}")


def _test_job(spec: RunSpec, resume: bool, reason: str) -> Job:
    return Job("start_on_test_games" if spec.arm == "start" else "run", spec, resume, reason)


def describe_job(
    job: Job,
    view: StoreView,
    extra: Sequence[ScoreObservation],
    space: SearchSpace,
    settings: dict[str, Any],
) -> str:
    """What a person should know when a run starts: what it is, why, and what is expected."""
    spec = job.spec
    assert spec is not None, "Choosing the config is not a run."
    trains = f"arm {spec.arm}, {describe_config(spec.config)}, seed {spec.seed}"
    lines = [
        f"{spec.run_id} {'continues' if job.resume else 'starts'}",
        f"  {'the untrained start' if spec.arm == 'start' else trains}",
        f"  why: {REASONS.get(job.reason, job.reason)}",
    ]
    if spec.phase == "search":
        model = fit_model(space, search_observations(view, extra, settings), seed=0)
        mean, cov = model.predict([spec.config])
        lines.append(
            f"  predicted change in dev M: {mean[0]:+.2f} (uncertainty {cov[0, 0] ** 0.5:.2f}, "
            f"spread between seeds {model.noise_sd:.2f})"
        )
    return "\n".join(lines)


def safe_callbacks(
    store: SearchStore, spec: RunSpec
) -> tuple[Callable[[int, Path], None], Callable[[int], None]]:
    """Save and sign-of-life callbacks that survive a Drive error.

    Training goes on when Drive is full or disconnected: the run's own disk still has everything,
    and the next save tries again.

    Returns:
        on_checkpoint(update, folder) and on_progress(update), for `train_one`.
    """

    def on_checkpoint(step: int, folder: Path) -> None:
        try:
            store.save_checkpoint(spec, step, folder)
            store.heartbeat(spec, step=step)
            print(f"saved update {step} to Drive", flush=True)
        except OSError as error:
            print(f"WARNING: update {step} was not saved to Drive ({error}); training goes on")

    def on_progress(step: int) -> None:
        try:
            store.heartbeat(spec, step=step)
        except OSError as error:
            print(f"WARNING: could not write to Drive ({error}); training goes on")

    return on_checkpoint, on_progress


def run_session(
    store: SearchStore,
    execute: Callable[[Job, Path], dict[str, Any]],
    space: SearchSpace,
    settings: dict[str, Any],
    *,
    gpu: str,
    extra: Callable[[], Sequence[ScoreObservation]],
    work: Path,
    max_jobs: int | None = None,
) -> list[str]:
    """Work through the search and then the I-vs-B pairs until someone stops the session.

    Args:
        store: This session's access to the shared folder.
        execute: Trains or measures a job in the given empty folder and returns its summary.
        space: The search space.
        settings: configs/experiments/search.json.
        gpu: This session's GPU type, "T4" or "L4".
        extra: Reads E13's results, again before every decision.
        work: A local folder for the runs; each run's folder is deleted once it is on Drive.
        max_jobs: Stop after this many runs (smoke mode); None goes on.

    Returns:
        The names of the runs this session exported.

    Raises:
        RuntimeError: After three failed runs in a row, or if a run cannot be saved to Drive. The
            run's files are then kept, and the message says where.
        OSError: If Drive does not answer for about 10 minutes between two runs.
    """
    rules = settings["store"]
    exported: list[str] = []
    failures_in_a_row = 0
    show_progress(store, settings)
    while max_jobs is None or len(exported) < max_jobs:
        view, found = store.wait_out(store.view), store.wait_out(extra)
        job = next_job(view, found, space, settings, now=store.clock(), gpu=gpu)
        if job.spec is None:
            choice = choose_final(space, search_observations(view, found, settings), settings)
            counted = store.wait_out(
                store.write_choice, asdict(choice), wait_seconds=rules["claim_wait_seconds"]
            )
            print(
                f"The search ends: {job.reason}.\nChosen for the H1 test: "
                f"{describe_config(Config(**counted['config']))}\n  why: {counted['reason']}",
                flush=True,
            )
            continue
        if not store.wait_out(store.claim, job.spec, wait_seconds=rules["claim_wait_seconds"]):
            print(f"{job.spec.slot} was taken by another session; choosing again", flush=True)
            continue
        print(describe_job(job, view, found, space, settings), flush=True)
        # The short name keeps paths under Windows' 260 characters; the export has the full one.
        folder = work / job.spec.slot
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        began = time.monotonic()
        try:
            summary = execute(job, folder)
            failures_in_a_row = 0
        except KeyboardInterrupt:
            store.release(job.spec)
            print(f"{job.spec.run_id} was stopped by hand; any session can continue it")
            raise
        except Exception as error:
            failures_in_a_row += 1
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            hours = (time.monotonic() - began) / 3600
            summary = {
                "status": "failed",
                "error": repr(error),
                "last_update": store.last_step(job.spec),
                "minutes": hours * 60,
                "cost": run_cost(hours, settings["prices"], gpu=gpu),
            }
            print(f"{job.spec.run_id} FAILED: {error!r}", flush=True)
        export_or_keep(store, job.spec, summary, folder)
        exported.append(job.spec.run_id)
        print(f"{job.spec.run_id}: {summary['status']}, saved to Drive", flush=True)
        show_progress(store, settings)
        if failures_in_a_row >= rules["failures_to_stop"]:
            raise RuntimeError(
                f"{failures_in_a_row} runs in a row failed; the last error: {summary['error']}"
            )
    return exported


def export_or_keep(
    store: SearchStore, spec: RunSpec, summary: dict[str, Any], folder: Path
) -> None:
    """Save a run to Drive; if Drive stays away, keep the run's local files and stop."""
    try:
        store.wait_out(store.export, spec, summary, folder)
    except OSError as error:
        raise RuntimeError(
            f"{spec.run_id} could not be saved to Drive. Its files are in {folder}: copy them "
            "before this runtime ends."
        ) from error
    shutil.rmtree(folder, ignore_errors=True)


def show_progress(store: SearchStore, settings: dict[str, Any]) -> None:
    """Print where the search and the H1 test stand, and every run's state."""
    view, now = store.wait_out(store.view), store.clock()
    table = progress_table(view, now=now, stale_minutes=settings["store"]["stale_minutes"])
    print(f"\n--- {now:%Y-%m-%d %H:%M} UTC ---\n{progress_summary(view, settings, now=now)}")
    if not table.empty:
        print(table.astype(object).where(table.notna(), "").to_string(index=False))
    print("---\n", flush=True)
