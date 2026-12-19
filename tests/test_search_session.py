"""E14's session loop: each session works alone, and together they share one search."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from experiment_design.search_model import ScoreObservation
from experiment_design.search_session import (
    Job,
    next_job,
    run_session,
    safe_callbacks,
    search_observations,
)
from experiment_design.search_space import (
    Config,
    SearchSpace,
    load_search_settings,
    with_overrides,
)
from integration.search_store import RunSpec, SearchStore, StoreView

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = with_overrides(
    load_search_settings(PROJECT / "configs/experiments/search.json"),
    {"search": {"candidates": 256}},  # fewer than the real search, to keep the tests quick
)
SPACE = SearchSpace.from_settings(SETTINGS)
DEFAULT = Config(**SETTINGS["default"])
SHORT = with_overrides(SETTINGS, {"search": {"runs": 3}})


def spec_of(job: Job) -> RunSpec:
    assert job.spec is not None
    return job.spec


class World:
    """A fake clock, and fake runs that finish at once with a score."""

    def __init__(self, tmp_path: Path) -> None:
        self.time = datetime(2026, 12, 17, 12, tzinfo=UTC)
        self.root = tmp_path / "store"
        self.work = tmp_path / "work"
        self.jobs: list[tuple[str, Job]] = []
        self.stores: dict[str, SearchStore] = {}

    def sleep(self, seconds: float) -> None:
        self.time += timedelta(seconds=seconds)

    def store(self, session: str) -> SearchStore:
        if session not in self.stores:
            self.stores[session] = SearchStore(
                self.root, session, clock=lambda: self.time, sleep=self.sleep
            )
        return self.stores[session]

    def run(
        self,
        session: str,
        max_jobs: int,
        *,
        settings: dict[str, Any] = SETTINGS,
        during: Callable[[Job], None] = lambda job: None,
        gpu: str = "T4",
    ) -> list[str]:
        def execute(job: Job, folder: Path) -> dict[str, Any]:
            self.jobs.append((session, job))
            (folder / "log.txt").write_text("x", encoding="utf-8")
            during(job)
            self.sleep(6000)
            result = {"status": "finished", "last_update": 60, "score": -0.321, "dev_M": 8.519,
                      "dev_wins": 195, "minutes": 100.0}  # fmt: skip
            if spec_of(job).phase == "test":
                result |= {"test_M": 7.654, "test_success": 0.951}
            return result

        return run_session(
            self.store(session),
            execute,
            SPACE,
            settings,
            gpu=gpu,
            extra=lambda: [],
            work=self.work / session,
            max_jobs=max_jobs,
        )

    def ids(self) -> list[str]:
        return [spec_of(job).slot for _, job in self.jobs]


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def test_one_session_goes_from_search_to_pairs(world: World) -> None:
    world.run("aaa", 23)
    searched = [f"search-{n:02d}" for n in range(1, 19)]
    tested = ["test-start", "test-B-p01", "test-I-p01", "test-B-p02", "test-I-p02"]
    assert world.ids() == searched + tested
    seeds = {spec_of(job).slot: spec_of(job).seed for _, job in world.jobs}
    assert seeds["search-01"] == 101 and seeds["search-18"] == 118
    assert seeds["test-B-p01"] == seeds["test-I-p01"] == 11 and seeds["test-B-p02"] == 12
    view = world.store("bbb").view()
    assert view.choice is not None
    chosen = Config(**view.choice["config"])
    assert {spec_of(job).config for _, job in world.jobs[19:]} == {chosen}
    assert all(spec_of(job).arm == "B" for _, job in world.jobs[:18])
    assert len(view.counted_results()) == 23


def test_late_session_joins(world: World) -> None:
    world.run("aaa", 2)
    world.run("bbb", 2)
    assert world.ids() == ["search-01", "search-02", "search-03", "search-04"]


def test_sessions_take_different_jobs(world: World) -> None:
    # Four sessions at once: while each one's run is going on, the next session starts its own.
    names = ["aaa", "bbb", "ccc", "ddd"]

    def nest(depth: int) -> None:
        if depth < len(names):
            world.run(names[depth], 1, during=lambda job: nest(depth + 1))

    for _ in range(5):
        nest(0)
    assert sorted(world.ids()) == [f"search-{n:02d}" for n in range(1, 19)] + [
        "test-B-p01",
        "test-start",
    ]
    fresh = [spec_of(job).config for _, job in world.jobs if job.reason != "repeat"][:17]
    assert len({spec_of(job).run_id for _, job in world.jobs}) == 20
    assert len(set(fresh)) >= 14  # only the repeats share a config


def test_dead_session_is_taken_over(world: World) -> None:
    dead = world.store("dead")
    spec = next_job(dead.view(), [], SPACE, SETTINGS, now=world.time, gpu="T4").spec
    assert spec is not None and dead.claim(spec, wait_seconds=0)
    world.run("bbb", 1)
    assert world.ids() == ["search-02"]
    world.sleep(46 * 60)
    world.run("bbb", 1)
    session, job = world.jobs[-1]
    assert job.spec == spec and job.resume


def test_a_run_is_continued_only_on_its_own_gpu_type(world: World) -> None:
    dead = world.store("dead")
    spec = next_job(dead.view(), [], SPACE, SETTINGS, now=world.time, gpu="L4").spec
    assert spec is not None and spec.gpu == "L4" and dead.claim(spec, wait_seconds=0)
    world.sleep(46 * 60)
    world.run("bbb", 1, gpu="T4")
    assert world.ids() == ["search-02"]
    world.run("ccc", 1, gpu="L4")
    session, job = world.jobs[-1]
    assert job.spec == spec and job.resume


def test_each_gpu_type_trains_its_own_whole_pairs(world: World) -> None:
    world.run("aaa", 5, settings=SHORT, gpu="T4")  # 3 search runs, the start, B of pair 1
    world.run("bbb", 3, settings=SHORT, gpu="L4")
    world.run("aaa", 1, settings=SHORT, gpu="T4")
    assert world.ids()[4:] == ["test-B-p01", "test-B-p51", "test-I-p51", "test-B-p52", "test-I-p01"]
    by_slot = {spec_of(job).slot: spec_of(job) for _, job in world.jobs}
    assert by_slot["test-B-p51"].seed == by_slot["test-I-p51"].seed == 61
    assert {spec.gpu for slot, spec in by_slot.items() if "-p5" in slot} == {"L4"}
    assert by_slot["test-I-p01"].gpu == "T4"


def test_open_pair_is_finished_first(world: World) -> None:
    world.run("aaa", 5, settings=SHORT)  # 3 search runs, the start, B of pair 1
    assert world.ids()[-1] == "test-B-p01"
    world.run("bbb", 1, settings=SHORT)
    assert world.ids()[-1] == "test-I-p01"


def test_end_search_file_starts_the_test_phase(world: World) -> None:
    world.run("aaa", 2)
    (world.root / "end_search").touch()
    world.run("aaa", 2)
    assert world.ids()[2:] == ["test-start", "test-B-p01"]


def test_an_unfinished_search_run_is_dropped_once_the_config_is_chosen(world: World) -> None:
    world.run("aaa", 1)
    dead = world.store("dead")
    spec = next_job(dead.view(), [], SPACE, SETTINGS, now=world.time, gpu="T4").spec
    assert spec is not None and dead.claim(spec, wait_seconds=0)
    dead.release(spec)
    (world.root / "end_search").touch()
    world.run("aaa", 1)
    assert world.ids()[-1] == "test-start"


def test_arm_i_never_reaches_the_search(world: World) -> None:
    world.run("aaa", 5, settings=SHORT)
    before = world.store("x").view()
    spec = RunSpec.test("I", 1, DEFAULT, seed=11, gpu="T4")
    row = {
        **before.results[-1], "run_id": spec.run_id, "slot": spec.slot, "arm": "I",
        "score": -5.0, "config": {"move_cost": 0.2, "learning_rate": 1e-4, "beta": 0.1,
                                  "temperature": 1.3},
    }  # fmt: skip
    after = StoreView(before.claims, [*before.results, row], None, False)
    without = StoreView(before.claims, before.results, None, False)
    assert search_observations(after, [], SETTINGS) == search_observations(without, [], SETTINGS)
    assert next_job(after, [], SPACE, SETTINGS, now=world.time, gpu="T4") == next_job(
        without, [], SPACE, SETTINGS, now=world.time, gpu="T4"
    )


def test_early_stopped_runs_inform_the_search_as_noisier_scores(world: World) -> None:
    row = {
        "run_id": "search-01-x", "slot": "search-01", "phase": "search", "arm": "B", "seed": 101,
        "config": vars(DEFAULT), "status": "stopped", "dev_M": 9.84, "score": 1.0,
        "dev_wins": 180, "session": "aaa", "claimed_utc": "t", "gpu": "L4",
    }  # fmt: skip
    found = search_observations(StoreView([], [row], None, False), [], SETTINGS)
    prior = len(SETTINGS["prior_runs"])
    assert len(found) == prior + 1
    assert found[-1].extra_sd == 0.45 and found[-1].score == pytest.approx(0.69)
    assert found[-1].gpu == "L4" and found[0].gpu == "T4"  # E12 ran on a T4


def test_earlier_results_are_used_when_they_exist() -> None:
    extra = [ScoreObservation(DEFAULT, -0.2, 0.0, 1, "E13-B_game-s1")]
    found = search_observations(StoreView([], [], None, False), extra, SETTINGS)
    assert found[-1] == extra[0] and len(found) == len(SETTINGS["prior_runs"]) + 1


def test_failure_is_recorded_and_the_loop_goes_on(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_second(job: Job) -> None:
        if spec_of(job).slot == "search-02":
            world.store("aaa").heartbeat(spec_of(job), step=15)
            raise RuntimeError("CUDA out of memory")

    world.run("aaa", 3, during=fail_second)
    assert world.ids() == ["search-01", "search-02", "search-03"]
    failed = [r for r in world.store("x").view().results if r["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["last_update"] == 15
    assert "CUDA out of memory" in failed[0]["error"]
    assert failed[0]["minutes"] >= 0 and set(failed[0]["cost"]) == {"colab_units", "dollars"}
    assert "CUDA out of memory" in capsys.readouterr().out
    # The failed config is never tried again.
    configs = [spec_of(job).config for _, job in world.jobs]
    assert configs.count(configs[1]) == 1


def test_three_failures_stop(world: World) -> None:
    def always_fail(job: Job) -> None:
        raise RuntimeError("broken")

    with pytest.raises(RuntimeError, match="3 runs in a row failed"):
        world.run("aaa", 10, during=always_fail)
    assert len(world.jobs) == 3


def test_a_failed_test_run_is_tried_twice_in_all(world: World) -> None:
    world.run("aaa", 4, settings=SHORT)  # the search and the start
    tries = 0

    def fail_b1(job: Job) -> None:
        nonlocal tries
        if spec_of(job).slot == "test-B-p01":
            tries += 1
            raise RuntimeError("broken")

    world.run("aaa", 4, settings=SHORT, during=fail_b1)
    assert tries == 2
    # Pair 1 cannot be completed, so its other half is not trained either.
    assert world.ids()[4:] == ["test-B-p01", "test-B-p01", "test-B-p02", "test-I-p02"]


def test_an_adopted_run_that_fails_is_not_adopted_again(world: World) -> None:
    dead = world.store("dead")
    spec = next_job(dead.view(), [], SPACE, SETTINGS, now=world.time, gpu="T4").spec
    assert spec is not None and dead.claim(spec, wait_seconds=0)
    world.sleep(46 * 60)

    def cannot_continue(job: Job) -> None:
        if job.resume:
            raise RuntimeError("broken save")

    world.run("bbb", 3, during=cannot_continue)
    world.run("ccc", 1, during=cannot_continue)
    assert world.ids() == ["search-01", "search-02", "search-03", "search-04"]
    assert not world.store("x").view().open_claims()


def test_an_adopted_test_run_that_fails_is_tried_twice_in_all(world: World) -> None:
    world.run("aaa", 4, settings=SHORT)  # the search and the start
    dead = world.store("dead")
    spec = next_job(dead.view(), [], SPACE, SHORT, now=world.time, gpu="T4").spec
    assert spec is not None and dead.claim(spec, wait_seconds=0)
    world.sleep(46 * 60)

    def fail_b1(job: Job) -> None:
        if spec_of(job).slot == "test-B-p01":
            raise RuntimeError("broken")

    world.run("bbb", 4, settings=SHORT, during=fail_b1)
    assert world.ids()[4:] == ["test-B-p01", "test-B-p01", "test-B-p02", "test-I-p02"]


def test_two_configs_in_one_slot_do_not_block_a_free_session(world: World) -> None:
    # Drive was so slow that two sessions took the same slot; then one of them died.
    for name, config, minutes in (("dead", DEFAULT, 60), ("live", Config(0.1, 5e-5, 0.02, 1.2), 5)):
        row = world.store(name)
        assert row.claim(RunSpec.search(1, config, seed=101, gpu="T4"), wait_seconds=0)
        world.sleep((60 - 5) * 60 if minutes == 60 else 0)
    world.run("ccc", 1)
    assert world.ids() == ["search-02"]


def test_a_drive_error_between_runs_is_waited_out(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    world.run("aaa", 1)
    view, errors = SearchStore.view, iter([True, True])

    def unreachable_twice(self: SearchStore) -> StoreView:
        if next(errors, False):
            raise OSError("Transport endpoint is not connected")
        return view(self)

    monkeypatch.setattr(SearchStore, "view", unreachable_twice)
    world.run("aaa", 1)
    assert world.ids() == ["search-01", "search-02"]
    assert "Transport endpoint is not connected" in capsys.readouterr().out


def test_interrupt_releases_the_run(world: World) -> None:
    def stop(job: Job) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        world.run("aaa", 1, during=stop)
    world.run("bbb", 1)
    assert spec_of(world.jobs[0][1]) == world.jobs[1][1].spec and world.jobs[1][1].resume


def test_drive_error_at_a_checkpoint_does_not_stop_training(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, spec = world.store("aaa"), RunSpec.search(1, DEFAULT, seed=101, gpu="T4")
    store.claim(spec, wait_seconds=0)
    on_checkpoint, on_progress = safe_callbacks(store, spec)
    folder = tmp_path / "save"
    folder.mkdir()
    (folder / "a.txt").write_text("a", encoding="utf-8")
    original = store.save_checkpoint

    def full(*args: Any) -> None:
        raise OSError("No space left on device")

    store.save_checkpoint = full  # type: ignore[method-assign, assignment]
    on_checkpoint(10, folder)
    assert "No space left on device" in capsys.readouterr().out
    store.save_checkpoint = original  # type: ignore[method-assign]
    on_checkpoint(20, folder)
    assert store.latest_checkpoint(spec, tmp_path / "back") == 20
    on_progress(25)
    assert store.view().claims[0]["step"] == 25
    (claim,) = (world.root / "claims").iterdir()
    claim.write_text("{", encoding="utf-8")  # damaged on Drive; the session has its own copy
    on_progress(30)
    assert store.view().claims[0]["step"] == 30


def test_export_is_retried_and_then_kept_locally(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    export = SearchStore.export

    def fails_twice(self: SearchStore, *args: Any) -> None:
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise OSError("Transport endpoint is not connected")
        export(self, *args)

    monkeypatch.setattr(SearchStore, "export", fails_twice)
    assert len(world.run("aaa", 1)) == 1 and calls == 3

    def always_fails(self: SearchStore, *args: Any) -> None:
        raise OSError("Transport endpoint is not connected")

    monkeypatch.setattr(SearchStore, "export", always_fails)
    with pytest.raises(RuntimeError, match="search-02.*could not be saved to Drive"):
        world.run("aaa", 1)
    assert list((world.work / "aaa").glob("search-02*/log.txt"))


def test_session_prints_progress(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.run("aaa", 4, settings=SHORT)
    shown = capsys.readouterr().out
    assert shown.count("Search: ") == 5  # at the start and after each of the 4 jobs
    assert "search-01" in shown and "move cost" in shown and "seed 101" in shown
    assert "to cover the settings evenly" in shown
    assert "predicted change in dev M" in shown
    assert "Chosen for the H1 test" in shown and "the default" in shown
    assert "the untrained start" in shown and "arm start" not in shown
    assert "None" not in shown
    assert "-0.32" in shown  # search scores are shown


def test_session_prints_no_scores_of_test_runs(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    world.run("aaa", 4, settings=SHORT)
    capsys.readouterr()
    world.run("aaa", 2, settings=SHORT)
    shown = capsys.readouterr().out
    assert "test-B-p01" in shown and "test-I-p01" in shown and "hidden" in shown
    for secret in ("7.65", "0.95", "8.51", "8.52", "195"):
        assert secret not in shown
