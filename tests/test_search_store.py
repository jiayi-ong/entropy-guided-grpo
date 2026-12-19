"""E14's Drive folder: several Colab sessions share it without ever writing the same file."""

import json
import shutil
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from experiment_design.search_space import Config, load_search_settings
from integration.artifacts import file_hash, write_json
from integration.search_store import RunSpec, SearchStore, e13_dev_M, e13_observations, other_stores

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = load_search_settings(PROJECT / "configs/experiments/search.json")
CONFIG = Config(move_cost=0.1, learning_rate=3e-5, beta=0.03, temperature=1.15)
OTHER = Config(move_cost=0.05, learning_rate=2e-5, beta=0.04, temperature=1.0)


class Clock:
    """A clock that moves only when a test or a sleep moves it."""

    def __init__(self) -> None:
        self.time = datetime(2026, 12, 17, 12, tzinfo=UTC)

    def now(self) -> datetime:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += timedelta(seconds=seconds)


def search_spec(number: int, config: Config = CONFIG) -> RunSpec:
    return RunSpec.search(number, config, seed=100 + number, gpu="T4")


@pytest.fixture
def clock() -> Clock:
    return Clock()


def store(root: Path, session: str, clock: Clock) -> SearchStore:
    return SearchStore(root, session, clock=clock.now, sleep=clock.sleep)


def make_checkpoint(folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "state.txt").write_text(text, encoding="utf-8")
    return folder


def export(to: SearchStore, spec: RunSpec, folder: Path, status: str = "finished") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter.safetensors").write_bytes(b"weights")
    to.export(spec, {"status": status, "score": -0.4}, folder)


def test_names() -> None:
    spec = search_spec(7)
    assert spec.slot == "search-07"
    assert spec.run_id == "search-07-c0.1-lr3e-05-b0.03-T1.15-s107-T4"
    pair = RunSpec.test("I", 3, CONFIG, seed=13, gpu="L4")
    assert (pair.slot, pair.run_id, pair.phase, pair.arm) == (
        "test-I-p03",
        "test-I-p03-c0.1-lr3e-05-b0.03-T1.15-s13-L4",
        "test",
        "I",
    )


def test_two_sessions_one_slot(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path, "aaa", clock), store(tmp_path, "bbb", clock)
    # Session b claims the same slot, with another config, while session a waits.
    results: dict[str, bool] = {}

    def b_claims_during_the_wait(seconds: float) -> None:
        clock.time += timedelta(seconds=1)
        results["b"] = b.claim(search_spec(1, OTHER), wait_seconds=0)
        clock.sleep(seconds)

    racing = SearchStore(tmp_path, "aaa", clock=clock.now, sleep=b_claims_during_the_wait)
    results["a"] = racing.claim(search_spec(1), wait_seconds=90)
    assert results == {"a": True, "b": False}
    (claim,) = (tmp_path / "claims").glob("*.json")
    assert claim.name == "search-01.aaa.json"
    assert [s.config for s in a.view().active(clock.now(), 45)] == [CONFIG]


def test_abandoned_after_45_minutes(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path, "aaa", clock), store(tmp_path, "bbb", clock)
    assert a.claim(search_spec(1), wait_seconds=0)
    clock.sleep(30 * 60)
    a.heartbeat(search_spec(1), step=10)
    clock.sleep(44 * 60)
    assert b.view().active(clock.now(), 45) and not b.view().abandoned(clock.now(), 45)
    clock.sleep(2 * 60)
    assert b.view().abandoned(clock.now(), 45) == [search_spec(1)]
    assert not b.view().active(clock.now(), 45)


def test_released_run_is_abandoned_at_once(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path, "aaa", clock), store(tmp_path, "bbb", clock)
    a.claim(search_spec(1), wait_seconds=0)
    a.release(search_spec(1))
    assert b.view().abandoned(clock.now(), 45) == [search_spec(1)]
    # Another session takes it over; the first session's old claim no longer counts.
    assert b.claim(search_spec(1), wait_seconds=0)
    assert b.view().active(clock.now(), 45) == [search_spec(1)]
    assert not b.view().abandoned(clock.now(), 45)


def test_a_finished_run_is_neither_active_nor_abandoned(tmp_path: Path, clock: Clock) -> None:
    a = store(tmp_path / "s", "aaa", clock)
    a.claim(search_spec(1), wait_seconds=0)
    export(a, search_spec(1), tmp_path / "run")
    clock.sleep(3600)
    assert not a.view().active(clock.now(), 45) and not a.view().abandoned(clock.now(), 45)


def test_checkpoint_round_trip_across_sessions(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path / "s", "aaa", clock), store(tmp_path / "s", "bbb", clock)
    spec = search_spec(1)
    assert b.latest_checkpoint(spec, tmp_path / "none") is None
    for step in (10, 20):
        a.save_checkpoint(spec, step, make_checkpoint(tmp_path / "local", f"step {step}"))
    assert b.latest_checkpoint(spec, tmp_path / "restored") == 20
    assert (tmp_path / "restored/state.txt").read_text(encoding="utf-8") == "step 20"
    # A damaged newest checkpoint falls back to the one before it.
    newest = next((tmp_path / "s/checkpoints").rglob("step-0020-*.zip"))
    newest.write_bytes(newest.read_bytes()[:-5])
    assert b.latest_checkpoint(spec, tmp_path / "again") == 10
    assert (tmp_path / "again/state.txt").read_text(encoding="utf-8") == "step 10"


def test_the_furthest_checkpoint_of_any_session_is_used(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path / "s", "aaa", clock), store(tmp_path / "s", "bbb", clock)
    spec = search_spec(1)
    a.save_checkpoint(spec, 10, make_checkpoint(tmp_path / "a", "a at 10"))
    b.save_checkpoint(spec, 20, make_checkpoint(tmp_path / "b", "b at 20"))
    assert a.latest_checkpoint(spec, tmp_path / "restored") == 20


def test_keeps_two_checkpoints(tmp_path: Path, clock: Clock) -> None:
    a = store(tmp_path / "s", "aaa", clock)
    for step in (10, 20, 30):
        a.save_checkpoint(search_spec(1), step, make_checkpoint(tmp_path / "local", str(step)))
    steps = sorted(p.name[:9] for p in (tmp_path / "s/checkpoints").rglob("*.zip"))
    assert steps == ["step-0020", "step-0030"]


def test_exported_zip_holds_the_adapter_and_its_hash(tmp_path: Path, clock: Clock) -> None:
    a = store(tmp_path / "s", "aaa", clock)
    a.save_checkpoint(search_spec(1), 10, make_checkpoint(tmp_path / "local", "10"))
    export(a, search_spec(1), tmp_path / "run")
    (row,) = a.view().counted_results()
    zip_path = tmp_path / "s/results" / row["zip"]
    assert file_hash(zip_path) == row["sha256"]
    with zipfile.ZipFile(zip_path) as archive:
        assert "adapter.safetensors" in archive.namelist()
    assert row["run_id"] == search_spec(1).run_id and row["session"] == "aaa"
    # A finished run's checkpoints are no longer needed and take shared Drive space.
    assert not list((tmp_path / "s/checkpoints").rglob("*.zip"))


def test_first_result_counts_once(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path / "s", "aaa", clock), store(tmp_path / "s", "bbb", clock)
    export(a, search_spec(1), tmp_path / "a")
    clock.sleep(60)
    export(b, search_spec(1), tmp_path / "b")
    view = a.view()
    assert [r["session"] for r in view.counted_results()] == ["aaa"]
    assert [(r["session"], r["status"]) for r in view.results] == [
        ("aaa", "finished"),
        ("bbb", "duplicate"),
    ]


def test_a_finished_run_counts_over_an_earlier_failure(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path / "s", "aaa", clock), store(tmp_path / "s", "bbb", clock)
    export(a, search_spec(1), tmp_path / "a", status="failed")
    clock.sleep(60)
    export(b, search_spec(1), tmp_path / "b")
    assert [r["session"] for r in b.view().counted_results()] == ["bbb"]


def test_two_configs_in_one_search_slot_both_count(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path / "s", "aaa", clock), store(tmp_path / "s", "bbb", clock)
    export(a, search_spec(1), tmp_path / "a")
    export(b, search_spec(1, OTHER), tmp_path / "b")
    assert len(a.view().counted_results()) == 2


def test_half_written_json_is_skipped(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path / "s", "aaa", clock), store(tmp_path / "s", "bbb", clock)
    a.claim(search_spec(1), wait_seconds=0)
    export(a, search_spec(2), tmp_path / "run")
    whole = {}
    for path in [*(tmp_path / "s/claims").glob("*.json"), *(tmp_path / "s/results").glob("*.json")]:
        whole[path] = path.read_bytes()
        path.write_bytes(whole[path][:20])  # as another account may see it while Drive syncs
    view = b.view()
    assert not view.claims and not view.results
    for path, content in whole.items():
        path.write_bytes(content)
    view = b.view()
    assert len(view.claims) == 1 and len(view.results) == 1


def test_choice_is_the_earliest(tmp_path: Path, clock: Clock) -> None:
    a, b = store(tmp_path, "aaa", clock), store(tmp_path, "bbb", clock)
    assert a.view().choice is None
    first = a.write_choice({"config": {"move_cost": 0.1}}, wait_seconds=0)
    clock.sleep(60)
    second = b.write_choice({"config": {"move_cost": 0.2}}, wait_seconds=0)
    assert first["config"] == second["config"] == {"move_cost": 0.1}
    assert b.view().choice == first


def test_end_search_file(tmp_path: Path, clock: Clock) -> None:
    a = store(tmp_path, "aaa", clock)
    assert not a.view().end_search
    (tmp_path / "end_search.txt").touch()  # an extension added by an editor still counts
    assert a.view().end_search


def test_other_stores_are_named(tmp_path: Path) -> None:
    for name in ("1111111-aaaaaaaa-pilot", "2222222-bbbbbbbb-pilot", "3333333-cccccccc-smoke"):
        (tmp_path / name).mkdir()
    assert other_stores(tmp_path, "1111111-aaaaaaaa-pilot") == ["2222222-bbbbbbbb-pilot"]
    assert other_stores(tmp_path / "missing", "x") == []


def write_e13(
    shared: Path,
    entries: dict[str, float],
    *,
    corrupt: str | None = None,
    failed_gates: str | None = None,
) -> None:
    root = shared / "E13" / "17ab8db-12345678-pilot"
    runs: dict[str, Any] = {}
    for key, dev_M in entries.items():
        path = root / "runs" / f"{key}.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("summary.json", json.dumps({"endpoints": {"M": dev_M}}))
        digest = "0" * 64 if key == corrupt else file_hash(path)
        runs[key] = {
            "status": "done",
            "zip": path.name,
            "sha256": digest,
            "gates_passed": key != failed_gates,
        }
    write_json(root / "progress.json", {"runs": runs})


def test_e13_results_when_present_missing_or_corrupt(tmp_path: Path) -> None:
    assert e13_observations(tmp_path, SETTINGS) == []
    write_e13(tmp_path, {"B_game-s0": 8.1, "B_game-s1": 8.34, "I_game-s1": 7.0})
    (row,) = e13_observations(tmp_path, SETTINGS)  # seed 0 repeats E12; arm I is never read
    assert row.config == OTHER and row.seed == 1 and row.score == pytest.approx(-0.5)
    write_e13(tmp_path, {"B_game-s1": 8.34, "B_game-s2": 8.84}, corrupt="B_game-s2")
    assert [row.seed for row in e13_observations(tmp_path, SETTINGS)] == [1]
    # E13's card: a run that fails a gate is not used until its cause is understood.
    write_e13(tmp_path, {"B_game-s1": 8.34, "B_game-s2": 8.84}, failed_gates="B_game-s1")
    assert [row.seed for row in e13_observations(tmp_path, SETTINGS)] == [2]


def test_an_unreadable_e13_run_is_left_out_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # E13's runs help the search but are optional, so they must not stop a session.
    write_e13(tmp_path, {"B_game-s1": 8.34})

    def broken(path: Path) -> str:
        raise OSError("Input/output error")

    monkeypatch.setattr("integration.search_store.file_hash", broken)
    assert e13_observations(tmp_path, SETTINGS) == []
    assert "B_game-s1" in capsys.readouterr().out


def test_an_unreachable_store_is_an_error_and_not_an_empty_store(
    tmp_path: Path, clock: Clock
) -> None:
    # A session that took a lost Drive for an empty one would start the search again from run 1.
    each = store(tmp_path / "s", "aaa", clock)
    assert each.view().claims == []  # a new search is empty
    shutil.rmtree(tmp_path / "s")
    with pytest.raises(OSError):
        each.view()


def test_an_unreadable_file_is_an_error_and_not_a_missing_run(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    each = store(tmp_path / "s", "aaa", clock)
    each.claim(search_spec(1), wait_seconds=0)

    def broken(path: Path) -> Any:
        raise OSError("Input/output error")

    monkeypatch.setattr("integration.search_store.load_json", broken)
    with pytest.raises(OSError, match="Input/output"):
        each.view()


def test_e13_dev_M_by_cell_for_the_analysis(tmp_path: Path) -> None:
    write_e13(tmp_path, {"B_game-s0": 8.1, "I_game-s0": 7.9, "I_game-s1": 7.0})
    assert e13_dev_M(tmp_path, SETTINGS, "I_game", [0, 1, 2]) == {0: 7.9, 1: 7.0}


def test_sessions_never_share_a_file(tmp_path: Path, clock: Clock) -> None:
    root = tmp_path / "s"
    sessions = [store(root, name, clock) for name in ("aaa", "bbb")]
    written: list[set[Path]] = []
    for index, each in enumerate(sessions, start=1):
        before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
        for spec in (
            search_spec(index),
            RunSpec.test("B", index, CONFIG, seed=10 + index, gpu="T4"),
        ):
            each.claim(spec, wait_seconds=0)
            each.save_checkpoint(spec, 10, make_checkpoint(tmp_path / each.session, "x"))
            each.heartbeat(spec, step=10)
        export(each, search_spec(index), tmp_path / f"run-{each.session}")
        each.write_choice({"config": {}}, wait_seconds=0)
        after = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
        written.append({p for p, t in after.items() if before.get(p) != t})
        assert set(before) <= set(after), "A session deleted another session's file."
    assert not written[0] & written[1]
