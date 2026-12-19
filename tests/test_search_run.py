"""One E14 run: it trains, measures, saves, and continues from its last save unchanged."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from contracts import GameSpec, RewardBreakdown, Trajectory, Transition
from experiment_design.search_session import Job, run_session
from experiment_design.search_space import (
    Config,
    SearchSpace,
    load_search_settings,
    with_overrides,
)
from integration.artifacts import load_json
from integration.search_store import RunSpec, SearchStore
from reward_design.rewards import SpeedReward
from rl_pipeline import search_run
from rl_pipeline.models import create_tiny_assets
from rl_pipeline.search_run import (
    RunContext,
    build_context,
    execute_job,
    measure_start,
    recovery_check,
    run_config,
    train_one,
    trainer_options,
)
from rl_pipeline.train import build_scorer
from rl_pipeline.trainer import RunCallback

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = Config(move_cost=0.1, learning_rate=3e-5, beta=0.03, temperature=1.15)
SPEC = RunSpec.search(1, CONFIG, seed=101, gpu="T4")
TEST_SPEC = RunSpec.test("I", 1, CONFIG, seed=11, gpu="L4")


@pytest.fixture(scope="module")
def context(tmp_path_factory: pytest.TempPathFactory) -> RunContext:
    torch.set_num_threads(1)
    smoke = load_search_settings(PROJECT / "configs/experiments/search_smoke.json")
    shared = with_overrides(load_json(PROJECT / "configs/experiments/shared.json"), smoke["shared"])
    settings = with_overrides(
        load_search_settings(PROJECT / "configs/experiments/search.json"), smoke["search"]
    )
    assets = tmp_path_factory.mktemp("e14_tiny")
    create_tiny_assets(assets, context_length=shared["model"]["max_context_tokens"])
    return build_context(
        shared,
        settings,
        project=PROJECT,
        start_adapter=None,
        tiny_assets=assets,
        device=torch.device("cpu"),
        dtype=torch.float32,
        environment={"git_commit": "abc", "gpu_name": None, "packages": {}, "python": "3"},
    )


class TokenReward(SpeedReward):
    """Arm B plus a number that depends on the sampled tokens.

    The random tiny model loses every game in the same way, so with arm B alone every group ties
    and no weight ever changes. A resume test needs weights that change.
    """

    def score(self, trajectory: Trajectory, game: GameSpec) -> RewardBreakdown:
        parts = dict(super().score(trajectory, game).components)
        return RewardBreakdown({**parts, "tokens": sum(trajectory.completion_ids) % 7 / 7})

    def move_rewards(self, trajectory: Trajectory, game: GameSpec) -> list[float]:
        rewards = super().move_rewards(trajectory, game)
        rewards[-1] += sum(trajectory.completion_ids) % 7 / 7
        return rewards


@pytest.fixture
def learning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_run, "build_scorer", lambda run: TokenReward(move_cost=0.1))


def go_on(step: int, point: dict[str, float]) -> str | None:
    return None


def keep_saves(drive: Path) -> Any:
    def keep(step: int, folder: Path) -> None:
        shutil.copytree(folder, drive / f"{step}")

    return keep


def train(context: RunContext, folder: Path, spec: RunSpec = SPEC, **changes: Any) -> Any:
    arguments: dict[str, Any] = {
        "resume_step": None,
        "on_checkpoint": lambda step, save: None,
        "on_progress": lambda step: None,
        "stop_rule": go_on,
    }
    return train_one(spec, context, folder, **{**arguments, **changes})


def points_of(folder: Path) -> list[dict[str, Any]]:
    text = (folder / "points.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_resumed_run_equals_uninterrupted(
    context: RunContext, learning: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = train(context, tmp_path / "whole")
    original = RunCallback.on_step_end

    def interrupt(self: RunCallback, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        original(self, args, state, control, **kwargs)
        if state.global_step == 3:
            raise RuntimeError("Simulated disconnect")

    monkeypatch.setattr(RunCallback, "on_step_end", interrupt)
    with pytest.raises(RuntimeError, match="Simulated"):
        train(context, tmp_path / "first", on_checkpoint=keep_saves(tmp_path / "drive"))
    monkeypatch.setattr(RunCallback, "on_step_end", original)

    assert sorted(p.name for p in (tmp_path / "drive").iterdir()) == ["1", "2"]
    shutil.copytree(tmp_path / "drive/2", tmp_path / "second")
    resumed = train(context, tmp_path / "second", resume_step=2)
    assert [p["dev_M"] for p in resumed["points"]] == [p["dev_M"] for p in whole["points"]]
    adapters = [
        load_file(tmp_path / name / "adapter/adapter_model.safetensors")
        for name in ("whole", "second")
    ]
    assert adapters[0].keys() == adapters[1].keys()
    assert all(torch.equal(adapters[0][name], adapters[1][name]) for name in adapters[0])
    assert any(torch.count_nonzero(v) for name, v in adapters[0].items() if "lora_B" in name)
    # Every update's games are kept once, those before the disconnect included.
    for name in ("whole", "second"):
        steps = sorted(p.name for p in (tmp_path / name / "trainer/batches").iterdir())
        assert steps == [f"step-{n:08d}" for n in range(4)]


def test_resume_refuses_weights_that_differ_from_the_save(
    context: RunContext, learning: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train(context, tmp_path / "whole", on_checkpoint=keep_saves(tmp_path / "drive"))
    monkeypatch.setattr(search_run, "restore_policy", lambda model, checkpoint: None)
    with pytest.raises(RuntimeError, match="differs from the save"):
        train(context, tmp_path / "drive/2", resume_step=2)


def test_interrupted_measurement_is_not_doubled(
    context: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    play = search_run.play_eval_games

    def stop_at_3(*args: Any, **kwargs: Any) -> Any:
        traces = play(*args, **kwargs)
        if kwargs["label"].startswith("step-3"):
            raise RuntimeError("Simulated stop while measuring")
        return traces

    monkeypatch.setattr(search_run, "play_eval_games", stop_at_3)
    with pytest.raises(RuntimeError, match="while measuring"):
        train(context, tmp_path / "first", on_checkpoint=keep_saves(tmp_path / "drive"))
    monkeypatch.setattr(search_run, "play_eval_games", play)
    shutil.copytree(tmp_path / "drive/2", tmp_path / "second")
    train(context, tmp_path / "second", resume_step=2)
    assert [p["step"] for p in points_of(tmp_path / "second")] == [2, 3, 4]
    games = [
        (row["step"], row["split"], row["decoding"], row["game_id"])
        for row in map(
            json.loads, (tmp_path / "second/games.jsonl").read_text("utf-8").splitlines()
        )
    ]
    assert len(games) == len(set(games)) == 4 * 3 + 4  # greedy at 3 points, sampled at the last


def test_stop_rule_ends_the_run(context: RunContext, tmp_path: Path) -> None:
    seen = []

    def stop_at_3(step: int, point: dict[str, float]) -> str | None:
        seen.append((step, sorted(point)))
        return "too far behind" if step == 3 else None

    summary = train(context, tmp_path / "run", stop_rule=stop_at_3)
    assert (summary["status"], summary["last_update"]) == ("stopped", 3)
    assert summary["stop_reason"] == "too far behind"
    assert [step for step, _ in seen] == [2, 3]
    assert {"dev_M", "dev_valid_rate"} <= set(seen[0][1])
    assert (tmp_path / "run/adapter/adapter_model.safetensors").exists()


def test_config_reaches_the_trainer(context: RunContext, tmp_path: Path) -> None:
    run = run_config(context, "B", CONFIG)
    assert (run.reward, run.move_cost, run.credit) == ("speed", 0.1, "per_game")
    options = trainer_options(context, CONFIG, 101, tmp_path)
    assert (options["learning_rate"], options["beta"], options["temperature"]) == (3e-5, 0.03, 1.15)
    assert options["seed"] == options["data_seed"] == 101
    assert (options["save_steps"], options["max_steps"]) == (1, 4)
    train(context, tmp_path / "run")
    logged = [
        json.loads(line)["metrics"]
        for line in (tmp_path / "run/trainer/metrics-0.jsonl").read_text("utf-8").splitlines()
    ]
    assert {row["learning_rate"] for row in logged if "learning_rate" in row} == {3e-5}


def test_arm_i_uses_weight_one_and_every_win_beats_every_loss(context: RunContext) -> None:
    run = run_config(context, "I", CONFIG)
    assert (run.reward, run.information_weight, run.information_discount) == (
        "information",
        1.0,
        0.95,
    )
    games = {f"a{i}": {"x": i} for i in range(16)}
    game = GameSpec("g", games, "a0", 20)  # type: ignore[arg-type]

    def total(cost: float, bits: list[float], *, success: bool) -> float:
        entropy, moves = 4.0, []
        for index, gain in enumerate(bits):
            last = index == len(bits) - 1
            moves.append(
                Transition(
                    turn_index=index,
                    feedback="yes",
                    surviving_before=2,
                    surviving_after=1,
                    information_eligible=True,
                    done=last,
                    success=success and last,
                    end_reason=None,
                    entropy_before=entropy,
                    entropy_after=entropy - gain,
                    expected_information_gain=gain,
                )
            )
            entropy -= gain
        scorer = build_scorer(run_config(context, "I", Config(cost, 2e-5, 0.04, 1.0)))
        trace = Trajectory("g", "g", "g", transitions=moves)
        return float(scorer.score(trace, game).total)

    for cost in (0.02, 0.20):
        slowest_win = total(cost, [0.0] * 20, success=True)
        best_loss = total(cost, [4.0], success=False)  # every bit learned on the first move
        assert slowest_win > best_loss


def test_only_test_runs_play_test_games(context: RunContext, tmp_path: Path) -> None:
    searched = train(context, tmp_path / "search")
    tested = train(context, tmp_path / "test", TEST_SPEC)
    assert "test_M" not in searched["points"][-1] and searched["test_M"] is None
    assert tested["test_M"] == tested["points"][-1]["test_M"]
    assert 0 <= tested["test_success"] <= 1
    assert all("test_M" not in point for point in tested["points"][:-1])


def test_a_test_run_ignores_the_stop_rule(context: RunContext, tmp_path: Path) -> None:
    summary = train(context, tmp_path / "run", TEST_SPEC, stop_rule=lambda step, point: "stop")
    assert (summary["status"], summary["last_update"]) == ("finished", 4)


def test_summary_has_every_logged_field(context: RunContext, tmp_path: Path) -> None:
    summary = train(context, tmp_path / "run")
    assert set(summary) == {
        "status", "stop_reason", "last_update", "points", "dev_M", "dev_wins", "score", "test_M",
        "test_success", "training_thirds", "peak_allocated_gib", "peak_reserved_gib",
        "gpu_utilization", "update_seconds", "rollout_seconds", "eval_seconds", "speed", "minutes",
        "cost", "serving_cost", "adapter_bytes", "git_commit", "model", "data_sha256",
        "start_adapter", "packages", "gpu_name", "python",
    }  # fmt: skip
    assert summary["score"] == pytest.approx(summary["dev_M"] - 8.84)
    assert summary["adapter_bytes"] > 0 and summary["minutes"] > 0
    assert set(summary["training_thirds"][0]) >= {"updates", "loss", "kl", "entropy", "reward"}
    json.dumps(summary, allow_nan=False)
    # What is left to export: logs, games and the adapter, without checkpoints or tensor caches.
    left = [p for p in (tmp_path / "run").rglob("*") if p.is_file()]
    assert not [p for p in left if p.suffix == ".pt" or "checkpoint-" in str(p)]
    # The start adapter is the KL reference during training; it is not part of the result.
    adapters = [p for p in left if p.name == "adapter_model.safetensors"]
    assert adapters == [tmp_path / "run/adapter/adapter_model.safetensors"]


def test_prints_hide_scores_of_test_runs(
    context: RunContext, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train(context, tmp_path / "test", TEST_SPEC)
    shown = capsys.readouterr().out
    assert "update 2/4" in shown and "update 4/4" in shown and "measured at 4" in shown
    assert "reward hidden" in shown and "scores hidden" in shown
    assert "dev M" not in shown and "wins" not in shown
    # The trainer library also prints its own logs, rewards and success included, unless told not to.
    assert "episode_reward" not in shown and "rollout/success" not in shown


def test_measure_start(context: RunContext, tmp_path: Path) -> None:
    dev = measure_start(context, tmp_path / "dev", split="dev")
    assert 1 <= dev["dev_M"] <= 4 and "test_M" not in dev
    assert "test_M" in measure_start(context, tmp_path / "test", split="test")


def test_recovery_check_passes_on_cpu(context: RunContext, learning: None, tmp_path: Path) -> None:
    store = SearchStore(
        tmp_path / "store", "aaa", clock=lambda: datetime.now(UTC), sleep=lambda seconds: None
    )
    result = recovery_check(context, tmp_path / "check", store)
    assert result["passed"] and result["update_3_matches"] == result["update_4_matches"] == 1.0
    assert not list((tmp_path / "store").rglob("*.zip")), "The check's save takes Drive space."


def test_a_run_shows_a_sign_of_life_before_every_measurement(
    context: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An I-vs-B run's last measurement is long; a silent run would be taken over.
    events: list[str] = []
    measure = search_run.measure

    def noted(context: RunContext, model: Any, step: int, *args: Any, **kwargs: Any) -> Any:
        events.append(f"measure {step}")
        return measure(context, model, step, *args, **kwargs)

    monkeypatch.setattr(search_run, "measure", noted)
    train(
        context,
        tmp_path / "run",
        TEST_SPEC,
        on_progress=lambda step: events.append(f"alive at {step}"),
    )
    for step in (2, 3, 4):
        assert events[events.index(f"measure {step}") - 1] == f"alive at {step}"


def test_resuming_a_completed_run_only_finishes_it(
    context: RunContext, learning: None, tmp_path: Path
) -> None:
    # A session can die after the last save and before the export.
    whole = train(context, tmp_path / "whole", on_checkpoint=keep_saves(tmp_path / "drive"))
    again = train(context, tmp_path / "drive/4", resume_step=4)
    assert (again["last_update"], again["status"]) == (4, "finished")
    assert [p["step"] for p in again["points"]] == [2, 3, 4]
    assert again["dev_M"] == whole["dev_M"]


def test_an_adopted_run_equals_an_uninterrupted_one(
    context: RunContext, learning: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = SearchSpace.from_settings(context.settings)

    def session(root: str, name: str) -> list[str]:
        store = SearchStore(
            tmp_path / root, name, clock=lambda: datetime.now(UTC), sleep=lambda seconds: None
        )
        return run_session(
            store,
            lambda job, folder: execute_job(
                job, folder, context=context, store=store, space=space, extra=lambda: []
            ),
            space,
            context.settings,
            gpu="T4",
            extra=lambda: [],
            work=tmp_path / root / "work" / name,
            max_jobs=1,
        )

    (run_id,) = session("whole", "aaa")
    original = RunCallback.on_step_end

    def stop_by_hand(self: RunCallback, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        original(self, args, state, control, **kwargs)
        if state.global_step == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(RunCallback, "on_step_end", stop_by_hand)
    with pytest.raises(KeyboardInterrupt):
        session("shared", "aaa")
    monkeypatch.setattr(RunCallback, "on_step_end", original)
    assert session("shared", "bbb") == [run_id]

    adapters, scores = [], []
    for root, name in (("whole", "aaa"), ("shared", "bbb")):
        folder = tmp_path / f"{root}-out"
        shutil.unpack_archive(tmp_path / root / "results" / f"{run_id}.{name}.zip", folder)
        adapters.append(load_file(folder / "adapter/adapter_model.safetensors"))
        scores.append([p["dev_M"] for p in load_json(folder / "summary.json")["points"]])
    assert scores[0] == scores[1] and len(scores[0]) == 3
    assert all(torch.equal(adapters[0][key], adapters[1][key]) for key in adapters[0])


def test_a_drive_error_at_the_stop_check_does_not_fail_the_run(
    context: RunContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = SearchStore(
        tmp_path / "s", "aaa", clock=lambda: datetime.now(UTC), sleep=lambda seconds: None
    )
    space = SearchSpace.from_settings(context.settings)

    def unreachable(self: SearchStore) -> Any:
        raise OSError("Transport endpoint is not connected")

    monkeypatch.setattr(SearchStore, "view", unreachable)
    job = Job("run", SPEC, False, "start")
    summary = execute_job(
        job, tmp_path / "run", context=context, store=store, space=space, extra=lambda: []
    )
    assert summary["status"] == "finished"
    assert "Transport endpoint is not connected" in capsys.readouterr().out


def test_the_start_on_the_test_games_is_a_job_of_its_own(
    context: RunContext, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = SearchStore(
        tmp_path / "s", "aaa", clock=lambda: datetime.now(UTC), sleep=lambda seconds: None
    )
    job = Job("start_on_test_games", RunSpec.start(CONFIG, gpu="T4"), False, "measured once")
    space = SearchSpace.from_settings(context.settings)
    summary = execute_job(
        job, tmp_path / "run", context=context, store=store, space=space, extra=lambda: []
    )
    assert summary["status"] == "finished" and summary["last_update"] == 0
    assert summary["test_M"] is not None and summary["points"][0]["step"] == 0
    assert "M" not in capsys.readouterr().out
