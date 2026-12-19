"""E14's shared Drive folder: who runs what, saved progress, and results.

Up to four Colab sessions on four accounts use one folder, and a file written by one account can
reach the others minutes later. So no file is ever written by two sessions: each session puts its
own random ID in the names of its files, and everything else is worked out by reading. Late or
missing files can then waste a run but cannot corrupt a result.

    <store>/claims/<slot>.<session>.json            who runs what, and its last sign of life
    <store>/checkpoints/<run id>.<session>/         the last two saves, each one verified zip
    <store>/results/<run id>.<session>.zip, .json   a run's files, and its summary
    <store>/choice/<session>.json                   the config for the H1 test (earliest wins)
    <store>/end_search                              put there by hand to end the search early
"""

import json
import shutil
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from experiment_design.search_model import ScoreObservation
from experiment_design.search_space import Config
from integration.artifacts import file_hash, load_json, write_json
from integration.shared_store import extract_verified_zip, package_run

FOLDERS = ("claims", "checkpoints", "results", "choice", "recovery", "sessions")
DRIVE_TRIES, DRIVE_WAIT_SECONDS = 10, 60.0
KEPT_CHECKPOINTS = 2  # the newest, and one to fall back to if the newest is damaged
DONE = ("finished", "stopped")


def _short(config: Config) -> str:
    return (
        f"c{config.move_cost:g}-lr{config.learning_rate:g}-b{config.beta:g}-T{config.temperature:g}"
    )


@dataclass(frozen=True)
class RunSpec:
    """What one run trains, and on which GPU type ("T4" or "L4").

    slot is the run's place in the plan ("search-07", "test-B-p03"), which only one session at a
    time may hold. run_id adds the settings, the seed and the GPU type, so every name says exactly
    what ran, and a run's saves can only be continued on the GPU type that made them.
    """

    run_id: str
    slot: str
    phase: str  # "search" or "test"
    arm: str  # "B" or "I"; "start" for measuring the start on the test games
    config: Config
    seed: int
    gpu: str

    @staticmethod
    def search(number: int, config: Config, *, seed: int, gpu: str) -> "RunSpec":
        """Search run `number`: arm B at a config the search picked."""
        slot = f"search-{number:02d}"
        run_id = f"{slot}-{_short(config)}-s{seed}-{gpu}"
        return RunSpec(run_id, slot, "search", "B", config, seed, gpu)

    @staticmethod
    def test(arm: str, pair: int, config: Config, *, seed: int, gpu: str) -> "RunSpec":
        """One half of an I-vs-B pair at the chosen config."""
        slot = f"test-{arm}-p{pair:02d}"
        run_id = f"{slot}-{_short(config)}-s{seed}-{gpu}"
        return RunSpec(run_id, slot, "test", arm, config, seed, gpu)

    @staticmethod
    def start(config: Config, *, gpu: str) -> "RunSpec":
        """Measuring the untrained start on the test games, done once, on either GPU type."""
        return RunSpec("test-start", "test-start", "test", "start", config, 0, gpu)

    @staticmethod
    def from_row(row: dict[str, Any]) -> "RunSpec":
        """Read the spec back from a claim or a result."""
        return RunSpec(
            row["run_id"],
            row["slot"],
            row["phase"],
            row["arm"],
            Config(**row["config"]),
            row["seed"],
            row["gpu"],
        )


@dataclass(frozen=True)
class StoreView:
    """Everything in the store at one moment, as this session sees it."""

    claims: list[dict[str, Any]]
    results: list[dict[str, Any]]  # oldest first; a second finished copy is a "duplicate"
    choice: dict[str, Any] | None
    end_search: bool

    def active(self, now: datetime, stale_minutes: float) -> list[RunSpec]:
        """The runs some session is working on now."""
        return _unique(c for c in self.open_claims() if is_live(c, now, stale_minutes))

    def abandoned(self, now: datetime, stale_minutes: float) -> list[RunSpec]:
        """The runs that were started, have no result, and nobody is working on."""
        active = {spec.run_id for spec in self.active(now, stale_minutes)}
        return [spec for spec in _unique(self.open_claims()) if spec.run_id not in active]

    def counted_results(self) -> list[dict[str, Any]]:
        """One result per run: the first finished one, or a failure if it never finished."""
        counted: dict[str, dict[str, Any]] = {}
        for row in self.results:
            if row["status"] in DONE:
                counted[row["run_id"]] = row
            elif row["status"] == "failed":
                counted.setdefault(row["run_id"], row)
        return list(counted.values())

    def open_claims(self) -> list[dict[str, Any]]:
        # A claim ends when its session exports the run, or when any session finishes it. It also
        # ends when another session took the run over and failed: the run then counts as failed,
        # or every session would take it over and fail in turn.
        done = {row["run_id"] for row in self.results if row["status"] in DONE}
        closed = {(row["run_id"], row["session"], row["claimed_utc"]) for row in self.results}
        last_failure = {
            row["run_id"]: row["ended_utc"] for row in self.results if row["status"] == "failed"
        }
        return [
            claim
            for claim in self.claims
            if claim["run_id"] not in done
            and (claim["run_id"], claim["session"], claim["claimed_utc"]) not in closed
            and claim["claimed_utc"] > last_failure.get(claim["run_id"], "")
        ]


def _unique(claims: Any) -> list[RunSpec]:
    ordered = sorted(claims, key=lambda claim: (claim["slot"], claim["claimed_utc"]))
    return list({claim["run_id"]: RunSpec.from_row(claim) for claim in ordered}.values())


def is_live(claim: dict[str, Any], now: datetime, stale_minutes: float) -> bool:
    """Whether a claim's session showed a sign of life recently and did not let go of the run."""
    age = now - datetime.fromisoformat(claim["heartbeat_utc"])
    return not claim["released"] and age <= timedelta(minutes=stale_minutes)


class SearchStore:
    """One session's access to the shared folder."""

    def __init__(
        self,
        root: Path,
        session: str,
        *,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        stale_minutes: float = 45.0,
    ) -> None:
        """Args: root: The store. session: This session's ID. clock, sleep: Replaced in tests."""
        self.root = root
        self.session = session
        self.clock = clock
        self.sleep = sleep
        self.stale_minutes = stale_minutes
        self._claims: dict[str, dict[str, Any]] = {}  # this session's own, by slot
        # Made now, so that a folder missing later can only mean that Drive is gone.
        for name in FOLDERS:
            (root / name).mkdir(parents=True, exist_ok=True)

    def wait_out[**P, T](self, action: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Do something on Drive; if Drive does not answer, try again every minute for a while."""
        for _ in range(DRIVE_TRIES - 1):
            try:
                return action(*args, **kwargs)
            except OSError as error:
                print(f"WARNING: Drive did not answer ({error}); trying again in a minute")
                self.sleep(DRIVE_WAIT_SECONDS)
        return action(*args, **kwargs)

    def view(self) -> StoreView:
        """Read the whole store. Files that are still arriving are skipped until they are whole.

        Raises:
            OSError: If Drive does not answer. An unreadable store must not look like an empty one.
        """
        results = sorted(
            read_all(self.root / "results"), key=lambda row: (row["ended_utc"], row["session"])
        )
        seen: set[str] = set()
        for row in results:
            if row["status"] in DONE:
                if row["run_id"] in seen:
                    row["status"] = "duplicate"
                seen.add(row["run_id"])
        choices = sorted(
            read_all(self.root / "choice"), key=lambda row: (row["chosen_utc"], row["session"])
        )
        return StoreView(
            claims=read_all(self.root / "claims"),
            results=results,
            choice=choices[0] if choices else None,
            end_search=any(self.root.glob("end_search*")),
        )

    def claim(self, spec: RunSpec, *, wait_seconds: float) -> bool:
        """Try to take a slot, and say whether this session has it.

        The session writes its claim, waits for other accounts' claims to arrive, and gives way
        if an earlier live claim on the same slot exists. If Drive is slower than the wait, two
        sessions may both run it; the first finished result then counts.
        """
        if self._earlier_claim(spec.slot, before=None):
            return False
        now = self.clock().isoformat()
        claim = {
            **asdict(spec),
            "session": self.session,
            "claimed_utc": now,
            "heartbeat_utc": now,
            "step": None,
            "released": False,
        }
        write_json(self._claim_path(spec), claim)
        self.sleep(wait_seconds)
        if self._earlier_claim(spec.slot, before=(now, self.session)):
            self._claim_path(spec).unlink()
            return False
        self._claims[spec.slot] = claim
        return True

    def heartbeat(self, spec: RunSpec, *, step: int) -> None:
        """Record that this session is alive and how far the run is."""
        self._update_claim(spec, heartbeat_utc=self.clock().isoformat(), step=step)

    def last_step(self, spec: RunSpec) -> int | None:
        """The last update this session reported for a run."""
        claim = self._claims.get(spec.slot)
        return claim["step"] if claim else None

    def release(self, spec: RunSpec) -> None:
        """Let go of a run, so another session can continue it at once."""
        self._update_claim(spec, released=True)

    def save_checkpoint(self, spec: RunSpec, step: int, folder: Path) -> None:
        """Copy a save to Drive as one zip whose name holds its hash; keep the last two."""
        destination = self.root / "checkpoints" / f"{spec.run_id}.{self.session}"
        local, digest = package_run(folder, exclude_suffixes=())
        _copy_whole(local, destination / f"step-{step:04d}-{digest[:16]}.zip")
        local.unlink()
        for old in sorted(destination.glob("step-*.zip"))[:-KEPT_CHECKPOINTS]:
            _delete(old)

    def latest_checkpoint(self, spec: RunSpec, destination: Path) -> int | None:
        """Restore the furthest undamaged save of a run, from any session.

        Returns:
            The save's update number, or None if there is no usable save.
        """
        saves = (self.root / "checkpoints").glob(f"{spec.run_id}.*/step-*.zip")
        for path in sorted(saves, key=lambda path: path.name, reverse=True):
            _, step, digest = path.stem.split("-")
            found = file_hash(path)
            if found.startswith(digest):
                extract_verified_zip(path, sha256=found, target=destination)
                return int(step)
        return None

    def export(self, spec: RunSpec, summary: dict[str, Any], folder: Path) -> None:
        """Save a run's files and summary, then delete its checkpoints.

        The zip is written before the summary, so a visible summary means a complete run.

        Args:
            spec: The run.
            summary: Its status ("finished", "stopped" or "failed") and results.
            folder: The run's files, the trained adapter included.
        """
        claim = self._claims.get(spec.slot)
        stem, copy = f"{spec.run_id}.{self.session}", 1
        while (self.root / "results" / f"{stem}.json").exists():
            copy += 1
            stem = f"{spec.run_id}.{self.session}-{copy}"
        row = {
            **summary,
            **asdict(spec),
            "session": self.session,
            "claimed_utc": claim["claimed_utc"] if claim else None,
            "ended_utc": self.clock().isoformat(),
            "zip": f"{stem}.zip",
        }
        write_json(folder / "summary.json", row)
        local, digest = package_run(folder, exclude_suffixes=())
        _copy_whole(local, self.root / "results" / f"{stem}.zip")
        local.unlink()
        write_json(self.root / "results" / f"{stem}.json", {**row, "sha256": digest})
        if summary["status"] in DONE:
            self.drop_checkpoints(spec)

    def drop_checkpoints(self, spec: RunSpec) -> None:
        """Delete this session's saves of a run."""
        for path in (self.root / "checkpoints" / f"{spec.run_id}.{self.session}").glob("*.zip"):
            _delete(path)

    def write_choice(self, choice: dict[str, Any], *, wait_seconds: float) -> dict[str, Any]:
        """Record the config for the H1 test and return the one that counts: the earliest."""
        row = {**choice, "session": self.session, "chosen_utc": self.clock().isoformat()}
        write_json(self.root / "choice" / f"{self.session}.json", row)
        self.sleep(wait_seconds)
        return self.view().choice or row

    def _claim_path(self, spec: RunSpec) -> Path:
        return self.root / "claims" / f"{spec.slot}.{self.session}.json"

    def _update_claim(self, spec: RunSpec, **changes: Any) -> None:
        # Only this session writes its claim, so its own copy is right even when Drive is not.
        claim = self._claims.get(spec.slot)
        if claim is not None:
            claim.update(changes)
            write_json(self._claim_path(spec), claim)

    def _earlier_claim(self, slot: str, *, before: tuple[str, str] | None) -> bool:
        """Whether another session holds the slot (with a claim older than `before`, if given)."""
        now = self.clock()
        return any(
            claim["slot"] == slot
            and claim["session"] != self.session
            and is_live(claim, now, self.stale_minutes)
            and (before is None or (claim["claimed_utc"], claim["session"]) < before)
            for claim in self.view().open_claims()
        )


def read_all(folder: Path) -> list[dict[str, Any]]:
    """Read every whole JSON file of a folder; skip files another account is still sending.

    Raises:
        OSError: If Drive does not answer: a run that only looks missing would be trained again.
            (`Path.glob` would hide such an error, so the folder is listed with `iterdir`.)
    """
    rows = []
    for path in sorted(folder.iterdir()):
        if path.suffix != ".json":
            continue
        try:
            rows.append(load_json(path))
        except (ValueError, FileNotFoundError):  # still arriving, or just given up by its session
            continue
    return rows


def _copy_whole(source: Path, target: Path) -> None:
    """Copy a file under a temporary name, check it, then give it its real name."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    shutil.copyfile(source, partial)
    if file_hash(partial) != file_hash(source):
        raise OSError(f"The copy of {source.name} in {target.parent} differs from the original.")
    partial.replace(target)


def _delete(path: Path) -> None:
    """Empty a file, then delete it: Drive keeps deleted files in the trash, which takes space."""
    path.write_bytes(b"")
    path.unlink()


def other_stores(parent: Path, own: str) -> list[str]:
    """The other pilot searches in E14's folder: a second one would split the team's runs."""
    return sorted(p.name for p in parent.glob("*-pilot") if p.is_dir() and p.name != own)


def e13_dev_M(
    shared: Path, settings: dict[str, Any], cell: str, seeds: Sequence[int]
) -> dict[int, float]:
    """Greedy dev M after update 60 of E13's runs of one cell, by seed.

    Runs that are missing, unfinished or damaged are left out, and so are runs that failed one of
    E13's checks: its card says not to use those until the cause is understood.

    Args:
        shared: The egrpo-shared folder.
        settings: configs/experiments/search.json.
        cell: "B_game" or "I_game" (E13's arm and credit rule).
        seeds: The training seeds to look for.
    """
    found = {}
    for root in sorted((shared / "E13").glob(f"{settings['e13']['folder_prefix']}*-pilot")):
        try:
            runs = load_json(root / "progress.json")["runs"]
        except (ValueError, OSError, KeyError):
            continue
        for seed in seeds:
            entry = runs.get(f"{cell}-s{seed}", {})
            if entry.get("status") != "done" or not entry.get("gates_passed"):
                continue
            path = root / "runs" / entry["zip"]
            try:
                if not path.exists() or file_hash(path) != entry["sha256"]:
                    continue
                with zipfile.ZipFile(path) as archive:
                    found[seed] = json.loads(archive.read("summary.json"))["endpoints"]["M"]
            except OSError as error:
                print(
                    f"WARNING: E13's {cell}-s{seed} could not be read ({error}); going on without"
                )
    return found


def e13_observations(shared: Path, settings: dict[str, Any]) -> list[ScoreObservation]:
    """The scores of E13's arm B, per-game runs, if they are done and undamaged.

    They are the default config at two new seeds, so they say how lucky E12's one good run was.
    The search never reads E13's arm I, and it does not wait for E13.
    """
    e13, start = settings["e13"], settings["training"]["start_dev_M"]
    return [
        ScoreObservation(
            Config(**settings["default"]), dev_M - start, 0.0, seed, f"E13-{e13['cell']}-s{seed}"
        )
        for seed, dev_M in e13_dev_M(shared, settings, e13["cell"], e13["seeds"]).items()
    ]
