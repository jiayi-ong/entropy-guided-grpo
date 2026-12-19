"""The Zoo manifests must rebuild to the same digest on every operating system."""

import json
from pathlib import Path

# Recorded in results/controller-baselines-dev/summary.json and configs/experiments/shared.json.
RECORDED = "332ad25d4805aa8c211cdb5390f0edf1ef2d0d1aade692b37cea46cd3da46a3b"


def test_manifests_rebuild_to_the_recorded_digest(zoo_root: Path) -> None:
    summary = json.loads((zoo_root / "data/manifests/uci_zoo/splits.json").read_text())
    assert summary["checks_passed"]
    assert summary["manifests_sha256"] == RECORDED


def test_raw_table_has_lf_line_endings() -> None:
    assert b"\r\n" not in Path("data/raw/zoo.data").read_bytes()
