"""Snapshot file format — fast, no download."""

import torch

from aifs_jlens.data import SNAPSHOT_FORMAT_VERSION, save_snapshot, snapshot_is_current


def test_saved_snapshot_is_current(tmp_path):
    path = str(tmp_path / "snap.pt")
    save_snapshot(torch.zeros(1, 2, 1, 4, 3), path, timestamp="2026-10-07T00:00")
    assert torch.load(path, weights_only=False)["format_version"] == SNAPSHOT_FORMAT_VERSION
    assert snapshot_is_current(path)


def test_snapshot_without_version_is_refused(tmp_path):
    """Files from before the version key have wrong inputs (longitude, forcings, scaling)."""
    path = str(tmp_path / "old.pt")
    torch.save({"data": torch.zeros(1, 2, 1, 4, 3), "timestamp": ""}, path)
    assert not snapshot_is_current(path)


def test_missing_file_is_not_current(tmp_path):
    assert not snapshot_is_current(str(tmp_path / "nothing.pt"))
