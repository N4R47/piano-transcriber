"""Unit tests for checkpoint resolution, verification, and safe loading."""

import pytest
import torch

from piano_transcriber.checkpoints import (
    load_checkpoint_state,
    resolve_checkpoint,
    verify_default_checkpoint,
)
from piano_transcriber.exceptions import CheckpointError


def test_custom_checkpoint_does_not_require_zenodo_checksum(tmp_path):
    custom = tmp_path / "custom.pth"
    torch.save({"model": {"weight": torch.tensor([1.0])}}, custom)

    resolved = resolve_checkpoint(custom)
    assert resolved == custom
    state = load_checkpoint_state(resolved, "cpu")
    assert "weight" in state


def test_missing_custom_checkpoint_raises(tmp_path):
    with pytest.raises(CheckpointError):
        resolve_checkpoint(tmp_path / "nonexistent.pth")


def test_corrupt_default_checkpoint_fails_verification(tmp_path):
    bad = tmp_path / "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"
    bad.write_bytes(b"corrupt")
    with pytest.raises(CheckpointError):
        verify_default_checkpoint(bad)


def test_missing_default_checkpoint_with_autodownload_false_raises(tmp_path):
    with pytest.raises(CheckpointError):
        resolve_checkpoint(None, cache_dir=tmp_path, auto_download=False)
