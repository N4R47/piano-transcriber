"""Checkpoint resolution, verification, download, and safe loading."""

import hashlib
from pathlib import Path

import requests
import torch

from .exceptions import CheckpointError

DEFAULT_CHECKPOINT_URL = (
    "https://zenodo.org/record/4034264/files/"
    "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
)
DEFAULT_CHECKPOINT_FILENAME = "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"
DEFAULT_CHECKPOINT_SIZE = 171_966_578
DEFAULT_CHECKPOINT_MD5 = "22b961b77c1878239fec963362097045"


def get_default_checkpoint_path(cache_dir: str | Path | None = None) -> Path:
    """Return the default local cache path for the pretrained Note_pedal checkpoint."""
    base = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "piano_transcriber"
    return base / DEFAULT_CHECKPOINT_FILENAME


def _compute_size_and_md5(path: Path) -> tuple[int, str]:
    size = path.stat().st_size
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
    return size, md5.hexdigest()


def verify_default_checkpoint(path: Path) -> None:
    """Verify byte size and MD5 checksum of the official Zenodo checkpoint."""
    size, digest = _compute_size_and_md5(path)
    if size != DEFAULT_CHECKPOINT_SIZE or digest != DEFAULT_CHECKPOINT_MD5:
        raise CheckpointError(
            f"Checkpoint verification failed for {path}: "
            f"got size={size}, md5={digest}; "
            f"expected size={DEFAULT_CHECKPOINT_SIZE}, md5={DEFAULT_CHECKPOINT_MD5}."
        )


def download_default_checkpoint(dest_path: Path, timeout: tuple[int, int] = (15, 60)) -> Path:
    """Download and verify the official Zenodo Note_pedal checkpoint."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".pth.part")
    tmp_path.unlink(missing_ok=True)

    headers = {"User-Agent": "piano-transcriber/0.1.0 (Python requests)"}
    try:
        with requests.get(
            DEFAULT_CHECKPOINT_URL,
            headers=headers,
            stream=True,
            timeout=timeout,
        ) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        verify_default_checkpoint(tmp_path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        if isinstance(exc, CheckpointError):
            raise
        raise CheckpointError(f"Failed to download default checkpoint: {exc}") from exc

    tmp_path.replace(dest_path)
    return dest_path


def resolve_checkpoint(
    checkpoint_path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    auto_download: bool = True,
) -> Path:
    """Resolve and validate a checkpoint path.

    Custom user-supplied checkpoints are checked for existence without requiring the
    official Zenodo checksum. The official default checkpoint is always verified
    against its expected byte size and MD5 checksum.
    """
    if checkpoint_path is not None:
        custom = Path(checkpoint_path)
        if not custom.is_file():
            raise CheckpointError(f"Custom checkpoint file not found: {custom}")
        return custom

    default_path = get_default_checkpoint_path(cache_dir)
    if default_path.exists():
        verify_default_checkpoint(default_path)
        return default_path

    if not auto_download:
        raise CheckpointError(
            f"Default checkpoint not found at {default_path} and auto_download is disabled."
        )

    return download_default_checkpoint(default_path)


def load_checkpoint_state(path: Path, device: str | torch.device) -> dict:
    """Load a checkpoint safely using torch.load(..., weights_only=True)."""
    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    except Exception as exc:
        raise CheckpointError(
            f"Safe checkpoint loading (weights_only=True) failed for {path}: {exc}"
        ) from exc

    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise CheckpointError(
            f"Unexpected checkpoint structure in {path}: expected dict with 'model' key."
        )
    return checkpoint["model"]
