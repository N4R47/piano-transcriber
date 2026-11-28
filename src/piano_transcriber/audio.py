"""Audio loading, resampling, and validation utilities."""

from pathlib import Path

import librosa
import numpy as np

from .exceptions import AudioLoadError

MODEL_SAMPLE_RATE = 16000


def load_audio_waveform(
    audio: str | Path | np.ndarray,
    *,
    sample_rate: int | None = None,
    duration: float | None = None,
) -> tuple[np.ndarray, float]:
    """Load and normalize audio to a 1D float32 mono waveform at 16 kHz.

    Returns:
        (waveform, actual_duration_seconds)
    """
    if isinstance(audio, (str, Path)):
        audio_path = Path(audio)
        if not audio_path.is_file():
            raise AudioLoadError(f"Audio file not found: {audio_path}")
        try:
            waveform, sr = librosa.load(
                str(audio_path),
                sr=MODEL_SAMPLE_RATE,
                mono=True,
                duration=duration,
            )
        except Exception as exc:
            raise AudioLoadError(f"Failed to decode audio file {audio_path}: {exc}") from exc
    elif isinstance(audio, np.ndarray):
        if sample_rate is None or sample_rate <= 0:
            raise AudioLoadError(
                "sample_rate must be a positive integer when passing a NumPy array."
            )
        waveform = np.asarray(audio, dtype=np.float32)
        if waveform.ndim == 2:
            if waveform.shape[0] <= waveform.shape[1]:
                waveform = librosa.to_mono(waveform)
            else:
                waveform = librosa.to_mono(waveform.T)
        elif waveform.ndim != 1:
            raise AudioLoadError(f"Expected 1D or 2D audio array, got shape {waveform.shape}.")

        if sample_rate != MODEL_SAMPLE_RATE:
            waveform = librosa.resample(
                waveform,
                orig_sr=sample_rate,
                target_sr=MODEL_SAMPLE_RATE,
            )
        if duration is not None:
            max_samples = int(round(duration * MODEL_SAMPLE_RATE))
            waveform = waveform[:max_samples]
        sr = MODEL_SAMPLE_RATE
    else:
        raise AudioLoadError(
            f"Unsupported audio input type {type(audio).__name__}; "
            "expected str, Path, or numpy.ndarray."
        )

    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        raise AudioLoadError("Loaded audio waveform is empty.")
    if not np.all(np.isfinite(waveform)):
        raise AudioLoadError("Loaded audio waveform contains NaN or Inf values.")

    actual_duration = float(len(waveform)) / float(sr)
    return waveform, actual_duration
