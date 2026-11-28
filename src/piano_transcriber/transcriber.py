"""Main PianoTranscriber class managing model lifecycle and inference."""

from pathlib import Path

import numpy as np
import torch
from piano_transcription_inference import config as upstream_config
from piano_transcription_inference.models import Note_pedal
from piano_transcription_inference.pytorch_utils import forward

from .audio import MODEL_SAMPLE_RATE, load_audio_waveform
from .checkpoints import load_checkpoint_state, resolve_checkpoint
from .exceptions import InferenceError
from .postprocess import postprocess_outputs
from .types import DeviceType, TranscriptionConfig, TranscriptionResult


def _resolve_device(device: DeviceType) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise InferenceError(
                "CUDA device requested, but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    if device == "cpu":
        return torch.device("cpu")
    raise InferenceError(f"Unsupported device {device!r}; expected 'auto', 'cuda', or 'cpu'.")


def _enframe(x: np.ndarray, segment_samples: int) -> np.ndarray:
    """Split (1, padded_samples) into 50%-overlapping segments of segment_samples."""
    batch = []
    pointer = 0
    step = segment_samples // 2
    while pointer + segment_samples <= x.shape[1]:
        batch.append(x[:, pointer : pointer + segment_samples])
        pointer += step
    return np.concatenate(batch, axis=0)


def _deframe(x: np.ndarray) -> np.ndarray:
    """Stitch overlapping segment outputs back into a continuous frame sequence."""
    if x.shape[0] == 1:
        return x[0]

    x = x[:, :-1, :]
    n_segments, segment_frames, _ = x.shape
    if segment_frames % 4 != 0:
        raise InferenceError(
            f"Expected segment_frames divisible by 4 in deframe, got {segment_frames}."
        )
    q1 = int(segment_frames * 0.25)
    q3 = int(segment_frames * 0.75)
    parts = [x[0, 0:q3]]
    for i in range(1, n_segments - 1):
        parts.append(x[i, q1:q3])
    parts.append(x[-1, q1:])
    return np.concatenate(parts, axis=0)


class PianoTranscriber:
    """High-level transcriber for piano notes and sustain pedal events."""

    def __init__(
        self,
        device: DeviceType = "auto",
        checkpoint_path: str | Path | None = None,
        *,
        cache_dir: str | Path | None = None,
        auto_download: bool = True,
        config: TranscriptionConfig | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.config = config or TranscriptionConfig()
        self.checkpoint_path = resolve_checkpoint(
            checkpoint_path,
            cache_dir=cache_dir,
            auto_download=auto_download,
        )

        self.model = Note_pedal(
            frames_per_second=upstream_config.frames_per_second,
            classes_num=upstream_config.classes_num,
        )
        state_dict = load_checkpoint_state(self.checkpoint_path, self.device)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        *,
        sample_rate: int | None = None,
        duration: float | None = None,
        output: str | Path | None = None,
        return_raw_output: bool = False,
    ) -> TranscriptionResult:
        """Transcribe a local WAV/FLAC file or NumPy waveform into note and sustain pedal events."""
        waveform, actual_duration = load_audio_waveform(
            audio,
            sample_rate=sample_rate,
            duration=duration,
        )

        audio_samples = len(waveform)
        seg_len = self.config.segment_samples
        pad_len = int(np.ceil(audio_samples / seg_len)) * seg_len - audio_samples
        padded = np.concatenate((waveform[None, :], np.zeros((1, pad_len), dtype=np.float32)), axis=1)
        segments = _enframe(padded, seg_len)

        try:
            with torch.no_grad():
                raw_segments = forward(self.model, segments, batch_size=1)
        except Exception as exc:
            raise InferenceError(f"Model inference failed on device {self.device}: {exc}") from exc

        deframed = {key: _deframe(val) for key, val in raw_segments.items()}
        notes, pedals, trimmed_raw = postprocess_outputs(
            deframed,
            audio_samples=audio_samples,
            actual_duration=actual_duration,
            cfg=self.config,
        )

        result = TranscriptionResult(
            notes=notes,
            pedals=pedals,
            duration=actual_duration,
            sample_rate=MODEL_SAMPLE_RATE,
            raw_output=trimmed_raw if return_raw_output else None,
        )

        if output is not None:
            result.save_midi(output)

        return result
