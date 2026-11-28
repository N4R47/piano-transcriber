"""Public data structures and configuration for piano_transcriber."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


DeviceType = Literal["auto", "cuda", "cpu"]


@dataclass(frozen=True, slots=True)
class NoteEvent:
    """A single transcribed piano note event."""

    pitch: int
    onset: float
    offset: float
    velocity: int


@dataclass(frozen=True, slots=True)
class PedalEvent:
    """A single transcribed piano pedal interval."""

    onset: float
    offset: float
    pedal_type: str = "sustain"


@dataclass(frozen=True, slots=True)
class TranscriptionConfig:
    """Configuration controlling segmentation, detection thresholds, and compatibility fixes."""

    segment_samples: int = 16000 * 10
    onset_threshold: float = 0.3
    offset_threshold: float = 0.3
    frame_threshold: float = 0.1
    pedal_offset_threshold: float = 0.2
    pedal_frame_threshold: float = 0.5
    trim_padding_frames: bool = True
    fix_frame_0_pedal: bool = True
    fix_end_of_audio_pedal: bool = True


@dataclass(slots=True)
class TranscriptionResult:
    """Structured result of piano note and sustain pedal transcription."""

    notes: tuple[NoteEvent, ...]
    pedals: tuple[PedalEvent, ...]
    duration: float
    sample_rate: int = 16000
    raw_output: dict[str, np.ndarray] | None = None

    def save_midi(self, path: str | Path) -> Path:
        """Export transcribed notes and sustain pedal events to a MIDI file."""
        from .midi import write_midi

        return write_midi(self.notes, self.pedals, path)
