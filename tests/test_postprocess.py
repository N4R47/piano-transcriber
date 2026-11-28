"""Unit tests for post-processing compatibility fixes."""

import numpy as np

from piano_transcriber.postprocess import postprocess_outputs, trim_output_frames
from piano_transcriber.types import TranscriptionConfig


def _empty_output_dict(frames: int) -> dict[str, np.ndarray]:
    return {
        "reg_onset_output": np.zeros((frames, 88), dtype=np.float32),
        "reg_offset_output": np.zeros((frames, 88), dtype=np.float32),
        "frame_output": np.zeros((frames, 88), dtype=np.float32),
        "velocity_output": np.zeros((frames, 88), dtype=np.float32),
        "reg_pedal_onset_output": np.zeros((frames, 1), dtype=np.float32),
        "reg_pedal_offset_output": np.zeros((frames, 1), dtype=np.float32),
        "pedal_frame_output": np.zeros((frames, 1), dtype=np.float32),
    }


def test_trim_output_frames_removes_padding():
    raw = _empty_output_dict(frames=1000)
    trimmed = trim_output_frames(raw, audio_samples=16000 * 2)  # 2.0 s -> 200 frames
    assert trimmed["frame_output"].shape == (200, 88)
    assert trimmed["pedal_frame_output"].shape == (200, 1)


def test_velocity_clamping_and_duration_boundary():
    raw = _empty_output_dict(frames=200)
    # Place a valid peak at frame 50 on pitch index 39 (MIDI 60) with velocity 1.0 (-> 128)
    raw["reg_onset_output"][48:53, 39] = [0.1, 0.4, 0.9, 0.4, 0.1]
    raw["frame_output"][50:120, 39] = 0.8
    raw["velocity_output"][50, 39] = 1.0

    notes, pedals, _ = postprocess_outputs(
        raw,
        audio_samples=16000,  # 1.0 s -> 100 frames
        actual_duration=1.0,
        cfg=TranscriptionConfig(),
    )
    assert len(notes) == 1
    assert notes[0].pitch == 60
    assert notes[0].velocity == 127
    assert 0.0 <= notes[0].onset <= notes[0].offset <= 1.0
    assert pedals == ()


def test_frame_0_and_end_of_audio_pedal_fixes():
    raw = _empty_output_dict(frames=100)
    # Pedal active at frame 0..20, then again from frame 70 to end (frame 99)
    raw["pedal_frame_output"][0:21, 0] = 0.9
    raw["pedal_frame_output"][69, 0] = 0.2
    raw["pedal_frame_output"][70:100, 0] = 0.9

    notes, pedals, _ = postprocess_outputs(
        raw,
        audio_samples=16000,
        actual_duration=1.0,
        cfg=TranscriptionConfig(fix_frame_0_pedal=True, fix_end_of_audio_pedal=True),
    )
    assert notes == ()
    assert len(pedals) == 2
    assert pedals[0].onset == 0.0
    assert pedals[1].offset == 0.99

    # Strict upstream flags should miss frame 0 and drop unclosed end pedal
    _, strict_pedals, _ = postprocess_outputs(
        raw,
        audio_samples=16000,
        actual_duration=1.0,
        cfg=TranscriptionConfig(fix_frame_0_pedal=False, fix_end_of_audio_pedal=False),
    )
    assert strict_pedals == ()
