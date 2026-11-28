"""Unit tests for PianoTranscriber public API without real model inference."""

import numpy as np
import pytest
import torch

from piano_transcriber import InferenceError, PianoTranscriber
from piano_transcriber import transcriber as transcriber_mod


class _DummyModel:
    def load_state_dict(self, state, strict=False):
        return None

    def to(self, device):
        return self

    def eval(self):
        return self


def _patch_lightweight_transcriber(monkeypatch, tmp_path, *, cuda_available: bool):
    ckpt_file = tmp_path / "dummy.pth"
    ckpt_file.write_bytes(b"dummy")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(transcriber_mod, "resolve_checkpoint", lambda *a, **kw: ckpt_file)
    monkeypatch.setattr(transcriber_mod, "load_checkpoint_state", lambda *a, **kw: {})
    monkeypatch.setattr(transcriber_mod, "Note_pedal", lambda **kw: _DummyModel())


def test_device_auto_selects_cuda_or_cpu(monkeypatch, tmp_path):
    _patch_lightweight_transcriber(monkeypatch, tmp_path, cuda_available=True)
    t_cuda = PianoTranscriber(device="auto")
    assert t_cuda.device == torch.device("cuda")

    _patch_lightweight_transcriber(monkeypatch, tmp_path, cuda_available=False)
    t_cpu = PianoTranscriber(device="auto")
    assert t_cpu.device == torch.device("cpu")


def test_device_cuda_unavailable_raises_inference_error(monkeypatch, tmp_path):
    _patch_lightweight_transcriber(monkeypatch, tmp_path, cuda_available=False)
    with pytest.raises(InferenceError, match="CUDA device requested"):
        PianoTranscriber(device="cuda")


def test_transcribe_numpy_array_end_to_end_with_mocked_model(monkeypatch, tmp_path):
    _patch_lightweight_transcriber(monkeypatch, tmp_path, cuda_available=False)

    def _fake_forward(model, segments, batch_size=1):
        n_seg = segments.shape[0]
        frames = 1001  # 10s segment + 1 STFT center frame
        out = {
            "reg_onset_output": np.zeros((n_seg, frames, 88), dtype=np.float32),
            "reg_offset_output": np.zeros((n_seg, frames, 88), dtype=np.float32),
            "frame_output": np.zeros((n_seg, frames, 88), dtype=np.float32),
            "velocity_output": np.zeros((n_seg, frames, 88), dtype=np.float32),
            "reg_pedal_onset_output": np.zeros((n_seg, frames, 1), dtype=np.float32),
            "reg_pedal_offset_output": np.zeros((n_seg, frames, 1), dtype=np.float32),
            "pedal_frame_output": np.zeros((n_seg, frames, 1), dtype=np.float32),
        }
        # Inject one note on MIDI 60 (index 39) at ~0.50s..1.00s and one sustain pedal
        out["reg_onset_output"][0, 48:53, 39] = [0.1, 0.4, 0.9, 0.4, 0.1]
        out["frame_output"][0, 50:100, 39] = 0.8
        out["velocity_output"][0, 50, 39] = 0.625  # -> 80
        out["pedal_frame_output"][0, 45:110, 0] = 0.9
        return out

    monkeypatch.setattr(transcriber_mod, "forward", _fake_forward)

    t = PianoTranscriber(device="auto")
    # 1.5s mono audio at 44.1 kHz
    wave_44k = np.zeros(int(44100 * 1.5), dtype=np.float32)
    out_mid = tmp_path / "np_out.mid"
    result = t.transcribe(wave_44k, sample_rate=44100, output=out_mid)

    assert abs(result.duration - 1.5) < 0.01
    assert result.sample_rate == 16000
    assert len(result.notes) == 1
    assert result.notes[0].pitch == 60
    assert result.notes[0].velocity == 80
    assert len(result.pedals) == 1
    assert result.pedals[0].pedal_type == "sustain"
    assert out_mid.is_file()
