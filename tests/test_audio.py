"""Unit tests for audio loading and validation."""

import numpy as np
import pytest
import soundfile as sf

from piano_transcriber.audio import MODEL_SAMPLE_RATE, load_audio_waveform
from piano_transcriber.exceptions import AudioLoadError


def test_missing_audio_file_raises(tmp_path):
    with pytest.raises(AudioLoadError):
        load_audio_waveform(tmp_path / "missing.mp3")


def test_stereo_wav_is_resampled_to_16khz_mono(tmp_path):
    wav_path = tmp_path / "tone.wav"
    sr = 44100
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    sf.write(str(wav_path), stereo, sr)

    waveform, duration = load_audio_waveform(wav_path)
    assert waveform.ndim == 1
    assert waveform.dtype == np.float32
    assert abs(duration - 0.5) < 0.01
    assert abs(len(waveform) - int(0.5 * MODEL_SAMPLE_RATE)) <= 10


def test_numpy_array_validation():
    with pytest.raises(AudioLoadError):
        load_audio_waveform(np.zeros(100, dtype=np.float32), sample_rate=None)
    with pytest.raises(AudioLoadError):
        load_audio_waveform(np.array([np.nan, 0.0], dtype=np.float32), sample_rate=16000)
