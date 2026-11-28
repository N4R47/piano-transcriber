"""Unit tests for audio loading and WAV/FLAC input validation."""

import numpy as np
import pytest
import soundfile as sf

from piano_transcriber.audio import MODEL_SAMPLE_RATE, load_audio_waveform
from piano_transcriber.exceptions import AudioLoadError


def test_missing_audio_file_raises(tmp_path):
    with pytest.raises(AudioLoadError):
        load_audio_waveform(tmp_path / "missing.wav")


def test_stereo_wav_is_resampled_to_16khz_mono(tmp_path):
    wav_path = tmp_path / "tone.wav"
    sr = 44100
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    stereo = np.stack(
        [0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1
    )
    sf.write(str(wav_path), stereo, sr)

    waveform, duration = load_audio_waveform(wav_path)
    assert waveform.ndim == 1
    assert waveform.dtype == np.float32
    assert abs(duration - 0.5) < 0.01
    assert abs(len(waveform) - int(0.5 * MODEL_SAMPLE_RATE)) <= 10


def test_stereo_flac_is_resampled_to_16khz_mono(tmp_path):
    flac_path = tmp_path / "tone.flac"
    sr = 44100
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    stereo = np.stack(
        [0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1
    )
    sf.write(str(flac_path), stereo, sr, format="FLAC")

    waveform, duration = load_audio_waveform(flac_path)
    assert waveform.ndim == 1
    assert waveform.dtype == np.float32
    assert abs(duration - 0.5) < 0.01
    assert abs(len(waveform) - int(0.5 * MODEL_SAMPLE_RATE)) <= 10


def test_unsupported_extension_is_rejected(tmp_path):
    ogg_path = tmp_path / "tone.ogg"
    sr = 16000
    mono = np.zeros(int(sr * 0.2), dtype=np.float32)
    sf.write(str(ogg_path), mono, sr, format="OGG")

    with pytest.raises(AudioLoadError, match="only WAV \\(.wav\\) and FLAC \\(.flac\\)"):
        load_audio_waveform(ogg_path)


def test_flac_renamed_to_wav_is_rejected(tmp_path):
    flac_path = tmp_path / "disguised.flac"
    fake_wav_path = tmp_path / "disguised.wav"
    sr = 16000
    mono = np.zeros(int(sr * 0.2), dtype=np.float32)
    sf.write(str(flac_path), mono, sr, format="FLAC")
    flac_path.rename(fake_wav_path)

    with pytest.raises(AudioLoadError, match="does not match extension"):
        load_audio_waveform(fake_wav_path)


def test_wav_renamed_to_flac_is_rejected(tmp_path):
    wav_path = tmp_path / "disguised.wav"
    fake_flac_path = tmp_path / "disguised.flac"
    sr = 16000
    mono = np.zeros(int(sr * 0.2), dtype=np.float32)
    sf.write(str(wav_path), mono, sr, format="WAV")
    wav_path.rename(fake_flac_path)

    with pytest.raises(AudioLoadError, match="does not match extension"):
        load_audio_waveform(fake_flac_path)


def test_numpy_array_validation():
    sr = 44100
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2 * np.pi * 440 * t)
    resampled, duration = load_audio_waveform(wave, sample_rate=sr)
    assert resampled.ndim == 1
    assert resampled.dtype == np.float32
    assert abs(duration - 0.25) < 0.01

    with pytest.raises(AudioLoadError):
        load_audio_waveform(np.zeros(100, dtype=np.float32), sample_rate=None)
    with pytest.raises(AudioLoadError):
        load_audio_waveform(np.array([np.nan, 0.0], dtype=np.float32), sample_rate=16000)
