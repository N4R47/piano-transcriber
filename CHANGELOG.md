# Changelog

All notable user-facing changes to `piano-transcriber` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] - 2026-11-28

### Added
- `PianoTranscriber` Python API supporting `device="auto"`, `"cuda"`, and `"cpu"` with model reuse across `transcribe()` calls.
- Joint piano note (`pitch` `21–108`, `onset`, `offset`, `velocity` `1–127`) and sustain pedal (`CC 64`) transcription returning typed `TranscriptionResult`, `NoteEvent`, and `PedalEvent` objects.
- Input support for local `.wav` and `.flac` files (with container-format verification via `soundfile`) and 1D/2D NumPy waveforms.
- Standard MIDI export (`TranscriptionResult.save_midi()` and `transcribe(..., output=...)`) at `384` PPQ / `120` BPM.
- Safe automatic checkpoint download and caching from Zenodo record `4034264` with byte-size and MD5 verification and `torch.load(..., weights_only=True)`.
- Configurable `TranscriptionConfig` post-processing fixes for trailing padding frame trimming, frame-0 pedal capture, end-of-audio unclosed pedal capture, and MIDI velocity clamping.
- Usage examples (`examples/basic_transcribe.py`, `examples/custom_checkpoint_and_device.py`, `examples/numpy_input.py`) and unit/integration test suite.
