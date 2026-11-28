# Architectural & Scope Decisions

This document records confirmed decisions for `piano-transcriber` `v0.1.0`. Deferred future evaluations live in [`BACKLOG.md`](BACKLOG.md).

---

## ADR-001: WAV, FLAC, and NumPy Inputs Only (No FFmpeg) for `v0.1.0`
- **Status:** Confirmed (`v0.1.0`)
- **Context:** An earlier project brief targeted `.mp3` input via FFmpeg. During pre-release cleanup, external audio decoding and downloading were separated from the core transcription library.
- **Decision:** Accept only local `.wav` and `.flac` files plus 1D/2D NumPy waveforms. Reject `.mp3`, `.ogg`, `.m4a`, and other compressed formats with `AudioLoadError`.
- **Rationale:** Keeps `piano-transcriber` self-contained via `soundfile` / `librosa` without requiring an external `ffmpeg` binary on `PATH`. Audio downloading and format conversion belong in caller pipelines.

## ADR-002: Validate Audio Container Format Against File Extension
- **Status:** Confirmed (`v0.1.0`)
- **Context:** Relying solely on file extensions allows mislabeled files (e.g., an `.ogg` or `.flac` renamed to `.wav`) to pass extension checks and fail unpredictably later.
- **Decision:** Validate both extension and container header via `soundfile.info()` in [`src/piano_transcriber/audio.py`](src/piano_transcriber/audio.py) (`SUPPORTED_FILE_FORMATS = {".wav": "WAV", ".flac": "FLAC"}`).
- **Rationale:** Produces deterministic, actionable `AudioLoadError` messages at the API boundary.

## ADR-003: Fix Upstream Post-Processing Edge Cases in `postprocess.py`
- **Status:** Confirmed (`v0.1.0`)
- **Context:** Upstream `piano_transcription_inference` retains trailing zero-padding frames, can emit out-of-range MIDI velocities, and drops sustain pedal events starting at frame `0` or remaining active at audio end.
- **Decision:** Implement `trim_output_frames`, velocity clamping (`1–127`), timestamp clamping, and `_detect_pedals_with_fixes` in [`src/piano_transcriber/postprocess.py`](src/piano_transcriber/postprocess.py), all toggleable via `TranscriptionConfig`.
- **Rationale:** Improves transcription accuracy and MIDI validity by default while preserving strict upstream parity when needed for testing.

## ADR-004: Safe Checkpoint Loading with `weights_only=True` and Checksum Verification
- **Status:** Confirmed (`v0.1.0`)
- **Context:** Pretrained PyTorch `.pth` files carry pickle deserialization risks and can be corrupted during download.
- **Decision:** Require `torch>=2.6.0`, load all checkpoints with `torch.load(..., weights_only=True)`, and verify exact byte size (`171,966,578`) and MD5 (`22b961b77c1878239fec963362097045`) for the default Zenodo checkpoint.
- **Rationale:** Reduces the security risks associated with loading untrusted PyTorch checkpoints and detects corrupted or incomplete downloads.

## ADR-005: Orphan `main` Branch for Public Release; Preserve `master` Locally
- **Status:** Confirmed (`v0.1.0`)
- **Context:** The repository originally had 7 prototype commits on `master` for an unrelated `yt-dlp` script.
- **Decision:** Create `main` as an orphan branch (`8e61d60`) containing only the clean `piano-transcriber` package, and leave `master` local and unpushed.
- **Rationale:** Publishes a clean package history with zero prototype clutter or private assets while preserving local prototype history.

## ADR-006: MIT Package License + Separate `THIRD_PARTY_NOTICES.md`
- **Status:** Confirmed (`v0.1.0`)
- **Context:** `piano-transcriber` wraps `piano-transcription-inference` (MIT), references `bytedance/piano_transcription` (archived `2025-12-08`, Apache 2.0 in README), and downloads Zenodo `Note_pedal` weights (`CC-BY-4.0`).
- **Decision:** License the `piano_transcriber` wrapper code under MIT ([`LICENSE`](LICENSE)) and document upstream code, checkpoint, and runtime dependency licenses separately in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Rationale:** Keeps source-code licensing, model-weight licensing, and runtime dependency attribution distinct and transparent.

## ADR-007: Clean Public Example Without Private Asset Paths
- **Status:** Confirmed (`v0.1.0`)
- **Context:** `examples/numpy_input.py` previously checked for a private local checkpoint under `poc/models/`.
- **Decision:** Use `PianoTranscriber(device="cpu")` directly in [`examples/numpy_input.py`](examples/numpy_input.py) so all public examples rely on standard public checkpoint resolution.
- **Rationale:** Prevents exposing internal `poc/` layout assumptions in public user examples.
