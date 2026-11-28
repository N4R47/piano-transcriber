# Project Context

`piano-transcriber` (`piano_transcriber`) is a Python library for **Piano Note and Sustain Pedal Transcription** using ByteDance's pretrained `Note_pedal` CRNN model via `piano-transcription-inference`.

For user installation, quickstart examples, public API signatures, and troubleshooting, see [`README.md`](README.md). For dependency licenses and upstream attribution, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`LICENSE`](LICENSE).

---

## 1. Current Scope (`v0.1.0`)

- **Supported inputs:** Local `.wav` and `.flac` files, and 1D/2D NumPy waveforms (with `sample_rate`).
- **Unsupported formats:** `.mp3`, `.ogg`, `.m4a`, and other compressed formats are rejected; FFmpeg is **not** required or used. *(MP3/FFmpeg support was part of an earlier pre-release direction and is outside the published `v0.1.0` scope.)*
- **Outputs:** Typed `TranscriptionResult`, `NoteEvent` (`pitch` `21–108`, `onset`, `offset`, `velocity` `1–127`), `PedalEvent` (`onset`, `offset`, `pedal_type="sustain"`), and standard MIDI export (`384` PPQ, `120` BPM, binary sustain `CC 64` values `127`/`0`).
- **Out of scope:** YouTube/audio downloading, audio format conversion, GUI/desktop wrappers, `PianoTrans.exe` wrapping, multi-instrument separation, and model training.

---

## 2. Architecture & Data Flow

```text
WAV / FLAC file or NumPy array
        │
        ▼  audio.py: _validate_audio_file() [soundfile.info] + load_audio_waveform() [librosa]
1D float32 mono waveform @ 16,000 Hz
        │
        ▼  transcriber.py + checkpoints.py: PianoTranscriber + PianoTranscription
Raw frame outputs (reg_onset, reg_offset, frame, velocity, reg_pedal_*)
        │
        ▼  postprocess.py: trim_output_frames() + RegressionPostProcessor + _detect_pedals_with_fixes()
Validated (NoteEvent, ...), (PedalEvent, ...) -> TranscriptionResult
        │
        ▼  midi.py: write_events_to_midi() [mido, 384 PPQ @ 120 BPM]
Standard .mid file (optional)
```

### Package Modules (`src/piano_transcriber/`)
- `__init__.py` — Public exports (`__all__`).
- `types.py` — `NoteEvent`, `PedalEvent`, `TranscriptionConfig`, `TranscriptionResult` (with `.save_midi()`).
- `exceptions.py` — `PianoTranscriberError` base class and `AudioLoadError`, `CheckpointError`, `InferenceError`.
- `audio.py` — `SUPPORTED_FILE_FORMATS` (`{".wav": "WAV", ".flac": "FLAC"}`), container-vs-extension validation via `soundfile.info()`, mono conversion, and resampling to `16000` Hz.
- `checkpoints.py` — Default Zenodo `Note_pedal` checkpoint resolution (`~/.cache/piano_transcriber/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`), streaming download, byte-size (`171,966,578`) and MD5 (`22b961b77c1878239fec963362097045`) verification, and `torch.load(..., weights_only=True)`.
- `postprocess.py` — Upstream compatibility fixes (configurable via `TranscriptionConfig`):
  - `trim_output_frames`: removes trailing zero-padding frames beyond `ceil(audio_samples / 160)`.
  - `_detect_pedals_with_fixes`: captures pedal activations starting at frame `0` and unclosed pedal holds at the end of the audio.
  - Velocity clamping to `1–127` and timestamp clamping within `[0.0, actual_duration]`.
- `transcriber.py` — `PianoTranscriber` lifecycle, `device="auto"|"cuda"|"cpu"` resolution, model reuse across `transcribe()` calls, and optional `.mid` export.
- `midi.py` — `mido`-based MIDI writer (`384` PPQ, `120` BPM) and round-trip clamping.

---

## 3. Environment & Workspace Setup

- **Canonical workspace:** `C:\Users\narat\Workspaces\piano-transcriber`
- **Windows directory junction:** `C:\Users\narat\Workspaces\youtube-piano-midi` points to `C:\Users\narat\Workspaces\piano-transcriber` and is preserved intentionally for Antigravity chat history continuity. Both paths refer to the same files on disk.
- **Python & PyTorch:** Python `>=3.11` (developed on Python `3.13.15` in local `.venv` with CUDA-enabled `torch>=2.6.0` and `NVIDIA GeForce RTX 3050 Laptop GPU`, `4096 MiB` VRAM).
- **Git branches:**
  - `main`: Clean public release branch (`origin/main` at `https://github.com/ArrayIndexOOB/piano-transcriber.git`).
  - `master`: Local-only historical prototype branch (`7` commits for an earlier `yt-dlp` script). Never push `master` to `origin`.
- **Git auth note:** `git ls-remote` works without auth on the public repo, while `git push` uses Git Credential Manager (`manager`) and must be run in an interactive terminal when credentials are needed.

---

## 4. Testing & Private Local Assets

- **Unit tests (`tests/test_api.py`, `test_audio.py`, `test_checkpoints.py`, `test_postprocess.py`, `test_types_and_midi.py`):** Run without external media or GPU (`pytest -m "not integration"`).
- **Integration tests (`tests/test_integration.py`):** Marked `@pytest.mark.integration` (`pytest -m integration`); skip cleanly when required private local assets are absent:
  - `test_cuda_regression_and_model_reuse` (also `@pytest.mark.cuda`): requires CUDA, `output/audio.wav`, `poc/models/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`, `poc/output/audio_10s_cuda.mid`, and `poc/output/audio_full_cuda.mid`.
  - `test_cpu_10s_inference_and_strict_parity`: requires `output/audio.wav`, `poc/models/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`, and `poc/output/audio_10s_cuda.mid` (no CUDA or `audio_full_cuda.mid` required).
  - Enforces one-to-one note matching (`<= 20 ms` onset, `<= 2` velocity, `>= 80%` offsets within `50 ms`), pedal boundary matching (`<= 50 ms`), and `<= 2 ms` MIDI round-trip accuracy.
- **Ignored/excluded local files:** `.gitignore` ignores `*.wav`, `*.flac`, `*.mp3`, `*.m4a`, `*.ogg`, `*.pth`, `*.pt`, `*.ckpt`, `*.mid`, `*.midi`, `.venv/`, `dist/`, `build/`, and `.coverage`. `.git/info/exclude` excludes the historical Phase 0/1 brief (`piano-transcriber-development-brief.md`).

---

## 5. Related Documentation

- [`DECISIONS.md`](DECISIONS.md) — Confirmed technical and scope decisions.
- [`DEVELOPMENT_LOG.md`](DEVELOPMENT_LOG.md) — Chronological engineering history.
- [`NEXT_STEPS.md`](NEXT_STEPS.md) — Current status, immediate tasks, and session handoff checklist.
- [`BACKLOG.md`](BACKLOG.md) — Deferred post-`v0.1.0` strategic and research plans.
- [`CHANGELOG.md`](CHANGELOG.md) — User-facing release history.
