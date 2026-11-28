# PianoTranscriber (`piano_transcriber`)

A reusable Python library for **Piano Note and Sustain Pedal Transcription** powered by ByteDance's pretrained `Note_pedal` CRNN model. It transcribes local `.wav` or `.flac` piano audio files or NumPy waveforms into structured note/pedal events and standard MIDI files—without requiring `PianoTrans.exe`, FFmpeg, or a standalone desktop application.

> **Status:** Local package readiness (not yet published to PyPI).

---

## Features

- **Joint Note & Sustain Pedal Transcription:** Predicts piano note pitch (`21–108`), onset/offset times, velocity (`1–127`), and sustain pedal (`CC 64`) activation/release intervals.
- **Structured Python Results:** Returns typed `TranscriptionResult`, `NoteEvent`, and `PedalEvent` objects alongside optional `.mid` export (`result.save_midi(...)`).
- **Audio Input Support:** Accepts local `.wav` and `.flac` files (decoded via `soundfile` / `librosa`, with no FFmpeg required) as well as 1D/2D NumPy waveforms.
- **CUDA & CPU Execution:** Supports `device="auto"`, `"cuda"`, or `"cpu"`, reusing a single loaded model instance across multiple `transcribe()` calls.
- **Safe Checkpoint Management:** Automatically downloads and caches the pretrained Zenodo `Note_pedal` checkpoint (~164 MiB) with byte-size and MD5 verification, loading via `torch.load(..., weights_only=True)`.
- **Compatibility Fixes Included:** Fixes upstream trailing-padding frame retention, clamps MIDI velocities to `1–127`, and captures frame-0 and end-of-audio sustain pedal events (configurable via `TranscriptionConfig`).

---

## Limitations

- **Piano-focused:** Designed for solo piano recordings; non-piano instruments in mixed audio may produce false-positive notes.
- **Sustain pedal only:** The pretrained `Note_pedal` model detects sustain/damper pedal (`CC 64`) only; una corda (soft) and sostenuto pedals are not modeled.
- **WAV, FLAC, and NumPy inputs only:** `.mp3`, `.ogg`, `.m4a`, and other compressed formats are **not** supported, and FFmpeg is **not** required. Audio downloading and format conversion are external responsibilities—callers must provide an already-decoded `.wav` or `.flac` file or NumPy waveform.
- **MIDI export quantization:** MIDI export uses 384 PPQ at 120 BPM (`768` ticks/s, ~1.3 ms resolution) and binary sustain values (`127`/`0`).

---

## Installation

### Prerequisites
- Python **3.11+**

### 1. CUDA Installation (Recommended for NVIDIA GPUs)

Install a CUDA-enabled PyTorch wheel (`>=2.6.0`) **first** from the official PyTorch wheel index (for example, CUDA 12.8), then install `piano-transcriber` from a local wheel or editable checkout:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install .
```

*(If you already have a working CUDA PyTorch environment and want to avoid replacing `torch`, install with `pip install --no-deps -e .` or ensure `torch>=2.6.0` is satisfied.)*

### 2. CPU Installation

```powershell
pip install .
```

---

## Quick Start

### Basic File Transcription

```python
from piano_transcriber import PianoTranscriber

transcriber = PianoTranscriber(device="auto")
result = transcriber.transcribe("song.wav")

print(f"Notes: {len(result.notes)}, Pedals: {len(result.pedals)}")
result.save_midi("song.mid")
```

You can also export directly during `transcribe()`:

```python
result = transcriber.transcribe("song.wav", output="song.mid")
```

### NumPy Array Input

When passing a NumPy waveform, `sample_rate` is required (audio is automatically converted to mono and resampled to `16000` Hz):

```python
import numpy as np
from piano_transcriber import PianoTranscriber

transcriber = PianoTranscriber(device="cpu")
waveform = np.zeros(44100 * 2, dtype=np.float32)  # 2.0 s at 44.1 kHz
result = transcriber.transcribe(waveform, sample_rate=44100)
```

### Custom Checkpoint Path

User-supplied checkpoints do not require the official Zenodo checksum, but are still loaded safely with `torch.load(..., weights_only=True)`:

```python
from piano_transcriber import PianoTranscriber

transcriber = PianoTranscriber(
    device="cuda",
    checkpoint_path="path/to/my_checkpoint.pth",
)
```

### Device Selection

- `device="auto"` *(default)*: Uses `"cuda"` if `torch.cuda.is_available()` is `True`, otherwise `"cpu"`.
- `device="cuda"`: Requires an available CUDA GPU; raises `InferenceError` if CUDA is unavailable.
- `device="cpu"`: Forces CPU execution.

---

## Checkpoint Download & Cache Behavior

When `checkpoint_path=None`, `PianoTranscriber` looks for:

```text
~/.cache/piano_transcriber/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth
```

If absent (and `auto_download=True`), it downloads the ~164 MiB checkpoint from Zenodo record `4034264` and verifies its exact size (`171,966,578` bytes) and MD5 (`22b961b77c1878239fec963362097045`) before loading with `torch.load(..., weights_only=True)`. Use `cache_dir=...` to customize the cache location or `auto_download=False` to disable network downloads.

---

## Public API Overview

- `PianoTranscriber(device="auto", checkpoint_path=None, *, cache_dir=None, auto_download=True, config=None)`
  - `.transcribe(audio, *, sample_rate=None, duration=None, output=None, return_raw_output=False) -> TranscriptionResult`
- `TranscriptionResult`: `.notes` (`tuple[NoteEvent, ...]`), `.pedals` (`tuple[PedalEvent, ...]`), `.duration` (`float`), `.sample_rate` (`16000`), `.raw_output`, `.save_midi(path) -> Path`
- `NoteEvent`: `.pitch` (`21..108`), `.onset` (`float`), `.offset` (`float`), `.velocity` (`1..127`)
- `PedalEvent`: `.onset` (`float`), `.offset` (`float`), `.pedal_type` (`"sustain"`)
- `TranscriptionConfig`: thresholds (`onset_threshold`, `offset_threshold`, `frame_threshold`, `pedal_offset_threshold`, `pedal_frame_threshold`), `segment_samples`, and toggles (`trim_padding_frames`, `fix_frame_0_pedal`, `fix_end_of_audio_pedal`)
- Exceptions: `PianoTranscriberError`, `AudioLoadError`, `CheckpointError`, `InferenceError`

---

## Troubleshooting

- **`AudioLoadError` on input files:** Ensure the path points to a readable, non-empty `.wav` or `.flac` file. MP3, OGG, M4A, and other unsupported formats are rejected; convert audio to `.wav` or `.flac` (or pass a NumPy waveform) before calling `transcribe()`.
- **`InferenceError: CUDA device requested, but torch.cuda.is_available() is False`:** Verify you installed a CUDA-enabled `torch` wheel matching your NVIDIA driver, or use `device="auto"` / `device="cpu"`.
- **Out of GPU memory (4 GB VRAM):** Close GPU-heavy background apps, reduce `TranscriptionConfig(segment_samples=16000 * 4)`, or use `device="cpu"`.
- **`CheckpointError` on download/verification:** Delete any partial file in `~/.cache/piano_transcriber/` and retry, or pass a verified local `checkpoint_path`.
