# Development Log

Chronological summary of `piano-transcriber` development from initial prototype through the `v0.1.0` public release.

---

## Pre-Library Prototype (`master`, 7 commits — Local Only)
- **Commits:** `6bd535b` through `6bcae84` on local `master` (never pushed to `origin`).
- **Summary:** Early exploratory CLI script (`main.py`) experimenting with `yt-dlp` audio downloading. Superseded when project scope was narrowed to a standalone piano note and sustain pedal transcription library.

## Phase 1–3: PoC & Core Library Implementation (Pre-`8e61d60`)
- Validated ByteDance's `Note_pedal` CRNN checkpoint (`CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`, Zenodo `4034264`) via `piano-transcription-inference==0.0.6` on local CPU and CUDA (`RTX 3050 Laptop GPU`).
  - *Note:* Exact Phase 1 PoC runtime and peak VRAM measurements were not persisted in tracked repo files (status: not recovered from prior chat transcripts).
- Implemented the `piano_transcriber` package under `src/piano_transcriber/` (`types.py`, `exceptions.py`, `audio.py`, `checkpoints.py`, `postprocess.py`, `midi.py`, `transcriber.py`).
- Identified and fixed upstream `RegressionPostProcessor` edge cases (trailing padding frames, MIDI velocity clamping `1–127`, frame-0 and unclosed end-of-audio sustain pedal capture).
- Built unit tests (`tests/test_api.py`, `test_audio.py`, `test_checkpoints.py`, `test_postprocess.py`, `test_types_and_midi.py`) and private-asset integration tests (`tests/test_integration.py`).
- Created orphan `main` branch with initial commit `8e61d60` (`Initial release: piano-transcriber v0.1.0`, `24` tracked public files).

## Phase 4.1–4.2.2: Regression Strengthening, Doc Audit & WAV-Only Cleanup
- Migrated local integration tests and `poc/run_poc.py` from historical MP3 input to PCM16 WAV (`output/audio.wav`).
- Strengthened `tests/test_integration.py` with `_assert_notes_match_baseline` (one-to-one matching on pitch, `<= 20 ms` onset, `<= 2` velocity, `>= 80%` offsets within `50 ms`) and `_assert_pedals_match_baseline` (`<= 50 ms` boundaries), accounting for historical regression-test context where PCM16 WAV outputs are compared against baselines originally generated from a pre-migration MP3 asset (`max_unmatched=2` on the 90s clip; MP3 is outside `v0.1.0` scope).
- Audited all Markdown documentation and examples to remove stale MP3, FFmpeg, and download-pipeline references.
- Added strict container validation in `src/piano_transcriber/audio.py` using `soundfile.info()`.

## Phase 4.3–4.4: WAV + FLAC Input Support & Real-World Validation
- Extended `SUPPORTED_FILE_FORMATS` in `audio.py` to accept `.wav` (`WAV`) and `.flac` (`FLAC`) and added explicit `"soundfile>=0.12.1"` to `pyproject.toml`.
- Added unit tests in `tests/test_audio.py` for stereo FLAC resampling, `.ogg` rejection, and disguised container rejection (`FLAC` as `.wav`, `WAV` as `.flac`).
- Validated real-world WAV vs. FLAC transcription parity against the 90-second private regression asset.
  - *Note:* Exact Phase 4.4 intermediate comparison counts were not persisted in repo files (status: not recovered from prior chat transcripts).

## Phase 4.5–4.7: Final Release Audit, Commit & Build Verification
- Audited all commits on `main` and `master` to confirm `0` private audio, MIDI, checkpoint, or brief files in Git history.
- Cleaned `examples/numpy_input.py` to remove private `poc/models/` path checks.
- Verified wheel (`piano_transcriber-0.1.0-py3-none-any.whl`) and sdist (`piano_transcriber-0.1.0.tar.gz`) builds, `pip check` (`No broken requirements found.`), and full `pytest -v` suite (`20 passed in 36.58s`).
- Committed 12 finalized files on `main` as `b212e9a54081bf0037540c4461d4482c01ad681d` (`Finalize WAV and FLAC input support`).

## Phase 4.8–4.8.2: GitHub Remote Setup & First Public Push
- Connected `origin` to `https://github.com/ArrayIndexOOB/piano-transcriber.git`.
- Non-interactive `git push` hung waiting for Git Credential Manager; user completed interactive `git push -u origin main` and tagged `v0.1.0`.
- Verified `origin/main` and `refs/tags/v0.1.0` both point to `b212e9a54081bf0037540c4461d4482c01ad681d` with `24` public tracked files.
