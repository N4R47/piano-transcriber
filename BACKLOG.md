# Long-Term Technical Backlog

This document preserves **deferred post-`v0.1.0` strategic and technical plans**.  
All items below are **Deferred / Proposed / Not Started** unless explicitly updated after dedicated investigation and approval. For immediate work, see [`NEXT_STEPS.md`](NEXT_STEPS.md).

---

## 1. Upstream Source Code & Vendoring Strategy
**Status:** Deferred / Proposed / Not Started

### Planned Investigations
- **Research fork of `bytedance/piano_transcription`:**
  - Fork `bytedance/piano_transcription` (archived `2025-12-08`) as a separate training and research reference.
  - Preserve and study its model architecture, training pipeline, dataset handling, and evaluation methodology.
- **Dependency usage audit of `piano_transcription_inference`:**
  - Audit the exact subset of `piano_transcription_inference==0.0.6` currently used by `piano-transcriber` (model definition, `RegressionPostProcessor`, config constants, MIDI utilities).
- **Maintenance model comparison:**
  1. Keep `piano-transcription-inference==0.0.6` as a runtime dependency.
  2. Vendor only the required inference implementation into `piano-transcriber`.
  3. Maintain a separate fork of `piano_transcription_inference`.
  - Evaluate dependency maintenance risk, Python/PyTorch compatibility, licensing, attribution, and long-term maintainability before choosing.

### Confirmed Prerequisites & Guardrails
- **License verification gate:** No vendoring, copying, or forking may occur until relevant source-code licenses and attribution requirements are verified (noting `bytedance/piano_transcription` states Apache 2.0 in its README without a standalone root `LICENSE` file, while `piano_transcription_inference` is MIT).
- **Concern separation:** Keep source-code licensing, model checkpoint licensing (`CC-BY-4.0` for Zenodo `4034264`), and dataset licensing/provenance strictly separate.

---

## 2. Future Training & Model Development
**Status:** Deferred / Proposed / Not Started

### Planned Investigations
- **Separation of concerns:** Keep all future training, fine-tuning, and dataset experiments separate from the `piano-transcriber` inference library.
- **Dataset research:** Investigate MAESTRO v3 and newer piano transcription datasets (including pedal annotations and licensing terms).
- **Version-aware dataset adapters:** Design dataset adapters capable of handling schema/version differences cleanly.
- **Provenance & evaluation:** Establish structured model provenance, dataset provenance, licensing records, model versioning, and reproducible evaluation workflows.

---

## 3. Inference Library Future-Proofing
**Status:** Deferred / Proposed / Not Started

### Planned Investigations
- **Decoupling:** Reduce unnecessary coupling between `piano-transcriber` internals and upstream `piano_transcription_inference` implementation details.
- **API stability:** Maintain a stable public API (`PianoTranscriber`, `TranscriptionResult`, `NoteEvent`, `PedalEvent`, `TranscriptionConfig`) across future internal or model updates.
- **Regression protection:** Preserve existing regression baselines whenever inference backends or post-processing implementations change.
- **Multi-version model support:** Plan clean support for future model checkpoints/architectures without breaking existing callers.
