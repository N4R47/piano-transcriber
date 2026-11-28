"""Phase 1 Proof-of-Concept inference test script."""

import argparse
from pathlib import Path
import time

import librosa
from mido import MidiFile
import torch
from piano_transcription_inference import PianoTranscription, sample_rate
from piano_transcription_inference.utilities import write_events_to_midi


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO = ROOT_DIR / "output" / "audio.mp3"
DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "models"
    / "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"
)


def validate_midi(midi_path: Path) -> dict[str, int]:
    midi = MidiFile(str(midi_path))
    note_on_count = 0
    note_off_count = 0
    pedal_cc64_count = 0
    for track in midi.tracks:
        for msg in track:
            if msg.type == "note_on":
                if msg.velocity > 0:
                    note_on_count += 1
                else:
                    note_off_count += 1
            elif msg.type == "note_off":
                note_off_count += 1
            elif msg.type == "control_change" and msg.control == 64:
                pedal_cc64_count += 1
    return {
        "tracks": len(midi.tracks),
        "note_on": note_on_count,
        "note_off": note_off_count,
        "pedal_cc64": pedal_cc64_count,
        "file_bytes": midi_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Piano Transcription PoC")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--duration", type=float, default=None, help="Seconds to load (None=full)")
    parser.add_argument("--output", type=Path, required=True, help="Output MIDI path")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== PoC Run: device={args.device}, duration={args.duration or 'full'}s ===")

    if args.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    transcriptor = PianoTranscription(
        device=args.device,
        checkpoint_path=str(DEFAULT_CHECKPOINT),
    )
    model_load_s = time.perf_counter() - t0
    print(f"Model load time: {model_load_s:.3f} s")

    t1 = time.perf_counter()
    audio, sr = librosa.load(
        str(DEFAULT_AUDIO),
        sr=sample_rate,
        mono=True,
        duration=args.duration,
    )
    audio_load_s = time.perf_counter() - t1
    actual_duration_s = len(audio) / sr
    print(
        f"Audio load time: {audio_load_s:.3f} s | "
        f"samples={len(audio)}, sr={sr}, duration={actual_duration_s:.3f} s"
    )

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t2 = time.perf_counter()
    transcribed = transcriptor.transcribe(audio, midi_path=None)
    if args.device == "cuda":
        torch.cuda.synchronize()
    inference_s = time.perf_counter() - t2

    note_events = transcribed["est_note_events"]
    pedal_events = transcribed["est_pedal_events"]

    # Check upstream edge cases (velocity bounds & events beyond audio duration)
    out_of_range_vel = [e["velocity"] for e in note_events if not (1 <= e["velocity"] <= 127)]
    notes_past_end = [e for e in note_events if e["offset_time"] > actual_duration_s]
    pedals_past_end = [e for e in (pedal_events or []) if e["offset_time"] > actual_duration_s]

    # Clamp velocity defensively before MIDI export so mido never fails on 128/0
    safe_notes = [
        {**e, "velocity": max(1, min(127, int(e["velocity"])))}
        for e in note_events
    ]
    write_events_to_midi(
        start_time=0,
        note_events=safe_notes,
        pedal_events=pedal_events,
        midi_path=str(args.output),
    )

    midi_stats = validate_midi(args.output)

    print(f"Inference time: {inference_s:.3f} s")
    if args.device == "cuda":
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        peak_res_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
        print(f"Peak CUDA allocated: {peak_alloc_mb:.2f} MiB | reserved: {peak_res_mb:.2f} MiB")

    print(f"Note events: {len(note_events)} | Pedal events: {len(pedal_events or [])}")
    print(
        f"Edge checks: out_of_range_vel={len(out_of_range_vel)}, "
        f"notes_past_end={len(notes_past_end)}, pedals_past_end={len(pedals_past_end)}"
    )
    print(f"Sample notes (first 3): {note_events[:3]}")
    print(f"Sample pedals (first 3): {(pedal_events or [])[:3]}")
    print(f"MIDI validation ({args.output.name}): {midi_stats}")


if __name__ == "__main__":
    main()
