"""Basic example: transcribe a local audio file and optionally export MIDI."""

import argparse
from pathlib import Path

from piano_transcriber import PianoTranscriber, PianoTranscriberError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe piano notes and sustain pedal events from a local audio file."
    )
    parser.add_argument(
        "audio_path",
        type=Path,
        help="Path to the input audio file (e.g. .mp3, .wav, .flac).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the transcribed MIDI file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.audio_path.is_file():
        print(f"Error: input audio file not found: {args.audio_path}")
        return 1

    try:
        transcriber = PianoTranscriber(device="auto")
        result = transcriber.transcribe(args.audio_path, output=args.output)
    except PianoTranscriberError as exc:
        print(f"Transcription failed: {exc}")
        return 1

    print(f"Duration: {result.duration:.2f} s")
    print(f"Detected notes: {len(result.notes)}")
    print(f"Detected sustain pedal events: {len(result.pedals)}")
    if args.output is not None:
        print(f"Saved MIDI: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
