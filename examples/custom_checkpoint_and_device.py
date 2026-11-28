"""Example: explicit device selection and custom checkpoint path."""

import argparse
from pathlib import Path

from piano_transcriber import PianoTranscriber, PianoTranscriberError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe piano audio using a custom checkpoint and explicit device."
    )
    parser.add_argument(
        "audio_path",
        type=Path,
        help="Path to the input audio file (e.g. .mp3, .wav, .flac).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a custom .pth model checkpoint file.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device to use (default: auto).",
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
    if not args.checkpoint.is_file():
        print(f"Error: custom checkpoint file not found: {args.checkpoint}")
        return 1

    try:
        transcriber = PianoTranscriber(
            device=args.device,
            checkpoint_path=args.checkpoint,
        )
        result = transcriber.transcribe(args.audio_path, output=args.output)
    except PianoTranscriberError as exc:
        print(f"Transcription failed: {exc}")
        return 1

    print(
        f"Device={transcriber.device} | Duration={result.duration:.2f}s | "
        f"Notes={len(result.notes)} | Pedals={len(result.pedals)}"
    )
    if args.output is not None:
        print(f"Saved MIDI: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
